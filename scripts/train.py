"""Train the multi-task 3D network.

    python scripts/train.py --config configs/synthetic.yaml
    python scripts/train.py --config configs/verse.yaml --init runs/synthetic_baseline/best.pt
"""
import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.dataset import SpinePatchDataset, augment_batch  # noqa: E402
from spinenav.evaluation import evaluate_files, summarize  # noqa: E402
from spinenav.losses import MultiTaskLoss  # noqa: E402
from spinenav.models.unet3d import count_parameters  # noqa: E402
from spinenav.utils import build_model, get_device, get_split, load_config, seed_everything  # noqa: E402
from spinenav.viz import curves_figure  # noqa: E402


def infinite(loader):
    while True:
        yield from loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None, help="checkpoint to initialise weights from")
    ap.add_argument("--iterations", type=int, default=None, help="override train.iterations")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt instead of resuming")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.iterations:
        cfg["train"]["iterations"] = args.iterations
    seed_everything(cfg["seed"])
    dev = get_device(cfg.get("device", "auto"))
    if dev.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, os.path.join(out, "config.yaml"))

    tr, va = get_split(cfg["data_dir"], "train"), get_split(cfg["data_dir"], "val")
    d, t = cfg["data"], cfg["train"]
    va = va[: t.get("val_max_cases") or len(va)]
    ds = SpinePatchDataset(tr, d["patch_size"], d["heatmap_sigma"], d["fg_prob"], d["samples_per_volume"],
                           seed=cfg["seed"], cache_size=d.get("cache_size"))
    loader = DataLoader(ds, batch_size=t["batch_size"], shuffle=d.get("cache_size") is None,
                        num_workers=t["num_workers"],
                        drop_last=True, persistent_workers=t["num_workers"] > 0)

    model = build_model(cfg).to(dev)
    if args.init:
        state = torch.load(args.init, map_location=dev, weights_only=False)["model"]
        own = model.state_dict()
        ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(ok, strict=False)
        print(f"initialised {len(ok)}/{len(own)} tensors from {args.init}")
    print(f"device={dev}  params={count_parameters(model)/1e6:.2f}M  train={len(tr)}  val={len(va)}")

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total, warm = t["iterations"], t["warmup"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))))
    crit = MultiTaskLoss(**cfg["loss"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(cfg["seed"])

    hist = {"iter": [], "loss": [], "val_iter": [], "val_dice": [], "val_err": [], "val_f1": []}
    best, it = -1.0, 0

    def save_state(path, val=None):
        """Full training state (model + optimiser + schedule), written atomically so a
        disconnect mid-write can never leave a broken checkpoint."""
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "config": cfg, "iteration": it, "best": best,
                    "history": hist, "val": val}, tmp)
        os.replace(tmp, path)

    last_path = os.path.join(out, "last.pt")
    if os.path.exists(last_path) and not args.fresh:       # resume an interrupted run automatically
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        if "optimizer" in ck:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            it, best, hist = ck["iteration"], ck.get("best", -1.0), ck.get("history", hist)
            print(f"resuming from iteration {it} of {total}", flush=True)

    # fast validation during training: no flip-TTA and no surface distances (full metrics at test time)
    val_cfg = copy.deepcopy(cfg)
    val_cfg["inference"]["tta"] = False
    val_cfg["_fast_val"] = True
    save_every = t.get("save_every", 250)

    log = open(os.path.join(out, "log.csv"), "a" if it else "w", newline="")
    w = csv.writer(log)
    if not it:
        w.writerow(["iter", "loss", "dice_loss", "ce", "heatmap", "lr", "sec"])
    t0 = time.time()
    for batch in infinite(loader):
        if it >= total:
            break
        model.train()
        if d.get("augment", True):
            batch = augment_batch(batch, generator=gen)
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=dev.type, enabled=use_amp):
            outp = model(batch["image"])
            losses = crit({k: v.float() for k, v in outp.items()}, batch["seg"], batch["heatmap"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        lv = losses["loss"].item()
        hist["iter"].append(it)
        hist["loss"].append(lv)
        w.writerow([it, lv, float(losses["dice"]), float(losses["ce"]), float(losses["heatmap"]),
                    sched.get_last_lr()[0], round(time.time() - t0, 1)])
        if it % 10 == 0:
            log.flush()
            print(f"it {it:5d}/{total}  loss {lv:.4f}  dice_l {float(losses['dice']):.3f}  "
                  f"hm {float(losses['heatmap']):.4f}  {time.time() - t0:.0f}s", flush=True)

        if it % t["val_every"] == 0 or it == total:
            print(f"[val] checking {len(va)} validation scans...", flush=True)
            s = summarize(evaluate_files(model, va, val_cfg))
            score = s["dice_mean"] + s["lm_f1"] - 0.01 * (s["lm_err_mm_mean"] if s["lm_f1"] > 0 else 100)
            hist["val_iter"].append(it)
            hist["val_dice"].append(s["dice_mean"])
            hist["val_err"].append(s["lm_err_mm_mean"])
            hist["val_f1"].append(s["lm_f1"])
            print(f"[val] it {it}  dice {s['dice_mean']:.4f}  lm F1 {s['lm_f1']:.3f}  "
                  f"err {s['lm_err_mm_mean']:.2f}mm", flush=True)
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "config": cfg, "iteration": it, "val": s},
                           os.path.join(out, "best.pt.tmp"))
                os.replace(os.path.join(out, "best.pt.tmp"), os.path.join(out, "best.pt"))
                with open(os.path.join(out, "best_val.json"), "w") as f:
                    json.dump({"iteration": it, **s}, f, indent=2)
                print(f"[val] new best model saved (iteration {it})", flush=True)
            save_state(last_path, s)
        elif it % save_every == 0:
            save_state(last_path)
    log.close()
    with open(os.path.join(out, "history.json"), "w") as f:
        json.dump(hist, f)
    curves_figure(hist, os.path.join(out, "training_curves.png"))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
