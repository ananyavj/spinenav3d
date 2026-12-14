"""Matplotlib figures for qualitative results."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

TAB = plt.get_cmap("tab10")
INST_CMAP = ListedColormap([(0, 0, 0, 0)] + [(*TAB(i % 10)[:3], 0.45) for i in range(30)])


def _aspect(sp_row, sp_col):
    return float(sp_row) / float(sp_col)


def overview_figure(hu, spacing, gt_inst=None, pred_inst=None, gt_pts=None, pred_pts=None,
                    path=None, title=None):
    """Sagittal + coronal slices through the spine with instance overlays and landmarks.
    Columns: CT | ground truth | prediction (if given)."""
    pts_ref = pred_pts if pred_pts is not None and len(pred_pts) else gt_pts
    cx = int(np.median(pts_ref[:, 2])) if pts_ref is not None and len(pts_ref) else hu.shape[2] // 2
    cy = int(np.median(pts_ref[:, 1])) if pts_ref is not None and len(pts_ref) else hu.shape[1] // 2
    cols = [("CT", None, None)]
    if gt_inst is not None:
        cols.append(("Ground truth", gt_inst, gt_pts))
    if pred_inst is not None:
        cols.append(("Prediction", pred_inst, pred_pts))
    fig, axes = plt.subplots(2, len(cols), figsize=(3.6 * len(cols), 7.2), squeeze=False)
    for j, (name, inst, pts) in enumerate(cols):
        for i, (plane, sl, ar, pi) in enumerate([
            ("sagittal", (slice(None), slice(None), cx), _aspect(spacing[0], spacing[1]), 1),
            ("coronal", (slice(None), cy, slice(None)), _aspect(spacing[0], spacing[2]), 2),
        ]):
            ax = axes[i, j]
            ax.imshow(hu[sl], cmap="gray", vmin=-400, vmax=1200, origin="lower", aspect=ar)
            if inst is not None:
                ax.imshow(inst[sl], cmap=INST_CMAP, vmin=0, vmax=30, origin="lower", aspect=ar,
                          interpolation="nearest")
            if pts is not None and len(pts):
                ax.scatter(pts[:, pi], pts[:, 0], c="yellow" if name == "Prediction" else "red",
                           s=22, marker="x" if name == "Prediction" else "o", linewidths=1.5)
            ax.set_title(f"{name} — {plane}", fontsize=9)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
    return fig


def mesh_figure(meshes, path=None, title="3D reconstruction", elev=15, azim=-130):
    """meshes: list of (verts[mm z,y,x], faces). Rendered with matplotlib (no OpenGL),
    with simple Lambertian shading."""
    fig = plt.figure(figsize=(5, 6))
    ax = fig.add_subplot(111, projection="3d")
    light = np.array([0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    allv = []
    for k, (v, f) in enumerate(meshes):
        if len(f) == 0:
            continue
        xyz = v[:, ::-1]
        tri = xyz[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ light)
        colors = np.clip(np.asarray(TAB(k % 10)[:3])[None] * shade[:, None], 0, 1)
        pc = Poly3DCollection(tri, facecolors=colors, edgecolor="none")
        ax.add_collection3d(pc)
        allv.append(xyz)
    if allv:
        allv = np.concatenate(allv)
        mins, maxs = allv.min(0), allv.max(0)
        c, r = (mins + maxs) / 2, (maxs - mins).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
    return fig


def curves_figure(history: dict, path=None):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(history["iter"], history["loss"], lw=1)
    axes[0].set(title="Training loss", xlabel="iteration")
    axes[1].plot(history["val_iter"], history["val_dice"], "o-")
    axes[1].set(title="Validation Dice (bone)", xlabel="iteration", ylim=(0, 1))
    axes[2].plot(history["val_iter"], history["val_err"], "o-", label="mean error (mm)")
    ax2 = axes[2].twinx()
    ax2.plot(history["val_iter"], history["val_f1"], "s--", color="C1", label="F1 @20mm")
    ax2.set_ylim(0, 1.05)
    axes[2].set(title="Validation landmarks", xlabel="iteration", ylabel="mm")
    ax2.set_ylabel("F1")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
    return fig
