# SpineNav3D

**Multi-task 3D deep learning for CT spine analysis, from segmentation to surgical navigation.**

One 3D network **segments vertebrae and detects their centroids** in CT. The outputs are turned into **patient-specific 3D surface models** (STL). The same CT is then used to **synthesise fluoroscopy images (DRRs)** and to **register the 3D CT to a 2D X-ray**, which is the core step of image-guided spine surgery.

**On 72 held-out real spine CTs (VerSe'20 test split):** bone Dice **0.90**, **98.4%** of vertebrae detected, centroids located to **1.75 mm** (median).

**[Try the live demo](https://huggingface.co/spaces/ananyavj/spinenav3d)** · **[Project website](https://ananyavj.github.io/spinenav3d/)**

![CI](https://github.com/ananyavj/spinenav3d/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-green)

<p align="center"><img src="assets/qualitative_test.png" width="85%"></p>

---

## Why this project

In orthopaedic and spine surgery, a pre-operative CT is used for planning: which vertebra, what screw trajectory, and the 3D anatomy. In the operating room the surgeon only sees 2D fluoroscopy. Linking the two takes four building blocks, and this repository implements each of them end to end:

| Step | What it does here | Clinical role |
|---|---|---|
| **1. Segmentation** | 3D residual U-Net, Dice + CE loss, sliding-window inference with Gaussian blending and flip TTA | Bone anatomy for planning |
| **2. Landmark detection** | Second head regresses Gaussian heatmaps of vertebra centroids. NMS plus sub-voxel parabola fitting. Matched to ground truth with the Hungarian algorithm | Vertebra identification and level checking (avoids wrong-level surgery) |
| **3. 3D reconstruction** | Landmark-seeded instance split, then marching cubes, then per-vertebra STL/OBJ with volume and area | Surgical planning, 3D printing, AR/VR |
| **4. DRR + 2D/3D registration** | Cone-beam C-arm simulator (Beer–Lambert ray casting). Gradient-NCC, coarse-to-fine multi-start Powell over 6 DoF | Fluoroscopy-guided navigation; synthetic X-ray training data |

```mermaid
flowchart LR
    A[CT: DICOM / NIfTI] --> B[Reorient RAS + isotropic resample + HU window]
    B --> C[SpineNet3D<br/>shared 3D ResUNet]
    C --> D[Seg head<br/>bone probability]
    C --> E[Heatmap head<br/>vertebra centroids]
    D --> F[Instance split<br/>landmark-seeded Voronoi]
    E --> F
    F --> G[Marching cubes<br/>per-vertebra STL]
    B --> H[DRR simulator<br/>cone-beam C-arm]
    H --> I[Synthetic X-rays + 2D landmarks]
    H --> J[2D/3D registration<br/>CT ↔ fluoroscopy]
```

## Results

### Real CT: VerSe'20

<!-- VERSE_RESULTS_START -->
**Real CT: VerSe'20 official test split (72 of 72 test CTs, 2 mm isotropic)**, trained on a free Colab T4 after synthetic pre-training; landmark settings tuned on validation scans only (threshold 0.5, min spacing 6.0 mm).

| Metric | Value |
|---|---|
| Bone Dice | **0.902 ± 0.034** |
| HD95 / ASSD | 10.20 / 1.82 mm |
| Vertebra detection precision / recall @ 20 mm | 0.941 / 0.984 |
| Centroid localisation error, mean / median / p95 | 2.13 / 1.75 / 4.27 mm |

<img src="assets/verse_example_0.png" width="49%"> <img src="assets/verse_example_1.png" width="49%">
<!-- VERSE_RESULTS_END -->

Training: 121 training scans (VerSe training split plus 60 scans moved from its validation split), 20 validation scans for checkpoint selection and threshold tuning, and the 72 official test scans used once. 6,000 iterations, about 1.5 GPU-hours. The mean HD95 is pulled up by a few difficult scans; the ASSD of 1.8 mm reflects typical surface accuracy. Per-scan results: [`assets/verse_per_case.csv`](assets/verse_per_case.csv).

<p align="center"><img src="assets/verse_training_curves.png" width="95%"></p>

### Synthetic phantoms (pipeline check)

> These numbers come from procedurally generated CT phantoms (`spinenav/data/synthetic.py`). They show that every part of the pipeline works end to end, and run on a laptop CPU in 15 minutes; they are not clinical performance.

**Synthetic segmentation + landmarks.** Held-out test set of 6 volumes (80³ voxels at 2 mm, 32 vertebrae). Model: 2.0 M parameters, 500 iterations, **15 min on a 2-core CPU**.

| Metric | Value |
|---|---|
| Bone Dice | **0.982 ± 0.003** |
| HD95 / ASSD | 0.0 mm (under 1 voxel) / 0.08 mm |
| Landmark detection (precision / recall @ 20 mm) | **1.00 / 1.00** (32/32 vertebrae) |
| Centroid localisation error, mean / median / p95 | **0.70 / 0.55 / 1.66 mm** |

**2D/3D registration.** 10 random C-arm poses: orbital angle ±30°, ±5° tilt, ±10 mm translation, plus detector noise.

| Metric | Before | After |
|---|---|---|
| mTRE (3D, over vertebra centroids) | 11.1 mm | **0.14 mm** (median 0.09) |
| mPD (2D projection distance at isocentre) | – | **0.06 mm** |
| Success rate (mTRE < 2 mm) | – | **10/10**, about 14 s each on CPU |

The registration target is a DRR of the *same* CT with added noise. This is the standard first sanity check, but it is optimistic: real fluoroscopy adds a domain gap (scatter, image intensifier distortion, soft-tissue motion, tools in the field).

<p align="center">
<img src="assets/training_curves.png" width="95%"><br>
<img src="assets/registration_2d3d.png" width="95%"><br>
<em>Left: simulated X-ray with projected ground-truth centroids (green). Middle and right: edges of the moving DRR (red) and projected centroids (×) before and after registration.</em>
</p>

<p align="center">
<img src="assets/drr_montage.png" width="70%"> <img src="assets/mesh_3d.png" width="26%"><br>
<em>Synthetic X-ray dataset with auto-projected landmarks (no manual labelling) · per-vertebra 3D surface models exported as STL.</em>
</p>

## Quickstart

```bash
git clone https://github.com/ananyavj/spinenav3d.git && cd spinenav3d
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # CPU is enough for the synthetic demo

python scripts/make_synthetic.py --out data/synthetic --n 40         # 40 CT phantoms + split.json
python scripts/train.py --config configs/synthetic.yaml               # ~15 min CPU, ~2 min GPU
python scripts/evaluate.py --ckpt runs/synthetic_baseline/best.pt --split test --figures 2
python scripts/predict.py  --ckpt runs/synthetic_baseline/best.pt \
                           --input data/synthetic/phantom_018.npz --out outputs/demo
python scripts/drr_registration_demo.py --case data/synthetic/phantom_010.npz --trials 10
python scripts/make_drr_dataset.py --data-dir data/synthetic --out data/drr --per-case 10
pytest -q                                                              # 15 unit tests
```

`predict.py` accepts a **NIfTI file, a DICOM folder, or an `.npz` case**. It writes `bone_seg.nii.gz`, `vertebra_instances.nii.gz`, `landmarks.json` (voxel + mm), `meshes/vertebra_XX.stl` and preview PNGs.

## Website: interactive 3D anatomy atlas

`web/` is a single-page site that introduces the project and includes a **3D anatomy explorer** of 666 labelled structures (203 bones, 424 muscles, discs and cartilage). You can rotate, zoom and pan, filter by region, layer and side, search, and turn on atlas-style leader-line labels. Clicking a structure opens its study note. A "vertebral column at a glance" section links each vertebra (C1–L5, sacrum) to the model. The project pipeline and results are presented further down the same page.

```bash
cd web && python -m http.server 8000     # then open http://localhost:8000
```

The GitHub Actions workflow `pages.yml` publishes `web/` to GitHub Pages on every push to `main`. Enable it under *Settings → Pages → Source: GitHub Actions*. The 3D model is built from [BodyParts3D](https://github.com/Kevin-Mattheus-Moerman/BodyParts3D) (© DBCLS, CC BY-SA 2.1 JP) with `web/tools/build_atlas.py`. That script decimates each mesh, sorts it into a body region, adds a study note and exports a 4 MB meshopt-compressed glTF, saved as `atlas_gltf.json` with its buffers embedded so any static host can serve it.

## Training on real CT (VerSe)

**Easiest:** open [`notebooks/verse_colab.ipynb`](notebooks/verse_colab.ipynb) in Google Colab, select a T4 GPU and click *Run all*.

**Manually:**

[VerSe'19/'20](https://github.com/anjany/verse) (MICCAI challenge) provides 300+ spine CTs with voxel-level vertebra labels.

```bash
python scripts/prepare_verse.py --root /path/to/verse20 --out data/verse --spacing 2.0
python scripts/train.py --config configs/verse.yaml --init runs/synthetic_baseline/best.pt   # GPU
python scripts/evaluate.py --ckpt runs/verse_2mm/best.pt --split test --figures 5
```

`prepare_verse.py` reorients to RAS and resamples (linear for CT, nearest for labels). It computes centroids as each label's centre of mass, orders vertebrae superior → inferior and keeps VerSe's official training/validation/test split. For large real CTs, `cache_size` in `configs/verse.yaml` keeps only a few volumes in RAM per worker. The `--init` flag fine-tunes from the synthetic model (sim-to-real pre-training).

## Using a trained model

The trained VerSe model is kept private: try it in the [live demo](https://huggingface.co/spaces/ananyavj/spinenav3d) instead. To use the pipeline on your own data, train a model with [`notebooks/verse_colab.ipynb`](notebooks/verse_colab.ipynb) (about 3 hours on a free Colab GPU, mostly unattended). The notebook saves `final_model.pt`, which runs on any laptop CPU:

```bash
python scripts/predict.py --ckpt final_model.pt --input scan.nii.gz --out outputs/scan   # NIfTI, DICOM folder or .npz
```

## Design decisions

- **Multi-task, single network.** Segmentation and centroid heatmaps share all features. The heatmap head uses a *foreground-weighted* MSE (weight `1 + 10·target`) so the sparse peaks are not drowned out by the ~99% zero background.
- **Heatmaps instead of coordinate regression.** Heatmaps are translation-equivariant and work for a *variable* number of vertebrae per scan. Sub-voxel accuracy comes from a parabola fit on log-intensities, which is exact for Gaussians and verified in `tests/test_data.py`.
- **Instance labels without an instance network.** Bone voxels are assigned to the nearest detected centroid with one Euclidean distance transform (`return_indices=True`), giving a Voronoi split in O(N).
- **GPU-side augmentation.** Random 3D rotation, scale and L–R flip are applied with `affine_grid`/`grid_sample` identically to image (trilinear), labels (nearest) and heatmaps. Intensity scale, shift, gamma and noise are added on top.
- **Robust inference.** Gaussian-weighted sliding window, flip TTA, connected-component filtering, and peak search restricted to the dilated bone mask.
- **Physically based DRR.** HU → linear attenuation (μ_water = 0.02 mm⁻¹), cone-beam geometry (SID 1000 mm, SOD 650 mm), trilinear ray marching. Analytic point projection is unit-tested against rendered images.
- **Registration that avoids local optima.** The periodic spine causes "off-by-one-vertebra" minima. These are handled by a coarse orbital-angle sweep plus multi-start (×3 angles × 3 cranio-caudal offsets) at half resolution, then full-resolution Powell refinement on gradient-NCC.
- **Orientation handled once.** Every loader returns `(z, y, x)` in RAS. DICOM LPS row/column flips are applied in `load_dicom_series`.

## Repository structure

```
spinenav/
  data/
    io.py            NIfTI / DICOM (HU, LPS->RAS) / npz loaders
    synthetic.py     procedural CT spine phantoms (curvature, cortical shell, noise, distractors)
    preprocess.py    HU windowing, isotropic resampling, label centroids
    heatmaps.py      Gaussian heatmaps, NMS + sub-voxel peak fitting
    dataset.py       foreground-biased 3D patch sampler, GPU affine/intensity augmentation
  models/unet3d.py   SpineNet3D: residual 3D U-Net with seg + heatmap heads
  losses.py          soft Dice + CE + weighted heatmap MSE
  metrics.py         Dice, HD95, ASSD, Hungarian landmark matching
  inference.py       sliding window, TTA, post-processing, instance split
  evaluation.py      per-case + summary metrics
  reconstruct.py     marching cubes, STL/OBJ writers, mesh volume/area
  drr.py             cone-beam DRR renderer + landmark projection
  registration.py    2D/3D intensity registration, mTRE / mPD
  viz.py             figures
scripts/             make_synthetic, prepare_verse, train, evaluate, predict,
                     drr_registration_demo, make_drr_dataset
configs/             synthetic.yaml (CPU), verse.yaml (GPU)
notebooks/           verse_colab.ipynb: one-click VerSe'20 training + evaluation on Colab
web/                 single-page site + 3D anatomy atlas (three.js); tools/build_atlas.py
tests/               15 pytest tests (geometry, metrics, model, data)
.github/workflows/   CI (lint, tests, end-to-end smoke run) + GitHub Pages deploy of web/
```

## Limitations & roadmap

- [x] Train and evaluate on real CT (VerSe'20 test split, above)
- [ ] Add per-vertebra labelling (C1–L5 classification head or a graph or sequence model over detected centroids)
- [ ] Compare against nnU-Net and MONAI SwinUNETR baselines
- [ ] Statistical Shape Model (PCA over vertebra meshes) for shape priors and completion of partial vertebrae
- [ ] Learned 2D/3D registration (pose regression from DRRs, then intensity refinement) and evaluation on real fluoroscopy, e.g. the DeepFluoro dataset
- [ ] Domain randomisation for DRRs (scatter, heel effect, distortion) to close the sim-to-real gap
- [ ] Uncertainty estimation (MC dropout; dropout is already in the bottleneck) for clinical QA

## References

- Sekuboyina et al., *VerSe: A Vertebrae labelling and segmentation benchmark for multi-detector CT images*, Medical Image Analysis 2021
- Payer et al., *Coarse to fine vertebrae localization and segmentation with SpatialConfiguration-Net and U-Net*, VISAPP 2020
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 2021
- Çiçek et al., *3D U-Net: learning dense volumetric segmentation from sparse annotation*, MICCAI 2016
- Markelj et al., *A review of 3D/2D registration methods for image-guided interventions*, Medical Image Analysis 2012
- Unberath et al., *DeepDRR: a catalyst for machine learning in fluoroscopy-guided procedures*, MICCAI 2018
- Gao et al., *SyntheX: scaling up learning-based X-ray image analysis through in silico experiments*, Nature Machine Intelligence 2023

## License

MIT. For research and education only; not a medical device.
