# HaulRig3D & PA-ArtOcc

<p align="center">
  <b>HaulRig3D: Provenance-Aware and Articulation-Conditioned 3D Semantic Occupancy Prediction for Heavy-Duty Tractor-Semitrailers</b>
</p>

<p align="center">
  Guirong Zhang<sup>1</sup>, Yingfeng Cai<sup>2,*</sup>, Hai Wang<sup>1,*</sup>, Mingchen Wang<sup>2</sup>, Ze Liu<sup>2</sup>, Xinglong Zhang<sup>1</sup>, Tong Luo<sup>3</sup>, Xuanyu Shi<sup>4</sup>, Qingchao Liu<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>School of Automotive and Traffic Engineering, Jiangsu University &nbsp;|&nbsp;
  <sup>2</sup>Automotive Engineering Research Institute, Jiangsu University<br/>
  <sup>3</sup>School of Automobile and Traffic Engineering, Jiangsu University of Technology &nbsp;|&nbsp;
  <sup>4</sup>College of Automobile and Traffic Engineering, Nanjing Forestry University<br/>
  <sup>*</sup>Corresponding authors: <code>caicaixiao0304@126.com</code>, <code>wanghai1019@163.com</code>
</p>

<p align="center">
  <a href="#overview"><img src="https://img.shields.io/badge/Dataset-188%20Scenes%20%7C%2037.6K%20Frames-2E5B88" alt="Dataset"/></a>
  <a href="#benchmark-results"><img src="https://img.shields.io/badge/Benchmark-10%20Models%20%7C%20Full--Map%20Holdout-4E7A3E" alt="Benchmark"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-blue" alt="Code License"/></a>
  <a href="DATA_LICENSE.md"><img src="https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%204.0-orange" alt="Data License"/></a>
</p>

---

## Overview

Heavy-duty tractor-semitrailers in highway logistics routinely mount all perception sensors on the **tractor cab only** (single-platform rig) due to frequent trailer swapping and cabling constraints. However, a 16.02 m articulated box semitrailer continuously blocks the rear field of view and dynamically sweeps into the swing-side visibility corridor during turns (up to $|\psi| = 55.02^\circ$).

This repository provides the official benchmark code, stratified provenance evaluator, and **PA-ArtOcc** implementation for **HaulRig3D**:

1. **HaulRig3D Dataset & Stratified Provenance Protocol**:
   - **188 scenes (37,600 frames @ 10 Hz; 7,520 canonical 2 Hz anchors)** built on a physics-based fifth-wheel articulated Scania tractor-semitrailer in patched CARLA 0.9.13 (median fifth-wheel anchor error **0.36 mm**).
   - **16 synchronized cab-mounted inference sensors**: 8 heterogeneous RGB cameras, 3 LiDARs (128-ch roof + 2×32-ch front bumper), and 5 mmWave radars, strictly isolated from offline overhead GT reference channels.
   - **Per-voxel provenance bitmask (`source_bits`)** tracking onboard direct observations, overhead auxiliary fill, local interpolation, and 0.4 m coarsening mixed-semantic conflicts (`m_mix`), paired with **trailer-centric dynamic evaluation zones** (`Left`, `Right`, `Rear 8 m`, `Swing-Side`, `Opposite-Side`).
   - **Strict Full-Map Holdout**: `Train` (`Town04`, `Town03`: 132 scenes / 5,280 anchors), `Val` (`Town05`: 19 scenes / 760 anchors), `Test` (`Town06`, `Town07`: 37 scenes / 1,480 anchors), covering 8 regular families (`R01–R08`), 5 safety-critical long-tail families (`L01–L05`), and 7 weather/lighting profiles.

2. **PA-ArtOcc (25.70M Params · Zero Test-Time Privilege)**:
   - Multi-modal cab perception fusing 8-camera confidence-weighted 3D-to-2D back-projection, 3-LiDAR `spconv` Sparse ResUNet, and 5-Radar Sparse RadarNet via 1/2-scale cross-modal spatial gating.
   - **ATGE (Articulation-Aware Trailer Geometry Encoding)**: analytically constructs a 4-channel physical prior (Trailer OBB, Roof-LiDAR Slab Ray-OBB Shadow Cone, Signed Lateral Distance, Rear 8 m Mask) from real-time fifth-wheel pose $\mathbf{T}_{T \leftarrow C}$ and modulates 1/2 & 1/1 decoder features via zero-initialized 3D FiLM.
   - **PAWS (Provenance-Aware Weighted Supervision · Training Only)**: weights occupied voxels by observation provenance (`1.25` Onboard / `0.85` Overhead / `0.50` Interp) and suppresses mixed coarsening cells ($\alpha_i = 0.50$) with zero inference-time overhead.

### Cab-Mounted 16-Sensor Rig & Articulated Platform
<p align="center">
  <img src="assets/fig_sensor_rig.png" width="96%" alt="HaulRig3D 16-Sensor Rig Layout"/>
</p>

### Multimodal Input & 3D Semantic Occupancy Ground-Truth Showcase
<p align="center">
  <img src="assets/fig_gt_showcase.png" width="96%" alt="HaulRig3D Ground-Truth Visualization"/>
</p>

### PA-ArtOcc Architecture
<p align="center">
  <img src="assets/fig_pa_artocc_arch.png" width="96%" alt="PA-ArtOcc Architecture"/>
</p>

---

## News & Release Status

- **[Code & Benchmark Results Released]** Full training/evaluation codebase (`haulrig3d/`), 10-experiment configs (`configs/`), and all held-out test metrics JSONs (`results/test_metrics/`) are available in this repository.
- **[2 Hz Benchmark Data & Model Weights]** The complete **HaulRig3D-2Hz Benchmark Cache** (`6.4 GB`, 188 scenes / 7,520 anchors + 0.2 m GT) and all **10 pretrained checkpoints** (`642 MB` total) are packaged for hosting on Hugging Face Datasets / Zenodo (`https://huggingface.co/datasets/<HF_USER>/HaulRig3D-2Hz` — *update `<HF_USER>` after uploading*). Full raw 10 Hz / 0.1 m sequences (`3.2 TB`) are available upon reasonable academic request.

---

## Installation

Tested on Ubuntu 20.04/22.04 with Python 3.10, PyTorch 2.0.0+cu118, `spconv-cu118 2.3.8`, and a single NVIDIA RTX 4090 (24 GB VRAM).

```bash
conda create -n haulrig3d python=3.10 -y
conda activate haulrig3d

# Install PyTorch (match your local CUDA toolkit, e.g. cu118)
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install sparse 3D convolution backend & dependencies
pip install spconv-cu118==2.3.8
pip install -r requirements.txt
```

---

## Data Preparation

### Option A: Download Pre-Built 2 Hz Benchmark Cache (Recommended, 6.4 GB)
Download the sharded `HaulRig3D-2Hz` package from Hugging Face Datasets (or extract the downloaded `.tar` shards into `./data/cache_2hz/`) and verify integrity:
```bash
# Example using Hugging Face CLI:
# hf download <HF_USER>/HaulRig3D-2Hz --repo-type dataset --local-dir ./downloads/HaulRig3D-2Hz
# (cd downloads/HaulRig3D-2Hz/cache_2hz_shards && sha256sum -c SHA256SUMS.txt)
# mkdir -p ./data && for f in downloads/HaulRig3D-2Hz/cache_2hz_shards/*.tar; do tar -xf "$f" -C ./data/; done

python scripts/verify_release.py --data-root ./data/cache_2hz --manifest configs/haulrig3d_articulated_188_scenes.yaml --check-occ02
```
Expected directory layout after extraction:
```text
data/
└── cache_2hz/
    ├── index.json                           # 7,520 anchor metadata across 188 scenes
    ├── anchors/<scene_id>/<frame:05d>.npz   # 8C RGB, 3L, 5R, 0.4 m GT, provenance, poses
    └── occ_02/<scene_id>/<frame:05d>.npz    # 0.2 m high-resolution occupancy GT (for C1)
```

### Option B: Build 2 Hz Cache from Raw 10 Hz / 0.1 m Sequences
```bash
python scripts/build_cache_2hz.py \
  --raw-scenes-dir /path/to/haulrig3d_articulated_188/scenes \
  --manifest configs/haulrig3d_articulated_188_scenes.yaml \
  --out-dir ./data/cache_2hz \
  --workers 8 \
  --build-occ02
```

---

## Training & Evaluation

### Train Full **PA-ArtOcc** (0.4 m, 8C + 3L + 5R + ATGE + PAWS)
```bash
python scripts/train_eval.py \
  --run-name ours_pa_artocc_04 \
  --data-root ./data/cache_2hz \
  --work-dir ./work_dirs \
  --model mm_artocc --res 0.4m --supervision paws \
  --use-radar --use-atge \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2
```

### Evaluate a Pretrained Checkpoint on Val & Held-Out Test Splits
```bash
python scripts/train_eval.py \
  --run-name ours_pa_artocc_04 \
  --data-root ./data/cache_2hz \
  --work-dir ./work_dirs \
  --model mm_artocc --res 0.4m --supervision paws \
  --use-radar --use-atge \
  --eval-only ./work_dirs/runs/ours_pa_artocc_04/best.pt
```

### Reproduce All 10 Benchmark & Ablation Experiments
All exact hyperparameters are stored in [`configs/benchmark_10_experiments.json`](configs/benchmark_10_experiments.json) and can be launched sequentially via:
```bash
bash scripts/run_all_10_experiments.sh ./data/cache_2hz ./work_dirs
```
After completion, aggregate tables and plots with:
```bash
python scripts/summarize_and_plot.py --data-root ./data/cache_2hz --work-dir ./work_dirs
```

---

## Benchmark Results

Held-out test split (**Town06 + Town07**, 37 unseen scenes / 1,480 canonical 2 Hz anchors; full per-class JSONs in [`results/test_metrics/`](results/test_metrics/)):

| Model | Inputs | Res | Sup | Geo-IoU | Sem-mIoU | Clean-mIoU | FG-mIoU | Onb-mIoU | Aux-mIoU | Aux-Rec | Rear | Swing≥5° | \|ψ\|≥10° | Long-Tail | Rain/Fog | Night |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Cam-BEVOcc | 8C (1f) | 0.4m | Full | 49.76 | 22.29 | 22.38 | 22.51 | 29.86 | 17.11 | 55.66 | 15.23 | 19.26 | 18.74 | 21.72 | 27.21 | 23.16 |
| B2: Cam-TempOcc | 8C (4f) | 0.4m | Full | 53.96 | 23.48 | 23.42 | 21.31 | 31.73 | 18.72 | 55.76 | 16.23 | 23.13 | 19.88 | 23.25 | 29.30 | 25.09 |
| B3: LiDAR-SpOcc | 3L | 0.4m | Full | 73.79 | 36.88 | 37.54 | 27.34 | 45.07 | 27.07 | 68.25 | 18.19 | 16.44 | 30.18 | 39.50 | 45.99 | 41.61 |
| A1: LiDAR (Onb-Only) | 3L | 0.4m | Onb-Only | 71.26 | 36.73 | 37.41 | 27.26 | 45.53 | 17.10 | 53.96 | 15.68 | 18.50 | 29.11 | 39.57 | 43.23 | 41.06 |
| A2: LiDAR + PAWS | 3L | 0.4m | PAWS | 73.96 | 36.72 | 37.36 | 26.85 | 45.59 | 26.03 | 67.86 | 19.35 | 15.61 | 29.06 | 39.43 | 43.45 | 41.64 |
| C1: LiDAR (0.2m) | 3L | 0.2m | Full | 67.52 | 35.53 | 35.45 | 25.88 | 46.64 | 25.85 | 68.46 | 15.46 | 20.45 | 26.85 | 39.61 | 41.23 | 40.23 |
| M1: Cam + LiDAR | 8C+3L | 0.4m | Full | 72.34 | 41.27 | 41.80 | 35.05 | 50.56 | 29.43 | 65.18 | 26.88 | 27.83 | 31.78 | 42.18 | 43.84 | 43.70 |
| B4: MM-BEVOcc | 8C+3L+5R | 0.4m | Full | 75.21 | 43.86 | 44.44 | 37.23 | 53.59 | 28.75 | 68.35 | 26.67 | 24.06 | 35.05 | 46.88 | 50.51 | 45.85 |
| M2: MM + ATGE | 8C+3L+5R+ATGE | 0.4m | Full | 75.31 | **45.89** | **46.35** | 38.13 | **55.32** | 29.68 | 67.47 | 30.43 | 30.73 | **40.07** | 46.10 | 48.29 | **48.33** |
| **Ours: PA-ArtOcc** | **8C+3L+5R+ATGE** | **0.4m** | **PAWS** | **75.37** | 45.21 | 45.73 | **38.42** | 55.10 | **29.94** | **69.04** | **33.47** | **31.40** | 36.11 | **47.70** | **51.06** | 46.92 |

### Qualitative Comparison on Held-Out Unseen Maps
<p align="center">
  <img src="assets/fig_qualitative_bev.png" width="96%" alt="Qualitative BEV Comparison"/>
</p>

---

## Repository Structure

```text
HaulRig3D-PA-ArtOcc/
├── haulrig3d/
│   ├── taxonomy.py            # 14-class benchmark taxonomy, sensor specs & voxel grid geometry
│   ├── dataset.py             # 2 Hz multimodal anchor loader + analytic 4-ch ATGE prior builder
│   ├── evaluator.py           # 5-tier streaming provenance & trailer-zone confusion evaluator
│   ├── losses.py              # Provenance-Aware Weighted Supervision (PAWS) composite loss
│   └── models/
│       ├── cam_bevocc.py      # B1 / B2: 8-camera single-frame & 4-frame temporal baselines
│       ├── lidar_spocc.py     # B3 / A1 / A2 / C1: spconv 3D sparse LiDAR baselines (0.4 m & 0.2 m)
│       └── mm_artocc.py       # M1 / B4 / M2 / PA-ArtOcc: tri-modal gated fusion + ATGE FiLM
├── scripts/
│   ├── build_cache_2hz.py     # Coarsen raw 10 Hz / 0.1 m scenes into compact 2 Hz cache
│   ├── train_eval.py          # Unified training & stratified evaluation runner
│   ├── summarize_and_plot.py  # Reproduce Markdown/LaTeX tables & quantitative/qualitative plots
│   ├── verify_release.py      # Verify extracted 2 Hz dataset integrity (188 scenes / 7,520 anchors)
│   └── run_all_10_experiments.sh
├── configs/
│   ├── benchmark_10_experiments.json
│   └── haulrig3d_articulated_188_scenes.yaml
├── results/
│   ├── BENCHMARK_RESULTS_ESWA.md
│   └── test_metrics/*.json
├── assets/
├── LICENSE                    # MIT License (Code)
├── DATA_LICENSE.md            # CC BY-NC-SA 4.0 (Dataset) & third-party asset exclusion notice
└── requirements.txt
```

---

## Licensing & Attribution

- **Source Code**: Released under the [MIT License](LICENSE).
- **HaulRig3D Dataset**: Generated using [CARLA 0.9.13](https://github.com/carla-simulator/carla) (MIT License) and released under **CC BY-NC-SA 4.0** (see [DATA_LICENSE.md](DATA_LICENSE.md)). Third-party proprietary 3D vehicle mesh assets (`.fbx`/`.uasset`) are **not** redistributed in this repository.

---

## Acknowledgments

This work was supported by the National Key Research and Development Program of China under Grant `2023YFB2504400`, the National Natural Science Foundation of China (Grant Nos. `52472433`, `52302496`, `52602707`), and the Jiangsu Province Frontier Technology Research and Development Plan (Grant Nos. `BF2025082`, `BK20230541`).

---

## Citation

If you find **HaulRig3D** or **PA-ArtOcc** useful in your research, please consider citing:

```bibtex
@article{zhang2026haulrig3d,
  title   = {HaulRig3D: Provenance-Aware and Articulation-Conditioned 3D Semantic Occupancy Prediction for Heavy-Duty Tractor-Semitrailers},
  author  = {Zhang, Guirong and Cai, Yingfeng and Wang, Hai and Wang, Mingchen and Liu, Ze and Zhang, Xinglong and Luo, Tong and Shi, Xuanyu and Liu, Qingchao},
  journal = {Expert Systems with Applications},
  year    = {2026},
  note    = {Submitted for publication}
}
```
