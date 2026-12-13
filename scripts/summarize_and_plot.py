#!/usr/bin/env python3
"""Aggregate all 10 HaulRig3D ESWA experiments into Markdown/LaTeX tables,
publication-ready English quantitative figures, and qualitative BEV comparisons.
"""

from __future__ import annotations

import io
import json
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image

from haulrig3d.dataset import HaulRig3DDataset
from haulrig3d.models.cam_bevocc import CamBEVOcc
from haulrig3d.models.lidar_spocc import LiDARSpOcc
from haulrig3d.models.mm_artocc import MMArtOcc
from haulrig3d.taxonomy import CLASS_COLORS, CLASS_NAMES, FREE_CLASS, GRID_04_SHAPE, GRID_04_VOXEL_M, GRID_MIN_M, IGNORE_INDEX

WORK_ROOT = Path("./work_dirs")
DATA_ROOT = Path("./data/cache_2hz")
EVAL_DIR = WORK_ROOT / "eval_results"
FIG_DIR = EVAL_DIR / "figures"

C_BLUE = "#1F6AA5"
C_ORANGE = "#E6862A"
C_GREEN = "#2E9F72"
C_RED = "#C84B31"
C_PURPLE = "#7B5EA7"
C_TEAL = "#179AA6"
C_DARK = "#222A35"
C_GRAY = "#7F8C8D"

RUN_META = [
    ("b1_cam_bevocc_04_full", "B1: Cam-BEVOcc", "8C (1f)", "0.4m", "Full"),
    ("b2_cam_tempocc_04_full", "B2: Cam-TempOcc", "8C (4f)", "0.4m", "Full"),
    ("b3_lidar_spocc_04_full", "B3: LiDAR-SpOcc", "3L", "0.4m", "Full"),
    ("a1_lidar_04_onboard_only", "A1: LiDAR (Onb-Only)", "3L", "0.4m", "Onb-Only"),
    ("a2_lidar_04_paws", "A2: LiDAR + PAWS", "3L", "0.4m", "PAWS"),
    ("c1_lidar_02_full", "C1: LiDAR (0.2m)", "3L", "0.2m", "Full"),
    ("m1_cam_lidar_04_full", "M1: Cam + LiDAR", "8C+3L", "0.4m", "Full"),
    ("b4_mm_bevocc_04_full", "B4: MM-BEVOcc", "8C+3L+5R", "0.4m", "Full"),
    ("m2_mm_atge_04_full", "M2: MM + ATGE", "8C+3L+5R+ATGE", "0.4m", "Full"),
    ("ours_pa_artocc_04", "Ours: PA-ArtOcc", "8C+3L+5R+ATGE", "0.4m", "PAWS"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "grid.color": "#DCE1E6",
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf")


def load_all_results() -> dict[str, dict[str, Any]]:
    res = {}
    for key, *_ in RUN_META:
        res[key] = json.load(open(EVAL_DIR / f"{key}_test.json"))
    return res


def plot_main_benchmark(res: dict[str, dict[str, Any]]) -> None:
    keys = [
        ("b1_cam_bevocc_04_full", "Cam\n(1f)"),
        ("b2_cam_tempocc_04_full", "Cam-Temp\n(4f)"),
        ("b3_lidar_spocc_04_full", "LiDAR\nSpOcc"),
        ("m1_cam_lidar_04_full", "Cam+\nLiDAR"),
        ("b4_mm_bevocc_04_full", "MM-BEV\n(+5R)"),
        ("m2_mm_atge_04_full", "MM+\nATGE"),
        ("ours_pa_artocc_04", "PA-ArtOcc\n(Ours)"),
    ]
    x = np.arange(len(keys))
    labels = [k[1] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Panel (a): Overall, Onboard-Direct, Aux-Only, FG-mIoU
    w = 0.20
    series_a = [
        ("Overall mIoU", [res[k]["overall"]["sem_miou"] for k, _ in keys], C_BLUE),
        ("Onboard-Direct mIoU", [res[k]["provenance_surfaces"]["onboard_direct"]["sem_miou"] for k, _ in keys], C_TEAL),
        ("Aux-Only (Occluded) mIoU", [res[k]["provenance_surfaces"]["aux_only"]["sem_miou"] for k, _ in keys], C_ORANGE),
        ("Foreground (FG) mIoU", [res[k]["overall"]["fg_miou"] for k, _ in keys], C_RED),
    ]
    for i, (lbl, vals, col) in enumerate(series_a):
        pos = x + (i - 1.5) * w
        ax1.bar(pos, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        if i in (0, 2):
            for p, v in zip(pos, vals):
                ax1.text(p, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("mIoU (%) on Held-Out Test Maps (Town06/07)")
    ax1.set_ylim(0, 64)
    ax1.grid(axis="y", alpha=0.65)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)
    ax1.set_title("(a) Modality & Architecture Progression by Observation Provenance")

    # Panel (b): Trailer Rear Blind Zone, Swing-Side (>=5 deg), Large-Angle (>=10 deg), Long-Tail
    series_b = [
        ("Trailer Rear Blind Zone", [res[k]["trailer_zones"]["rear"]["sem_miou"] for k, _ in keys], C_PURPLE),
        ("Swing-Side (|ψ|≥5°)", [res[k]["trailer_zones"]["swing_same_ge5"]["sem_miou"] for k, _ in keys], C_RED),
        ("Large-Angle (|ψ|≥10°)", [res[k]["by_angle"]["ge_10deg"]["sem_miou"] for k, _ in keys], C_ORANGE),
        ("Long-Tail (L01–L05)", [res[k]["by_category"]["longtail"]["sem_miou"] for k, _ in keys], C_GREEN),
    ]
    for i, (lbl, vals, col) in enumerate(series_b):
        pos = x + (i - 1.5) * w
        ax2.bar(pos, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        if i in (0, 3):
            for p, v in zip(pos, vals):
                ax2.text(p, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("mIoU (%) on Challenging Articulated & Long-Tail Regimes")
    ax2.set_ylim(0, 56)
    ax2.grid(axis="y", alpha=0.65)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)
    ax2.set_title("(b) Gains in Trailer Blind Zone, Sharp Turns & Long-Tail Scenarios")

    fig.tight_layout()
    save_fig(fig, "eswa_fig1_main_benchmark")


def plot_ablations_and_classes(res: dict[str, dict[str, Any]]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.05, 1.45]}
    )

    # Panel (a): Provenance Supervision Ablation (LiDAR-SpOcc 0.4 m)
    sup_runs = [
        ("a1_lidar_04_onboard_only", "Onboard-Only", C_GRAY),
        ("b3_lidar_spocc_04_full", "Full (Equal)", C_BLUE),
        ("a2_lidar_04_paws", "PAWS (Ours)", C_RED),
    ]
    metrics_a = [
        ("Geo-IoU", lambda r: r["overall"]["geo_iou"]),
        ("Onb\nmIoU", lambda r: r["provenance_surfaces"]["onboard_direct"]["sem_miou"]),
        ("Aux\nmIoU", lambda r: r["provenance_surfaces"]["aux_only"]["sem_miou"]),
        ("Aux\nRecall", lambda r: r["provenance_surfaces"]["aux_only"]["geo_recall"]),
        ("Rear\nmIoU", lambda r: r["trailer_zones"]["rear"]["sem_miou"]),
    ]
    xa = np.arange(len(metrics_a))
    wa = 0.25
    for i, (rk, rlbl, col) in enumerate(sup_runs):
        vals = [fn(res[rk]) for _, fn in metrics_a]
        pos = xa + (i - 1) * wa
        ax1.bar(pos, vals, width=wa, color=col, edgecolor="white", label=rlbl)
        for p, v in zip(pos, vals):
            ax1.text(p, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color=C_DARK)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([m[0] for m in metrics_a], fontsize=8.3)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 92)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.8)
    ax1.set_title("(a) Ablation A: Supervision Provenance")

    # Panel (b): Resolution Ablation 0.4m vs 0.2m on fine/thin classes
    thin_cls = ["RoadLine", "Obstacle", "VRU", "Sidewalk", "PoleSign", "Road"]
    v04 = [res["b3_lidar_spocc_04_full"]["overall"]["per_class_iou"][c] for c in thin_cls]
    v02 = [res["c1_lidar_02_full"]["overall"]["per_class_iou"][c] for c in thin_cls]
    xb = np.arange(len(thin_cls))
    wb = 0.34
    ax2.bar(xb - wb / 2, v04, width=wb, color=C_BLUE, edgecolor="white", label="0.4 m (B3)")
    ax2.bar(xb + wb / 2, v02, width=wb, color=C_ORANGE, edgecolor="white", label="0.2 m (C1)")
    for xi, a, b in zip(xb, v04, v02):
        ax2.text(xi - wb / 2, a + 0.8, f"{a:.1f}", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
        ax2.text(xi + wb / 2, b + 0.8, f"{b:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_RED)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(thin_cls, fontsize=8.2, rotation=18)
    ax2.set_ylabel("Class IoU (%)")
    ax2.set_ylim(0, 74)
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.set_title("(b) Ablation C: 0.4 m vs 0.2 m Thin Classes")

    # Panel (c): Per-Class IoU Heatmap across 6 key models
    hm_runs = [
        ("b1_cam_bevocc_04_full", "B1: Cam"),
        ("b2_cam_tempocc_04_full", "B2: Cam-Temp"),
        ("b3_lidar_spocc_04_full", "B3: LiDAR"),
        ("b4_mm_bevocc_04_full", "B4: MM-BEV"),
        ("m2_mm_atge_04_full", "M2: MM+ATGE"),
        ("ours_pa_artocc_04", "Ours: PA-ArtOcc"),
    ]
    cls13 = CLASS_NAMES[1:]
    mat = np.zeros((len(hm_runs), len(cls13)), dtype=np.float32)
    for i, (rk, _) in enumerate(hm_runs):
        for j, cname in enumerate(cls13):
            mat[i, j] = res[rk]["overall"]["per_class_iou"][cname]

    im = ax3.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=80)
    for i in range(len(hm_runs)):
        for j in range(len(cls13)):
            v = mat[i, j]
            ax3.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.2,
                     color="white" if v >= 45 else C_DARK, fontweight="bold" if i >= 4 else "normal")
    short_cls = ["Road", "RdLine", "Sdwalk", "Terrain", "Veget.", "Build.", "Wall", "Barrier", "Pole/S", "Car", "HvyVeh", "VRU", "Obst."]
    ax3.set_xticks(np.arange(len(cls13)))
    ax3.set_xticklabels(short_cls, fontsize=7.6, rotation=35, ha="right")
    ax3.set_yticks(np.arange(len(hm_runs)))
    ax3.set_yticklabels([lbl for _, lbl in hm_runs], fontsize=8.0)
    ax3.set_title("(c) Per-Class Test IoU (%) Across Benchmarks")
    fig.colorbar(im, ax=ax3, fraction=0.04, pad=0.02)

    fig.tight_layout()
    save_fig(fig, "eswa_fig2_ablations_and_classes")


def _sem_grid_to_bev_rgb(sem_3d: np.ndarray) -> np.ndarray:
    """Project (X, Y, Z) semantic grid (0=Free, 1..13=Occ, 255=Ignore) to top-down RGB (X_top, Y_right)."""
    nx, ny, nz = sem_3d.shape
    occ = (sem_3d >= 1) & (sem_3d <= 13)
    # Find highest occupied Z index per (x, y)
    z_idx = np.arange(nz)[None, None, :]
    top_z = np.where(occ, z_idx, -1).max(axis=2)
    has_occ = top_z >= 0
    top_cls = np.zeros((nx, ny), dtype=np.uint8)
    xs, ys = np.nonzero(has_occ)
    top_cls[xs, ys] = sem_3d[xs, ys, top_z[xs, ys]]

    img = np.full((nx, ny, 3), 240, dtype=np.uint8)
    img[has_occ] = CLASS_COLORS[top_cls[has_occ]]
    # Flip X so forward (+X) is UP, right (+Y) is RIGHT
    return img[::-1, :, :]


def _prov_grid_to_bev_rgb(gt_3d: np.ndarray, bits_3d: np.ndarray) -> np.ndarray:
    """Project GT provenance to top-down RGB: Blue=Onboard-Direct, Orange=Overhead-Only, Teal=Interp-Only."""
    nx, ny, nz = gt_3d.shape
    occ = (gt_3d >= 1) & (gt_3d <= 13)
    z_idx = np.arange(nz)[None, None, :]
    top_z = np.where(occ, z_idx, -1).max(axis=2)
    has_occ = top_z >= 0
    img = np.full((nx, ny, 3), 240, dtype=np.uint8)
    xs, ys = np.nonzero(has_occ)
    b = bits_3d[xs, ys, top_z[xs, ys]]
    onb = (b & 3) != 0
    oh = (~onb) & ((b & 4) != 0)
    itp = (~onb) & (~oh) & ((b & 8) != 0)
    img[xs[onb], ys[onb]] = [31, 106, 165]   # Blue: Onboard
    img[xs[oh], ys[oh]] = [230, 134, 42]     # Orange: Overhead-Only
    img[xs[itp], ys[itp]] = [23, 154, 166]   # Teal: Interp-Only
    return img[::-1, :, :]


def _draw_box_bev(ax: plt.Axes, T_w_c: np.ndarray, T_w_box: np.ndarray, ext: np.ndarray, color: str) -> None:
    """Overlay tractor/trailer 2D oriented footprint onto BEV image (row = nx-1-ix, col = iy)."""
    nx, ny, _ = GRID_04_SHAPE
    ex, ey = float(ext[0]), float(ext[1])
    corners_b = np.array([
        [ex, ey, 0.0, 1.0],
        [ex, -ey, 0.0, 1.0],
        [-ex, -ey, 0.0, 1.0],
        [-ex, ey, 0.0, 1.0],
        [ex, ey, 0.0, 1.0],
    ], dtype=np.float64)
    T_c_b = np.linalg.inv(T_w_c) @ T_w_box
    c_ego = (corners_b @ T_c_b.T)[:, :3]
    ix = (c_ego[:, 0] - GRID_MIN_M[0]) / GRID_04_VOXEL_M
    iy = (c_ego[:, 1] - GRID_MIN_M[1]) / GRID_04_VOXEL_M
    row = (nx - 1) - ix
    ax.plot(iy, row, color=color, linewidth=1.6)


@torch.no_grad()
def plot_qualitative_bev() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_test = HaulRig3DDataset(
        split="test", load_rgb=True, load_lidar=True, load_radar=True, build_articulation_prior=True
    )

    # Pick 3 iconic TEST samples:
    # 1) Largest articulation angle in test split
    # 2) Long-tail scene in test split (e.g., L01/L02/L03/L04)
    # 3) Rain/Night scene in test split
    idx_turn = max(range(len(ds_test.samples)), key=lambda i: ds_test.samples[i]["abs_yaw_deg"])
    lt_cands = [i for i, s in enumerate(ds_test.samples) if s["category"] == "longtail" and s["frame_index"] == 100]
    idx_lt = lt_cands[0] if lt_cands else 0
    rn_cands = [
        i for i, s in enumerate(ds_test.samples)
        if s["weather_profile"] in ("night_rain_wet", "day_rain_wet", "night_dry") and s["frame_index"] == 100
        and i not in (idx_turn, idx_lt)
    ]
    idx_rn = rn_cands[0] if rn_cands else 10

    chosen = [
        (idx_turn, "Sharp Articulated Turn"),
        (idx_lt, "Long-Tail Scenario"),
        (idx_rn, "Adverse Weather / Night"),
    ]

    # Load 3 models for visual comparison: B1 (Cam), B3 (LiDAR), Ours (PA-ArtOcc)
    m_b1 = CamBEVOcc(pretrained=False).to(device).eval()
    m_b1.load_state_dict(torch.load(WORK_ROOT / "runs/b1_cam_bevocc_04_full/best.pt", map_location=device)["model"])

    m_b3 = LiDARSpOcc().to(device).eval()
    m_b3.load_state_dict(torch.load(WORK_ROOT / "runs/b3_lidar_spocc_04_full/best.pt", map_location=device)["model"])

    m_ours = MMArtOcc(use_radar=True, use_atge=True, pretrained=False).to(device).eval()
    m_ours.load_state_dict(torch.load(WORK_ROOT / "runs/ours_pa_artocc_04/best.pt", map_location=device)["model"])

    fig, axes = plt.subplots(3, 6, figsize=(16.5, 8.8), gridspec_kw={"width_ratios": [1.55, 1, 1, 1, 1, 1]})
    col_titles = [
        "Front-Wide RGB",
        "GT Semantic (BEV)",
        "GT Provenance\n(Blue=Onb, Org=OH)",
        "B1: Cam-BEVOcc",
        "B3: LiDAR-SpOcc",
        "Ours: PA-ArtOcc",
    ]

    for row_i, (s_idx, tag) in enumerate(chosen):
        sample = ds_test[s_idx]
        meta = ds_test.samples[s_idx]
        z_raw = np.load(WORK_ROOT / "cache_2hz" / meta["rel_path"])
        rgb_front = np.asarray(Image.open(io.BytesIO(z_raw["rgb_0"].tobytes())))

        rgb_t = sample["rgb"].unsqueeze(0).to(device)
        P_t = sample["P_img_ego"].unsqueeze(0).to(device)
        ap_t = sample["articulation_prior"].unsqueeze(0).to(device)
        lid = [sample["lidar"]]
        rad = [sample["radar"]]

        with torch.cuda.amp.autocast(dtype=torch.float16):
            p_b1 = m_b1(rgb_t, P_t).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            p_b3 = m_b3(lid).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            p_ours = m_ours(rgb_t, P_t, lid, radar_list=rad, articulation_prior=ap_t).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        gt = sample["gt_sem"].numpy().astype(np.uint8)
        bits = sample["source_bits"].numpy()
        # Mask unknown/self cells in predictions for fair visual comparison inside evaluated space
        eval_mask = gt != IGNORE_INDEX
        p_b1_m = np.where(eval_mask, p_b1, IGNORE_INDEX)
        p_b3_m = np.where(eval_mask, p_b3, IGNORE_INDEX)
        p_ours_m = np.where(eval_mask, p_ours, IGNORE_INDEX)

        T_wc = sample["T_world_tractor"].numpy()
        T_wtb = sample["T_world_trailer_box"].numpy()
        T_wcb = sample["T_world_tractor_box"].numpy()
        t_ext = sample["trailer_extent_m"].numpy()
        c_ext = sample["tractor_extent_m"].numpy()

        # Col 0: Front-Wide RGB
        ax0 = axes[row_i, 0]
        ax0.imshow(rgb_front)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(
            f"{tag}\n{meta['scene_id']} (f={meta['frame_index']})\n"
            f"{meta['map']} | {meta['weather_profile']}\nψ = {meta['yaw_deg']:+.1f}°",
            fontsize=8.2, fontweight="bold",
        )

        bev_panels = [
            _sem_grid_to_bev_rgb(gt),
            _prov_grid_to_bev_rgb(gt, bits),
            _sem_grid_to_bev_rgb(p_b1_m),
            _sem_grid_to_bev_rgb(p_b3_m),
            _sem_grid_to_bev_rgb(p_ours_m),
        ]
        for ci, bimg in enumerate(bev_panels, start=1):
            ax = axes[row_i, ci]
            ax.imshow(bimg)
            _draw_box_bev(ax, T_wc, T_wcb, c_ext, color="#000000")
            _draw_box_bev(ax, T_wc, T_wtb, t_ext, color="#E74C3C")
            ax.set_xticks([]); ax.set_yticks([])

        if row_i == 0:
            for ci, title in enumerate(col_titles):
                axes[0, ci].set_title(title, fontsize=9.5, fontweight="bold")

    # Class legend strip at bottom
    legend_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    patches = [
        mpatches.Patch(facecolor=CLASS_COLORS[c] / 255.0, edgecolor="#444444", label=CLASS_NAMES[c])
        for c in legend_classes
    ]
    patches.append(mpatches.Patch(facecolor="none", edgecolor="#000000", linewidth=1.6, label="Tractor Box"))
    patches.append(mpatches.Patch(facecolor="none", edgecolor="#E74C3C", linewidth=1.6, label="Articulated Trailer Box"))
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=8, fontsize=8.0, frameon=True)

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, "eswa_fig3_qualitative_bev")


def write_markdown_report(res: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# HaulRig3D ESWA Benchmark Results Summary (All 10 Experiments)",
        "",
        "All models trained on `train` (`Town04_Opt` + `Town03_Opt`, 132 scenes / 5,280 2 Hz anchors), "
        "model-selected on `val` (`Town05_Opt`, 19 scenes / 760 anchors), and evaluated once on held-out "
        "`test` (`Town06_Opt` + `Town07_Opt`, 37 scenes / 1,480 anchors).",
        "",
        "## Table 1: Main Benchmark & Ablations (Held-Out Test Split)",
        "",
        "| Model | Inputs | Res | Sup | Geo-IoU | Sem-mIoU | Clean-mIoU | FG-mIoU | Onb-mIoU | Aux-mIoU | Aux-Rec | Left | Right | Rear | Swing≥5° | Opp≥5° | ≥10° | Regular | Long-Tail | Rain/Fog | Night |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label, inp, grid_res, sup in RUN_META:
        r = res[key]
        ov, cl, pr, tz = r["overall"], r["overall_clean_nonmixed"], r["provenance_surfaces"], r["trailer_zones"]
        cat, ang, wg = r["by_category"], r["by_angle"], r["by_weather_group"]
        lines.append(
            f"| {label} | {inp} | {grid_res} | {sup} | "
            f"{ov['geo_iou']:.2f} | **{ov['sem_miou']:.2f}** | {cl['sem_miou']:.2f} | {ov['fg_miou']:.2f} | "
            f"{pr['onboard_direct']['sem_miou']:.2f} | {pr['aux_only']['sem_miou']:.2f} | {pr['aux_only']['geo_recall']:.2f} | "
            f"{tz['left']['sem_miou']:.2f} | {tz['right']['sem_miou']:.2f} | **{tz['rear']['sem_miou']:.2f}** | "
            f"{tz['swing_same_ge5']['sem_miou']:.2f} | {tz['swing_opp_ge5']['sem_miou']:.2f} | "
            f"{ang['ge_10deg']['sem_miou']:.2f} | {cat['regular']['sem_miou']:.2f} | {cat['longtail']['sem_miou']:.2f} | "
            f"{wg['rain_fog']['sem_miou']:.2f} | {wg['night']['sem_miou']:.2f} |"
        )

    lines += [
        "",
        "## Table 2: Per-Class Test IoU (%)",
        "",
        "| Model | " + " | ".join(CLASS_NAMES[1:]) + " |",
        "|---|" + "|".join(["---:"] * 13) + "|",
    ]
    for key, label, *_ in RUN_META:
        pci = res[key]["overall"]["per_class_iou"]
        lines.append("| " + label + " | " + " | ".join(f"{pci[c]:.2f}" for c in CLASS_NAMES[1:]) + " |")

    lines += [
        "",
        "## Generated Figures (`eval_results/figures/`)",
        "- `eswa_fig1_main_benchmark.png` (.pdf): Main benchmark & challenging regime progression",
        "- `eswa_fig2_ablations_and_classes.png` (.pdf): Provenance supervision ablation, 0.4 m vs 0.2 m thin-class ablation, and per-class IoU heatmap",
        "- `eswa_fig3_qualitative_bev.png` (.pdf): Qualitative BEV visual comparison on 3 held-out test scenes (sharp turn, long-tail, adverse weather)",
    ]

    out_md = EVAL_DIR / "BENCHMARK_RESULTS_ESWA.md"
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Saved {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate HaulRig3D ESWA results and generate figures.")
    parser.add_argument("--work-dir", type=str, default="./work_dirs", help="Directory containing runs/ and eval_results/")
    parser.add_argument("--data-root", type=str, default="./data/cache_2hz", help="Path to 2 Hz cache directory")
    args = parser.parse_args()
    global WORK_ROOT, DATA_ROOT, EVAL_DIR, FIG_DIR
    WORK_ROOT = Path(args.work_dir)
    DATA_ROOT = Path(args.data_root)
    EVAL_DIR = WORK_ROOT / "eval_results"
    FIG_DIR = EVAL_DIR / "figures"
    setup_style()
    res = load_all_results()
    print("Generating ESWA benchmark figures & tables...")
    plot_main_benchmark(res)
    plot_ablations_and_classes(res)
    plot_qualitative_bev()
    write_markdown_report(res)
    print("Done!")


if __name__ == "__main__":
    main()
