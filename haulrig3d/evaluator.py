"""Unified Stratified 3D Occupancy Evaluator for HaulRig3D ESWA Benchmark.

Accumulates confusion matrices in streaming fashion across validation/test sets
and reports:
  1. Overall Geo-IoU, Sem-mIoU (13 occupied classes), FG-mIoU, BG-mIoU, per-class IoU
  2. Clean-boundary Sem-mIoU (excluding coarsening mixed-semantic cells)
  3. Provenance-Stratified metrics (Onboard-Direct vs Overhead-Only vs Interp-Only vs Aux-Only)
  4. Trailer-Centric Dynamic Regions (Left, Right, Rear + Swing-Side vs Opposite-Side at |yaw|>=5/10 deg)
  5. Scenario Category (Regular vs Long-Tail), Articulation Angle Bins, Weather Groups, and Per-Family
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from haulrig3d.taxonomy import (
    BACKGROUND_CLASSES,
    CLASS_NAMES,
    FOREGROUND_CLASSES,
    FREE_CLASS,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    GRID_MIN_M,
    IGNORE_INDEX,
    NUM_CLASSES,
)

WEATHER_GROUP_MAP = {
    "day_clear": "clear_overcast",
    "day_overcast": "clear_overcast",
    "dawn_dusk": "dawn_dusk",
    "day_rain_wet": "rain_fog",
    "day_fog": "rain_fog",
    "night_dry": "night",
    "night_rain_wet": "night",
}


class ConfusionAccumulator:
    """Fast 14x14 confusion matrix accumulator (0=Free, 1..13=Semantic)."""

    def __init__(self) -> None:
        self.cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    def update(self, gt: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> None:
        if mask is not None:
            valid = mask & (gt != IGNORE_INDEX)
        else:
            valid = gt != IGNORE_INDEX
        if not np.any(valid):
            return
        g = gt[valid].astype(np.int64)
        p = pred[valid].astype(np.int64)
        idx = g * NUM_CLASSES + p
        self.cm += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    def compute(self) -> dict[str, Any]:
        cm = self.cm
        total = int(cm.sum())
        if total == 0:
            return {"total_voxels": 0, "geo_iou": 0.0, "sem_miou": 0.0}

        # Geometric IoU: occupied (1..13) vs free (0)
        tp_occ = int(cm[1:, 1:].sum())
        fn_occ = int(cm[1:, 0].sum())
        fp_occ = int(cm[0, 1:].sum())
        gt_occ = tp_occ + fn_occ
        geo_iou = tp_occ / max(tp_occ + fp_occ + fn_occ, 1) * 100.0
        geo_recall = tp_occ / max(gt_occ, 1) * 100.0
        geo_prec = tp_occ / max(tp_occ + fp_occ, 1) * 100.0

        # Per-class IoU & Recall for classes 1..13
        per_class_iou = {}
        per_class_recall = {}
        per_class_gt = {}
        valid_ious = []
        fg_ious = []
        bg_ious = []
        for c in range(1, NUM_CLASSES):
            tp = int(cm[c, c])
            gt_c = int(cm[c, :].sum())
            pred_c = int(cm[:, c].sum())
            denom = gt_c + pred_c - tp
            per_class_gt[CLASS_NAMES[c]] = gt_c
            if gt_c > 0:
                iou = tp / max(denom, 1) * 100.0
                rec = tp / gt_c * 100.0
                per_class_iou[CLASS_NAMES[c]] = round(iou, 2)
                per_class_recall[CLASS_NAMES[c]] = round(rec, 2)
                valid_ious.append(iou)
                if c in FOREGROUND_CLASSES:
                    fg_ious.append(iou)
                elif c in BACKGROUND_CLASSES:
                    bg_ious.append(iou)
            else:
                per_class_iou[CLASS_NAMES[c]] = None
                per_class_recall[CLASS_NAMES[c]] = None

        sem_acc_occ = int(np.trace(cm[1:, 1:])) / max(gt_occ, 1) * 100.0
        return {
            "total_voxels": total,
            "gt_occ_voxels": gt_occ,
            "geo_iou": round(geo_iou, 2),
            "geo_recall": round(geo_recall, 2),
            "geo_precision": round(geo_prec, 2),
            "sem_miou": round(float(np.mean(valid_ious)) if valid_ious else 0.0, 2),
            "fg_miou": round(float(np.mean(fg_ious)) if fg_ious else 0.0, 2),
            "bg_miou": round(float(np.mean(bg_ious)) if bg_ious else 0.0, 2),
            "occ_sem_acc": round(sem_acc_occ, 2),
            "per_class_iou": per_class_iou,
            "per_class_recall": per_class_recall,
            "per_class_gt": per_class_gt,
        }


def compute_trailer_zone_masks(
    T_world_tractor: np.ndarray,
    T_world_trailer_box: np.ndarray,
    T_world_tractor_box: np.ndarray,
    trailer_extent_m: np.ndarray,
    tractor_extent_m: np.ndarray,
    grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
    voxel_size: float = GRID_04_VOXEL_M,
) -> dict[str, np.ndarray]:
    """Compute exact Left, Right, and Rear trailer-centric masks on the evaluation grid."""
    nx, ny, nz = grid_shape
    xs = GRID_MIN_M[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size
    ys = GRID_MIN_M[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size
    zs = GRID_MIN_M[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size

    T_tb_c = (np.linalg.inv(T_world_trailer_box) @ T_world_tractor).astype(np.float32)
    T_cb_c = (np.linalg.inv(T_world_tractor_box) @ T_world_tractor).astype(np.float32)

    R_t, t_t = T_tb_c[:3, :3], T_tb_c[:3, 3]
    px = xs[:, None, None] * R_t[0, 0] + ys[None, :, None] * R_t[0, 1] + zs[None, None, :] * R_t[0, 2] + t_t[0]
    py = xs[:, None, None] * R_t[1, 0] + ys[None, :, None] * R_t[1, 1] + zs[None, None, :] * R_t[1, 2] + t_t[1]
    pz = xs[:, None, None] * R_t[2, 0] + ys[None, :, None] * R_t[2, 1] + zs[None, None, :] * R_t[2, 2] + t_t[2]

    R_c, t_c = T_cb_c[:3, :3], T_cb_c[:3, 3]
    cx = xs[:, None, None] * R_c[0, 0] + ys[None, :, None] * R_c[0, 1] + zs[None, None, :] * R_c[0, 2] + t_c[0]
    cy = xs[:, None, None] * R_c[1, 0] + ys[None, :, None] * R_c[1, 1] + zs[None, None, :] * R_c[1, 2] + t_c[1]

    ex, ey, ez = [float(v) for v in trailer_extent_m]
    cex, cey, _ = [float(v) for v in tractor_extent_m]

    not_tractor = ~((np.abs(cx) <= cex) & (np.abs(cy) <= cey))
    z_band = (pz >= -ez - 0.5) & (pz <= -ez + 3.0)

    return {
        "left": not_tractor & z_band & (np.abs(px) <= ex) & (py >= -(ey + 3.0)) & (py < -ey),
        "right": not_tractor & z_band & (np.abs(px) <= ex) & (py > ey) & (py <= ey + 3.0),
        "rear": not_tractor & z_band & (px >= -(ex + 8.0)) & (px < -ex) & (np.abs(py) <= ey + 3.0),
    }


class HaulRig3DEvaluator:
    def __init__(
        self,
        grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
        voxel_size: float = GRID_04_VOXEL_M,
    ) -> None:
        self.grid_shape = grid_shape
        self.voxel_size = voxel_size
        self.num_frames = 0
        self.overall = ConfusionAccumulator()
        self.overall_clean = ConfusionAccumulator()  # excluding mixed_sem coarse cells

        # Provenance buckets (evaluated on occupied surfaces + shared free space for mIoU, plus surface-only acc/recall)
        self.provenance: dict[str, ConfusionAccumulator] = {
            "onboard_direct": ConfusionAccumulator(),
            "overhead_only": ConfusionAccumulator(),
            "interp_only": ConfusionAccumulator(),
            "aux_only": ConfusionAccumulator(),
        }
        self.trailer_zones: dict[str, ConfusionAccumulator] = {
            "left": ConfusionAccumulator(),
            "right": ConfusionAccumulator(),
            "rear": ConfusionAccumulator(),
            "swing_same_ge5": ConfusionAccumulator(),
            "swing_opp_ge5": ConfusionAccumulator(),
            "swing_same_ge10": ConfusionAccumulator(),
            "swing_opp_ge10": ConfusionAccumulator(),
        }
        self.by_category: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_angle: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_weather_group: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_weather: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_family: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)

    def update_sample(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        source_bits: np.ndarray,
        mixed_mask: np.ndarray,
        T_world_tractor: np.ndarray,
        T_world_trailer_box: np.ndarray,
        T_world_tractor_box: np.ndarray,
        trailer_extent_m: np.ndarray,
        tractor_extent_m: np.ndarray,
        yaw_deg: float,
        category: str,
        family: str,
        weather_profile: str,
    ) -> None:
        self.num_frames += 1
        self.overall.update(gt, pred)
        self.overall_clean.update(gt, pred, mask=~mixed_mask)

        # Provenance subsets (occupied voxels stratified by source_bits; GT=Free excluded from provenance surface recall/acc)
        occ_gt = (gt != IGNORE_INDEX) & (gt != FREE_CLASS)
        has_onb = (source_bits & 3) != 0
        has_oh = (source_bits & 4) != 0
        has_itp = (source_bits & 8) != 0

        self.provenance["onboard_direct"].update(gt, pred, mask=occ_gt & has_onb)
        self.provenance["overhead_only"].update(gt, pred, mask=occ_gt & (~has_onb) & has_oh)
        self.provenance["interp_only"].update(gt, pred, mask=occ_gt & (~has_onb) & (~has_oh) & has_itp)
        self.provenance["aux_only"].update(gt, pred, mask=occ_gt & (~has_onb) & (has_oh | has_itp))

        # Trailer-centric dynamic regions (include both free & occupied in the local 3D region!)
        zones = compute_trailer_zone_masks(
            T_world_tractor, T_world_trailer_box, T_world_tractor_box,
            trailer_extent_m, tractor_extent_m,
            grid_shape=self.grid_shape, voxel_size=self.voxel_size,
        )
        for zn in ("left", "right", "rear"):
            self.trailer_zones[zn].update(gt, pred, mask=zones[zn])

        abs_yaw = abs(yaw_deg)
        if abs_yaw >= 5.0:
            same_m = zones["right"] if yaw_deg > 0 else zones["left"]
            opp_m = zones["left"] if yaw_deg > 0 else zones["right"]
            self.trailer_zones["swing_same_ge5"].update(gt, pred, mask=same_m)
            self.trailer_zones["swing_opp_ge5"].update(gt, pred, mask=opp_m)
        if abs_yaw >= 10.0:
            same_m = zones["right"] if yaw_deg > 0 else zones["left"]
            opp_m = zones["left"] if yaw_deg > 0 else zones["right"]
            self.trailer_zones["swing_same_ge10"].update(gt, pred, mask=same_m)
            self.trailer_zones["swing_opp_ge10"].update(gt, pred, mask=opp_m)

        # Condition stratifications
        self.by_category[category].update(gt, pred)
        self.by_family[family].update(gt, pred)
        self.by_weather[weather_profile].update(gt, pred)
        self.by_weather_group[WEATHER_GROUP_MAP.get(weather_profile, weather_profile)].update(gt, pred)

        if abs_yaw < 2.0:
            abin = "lt_2deg"
        elif abs_yaw < 5.0:
            abin = "2_to_5deg"
        elif abs_yaw < 10.0:
            abin = "5_to_10deg"
        else:
            abin = "ge_10deg"
        self.by_angle[abin].update(gt, pred)

    def summarize(self) -> dict[str, Any]:
        return {
            "num_frames": self.num_frames,
            "overall": self.overall.compute(),
            "overall_clean_nonmixed": self.overall_clean.compute(),
            "provenance_surfaces": {k: v.compute() for k, v in self.provenance.items()},
            "trailer_zones": {k: v.compute() for k, v in self.trailer_zones.items()},
            "by_category": {k: v.compute() for k, v in sorted(self.by_category.items())},
            "by_angle": {k: v.compute() for k, v in sorted(self.by_angle.items())},
            "by_weather_group": {k: v.compute() for k, v in sorted(self.by_weather_group.items())},
            "by_weather": {k: v.compute() for k, v in sorted(self.by_weather.items())},
            "by_family": {k: v.compute() for k, v in sorted(self.by_family.items())},
        }

    def save_json(self, path: str | Path) -> dict[str, Any]:
        res = self.summarize()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        return res
