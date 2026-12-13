"""Loss functions for HaulRig3D 3D Semantic Occupancy Benchmark.

Supports three supervision regimes for Ablation A:
  - 'full': Standard equal-weight supervision over all labeled non-ignore voxels
  - 'onboard_only': Supervises Free + onboard-direct surfaces only (masks aux surfaces)
  - 'paws': Provenance-Aware Weighted Supervision (weights onboard > overhead > interp,
            and downweights coarsening mixed-semantic boundary cells)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from haulrig3d.taxonomy import CLASS_NAMES, FREE_CLASS, IGNORE_INDEX, NUM_CLASSES


def compute_class_weights(
    index_json: str | Path = "./data/cache_2hz/index.json",
    power: float = 0.25,
    max_weight: float = 8.0,
    free_weight: float = 0.35,
) -> torch.Tensor:
    """Compute smooth inverse-frequency class weights from train split voxel counts."""
    with open(index_json) as f:
        idx = json.load(f)
    counts = np.array([idx["split_class_voxels_04"]["train"][c] for c in CLASS_NAMES], dtype=np.float64)
    occ_counts = counts[1:]
    occ_freq = occ_counts / np.maximum(occ_counts.sum(), 1.0)
    # Smooth power-law inverse frequency normalized so median occupied weight ~ 1.5
    raw_w = (1.0 / np.maximum(occ_freq, 1e-7)) ** power
    raw_w = raw_w / np.median(raw_w) * 1.5
    raw_w = np.clip(raw_w, 0.5, max_weight)
    weights = np.concatenate([[free_weight], raw_w]).astype(np.float32)
    return torch.from_numpy(weights)


class OccupancyLoss(nn.Module):
    def __init__(
        self,
        class_weights: torch.Tensor,
        supervision_mode: str = "full",
        dice_weight: float = 1.0,
        geo_dice_weight: float = 0.5,
        w_onboard: float = 1.25,
        w_overhead: float = 0.85,
        w_interp: float = 0.50,
        w_mixed_factor: float = 0.50,
    ) -> None:
        super().__init__()
        assert supervision_mode in ("full", "onboard_only", "paws")
        self.supervision_mode = supervision_mode
        self.dice_weight = dice_weight
        self.geo_dice_weight = geo_dice_weight
        self.w_onboard = w_onboard
        self.w_overhead = w_overhead
        self.w_interp = w_interp
        self.w_mixed_factor = w_mixed_factor
        self.register_buffer("class_weights", class_weights.float())

    def forward(
        self,
        logits: torch.Tensor,       # (B, C, X, Y, Z)
        gt: torch.Tensor,           # (B, X, Y, Z) int64
        source_bits: torch.Tensor,  # (B, X, Y, Z) uint8
        mixed_mask: torch.Tensor,   # (B, X, Y, Z) bool
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, C, X, Y, Z = logits.shape
        gt_eff = gt

        # Build valid mask & per-voxel provenance spatial weight
        valid = gt_eff != IGNORE_INDEX
        is_occ = valid & (gt_eff != FREE_CLASS)
        has_onb = (source_bits & 3) != 0
        has_oh = (source_bits & 4) != 0

        if self.supervision_mode == "onboard_only":
            # Mask out overhead-only & interp-only occupied surfaces during training
            keep = valid & ((gt_eff == FREE_CLASS) | has_onb)
            gt_eff = torch.where(keep, gt_eff, torch.full_like(gt_eff, IGNORE_INDEX))
            valid = keep
            is_occ = valid & (gt_eff != FREE_CLASS)
            spatial_w = torch.ones_like(gt_eff, dtype=torch.float32)
        elif self.supervision_mode == "paws":
            spatial_w = torch.ones_like(gt_eff, dtype=torch.float32)
            # Assign provenance weights on occupied surfaces
            occ_w = torch.where(
                has_onb,
                torch.full_like(spatial_w, self.w_onboard),
                torch.where(
                    has_oh,
                    torch.full_like(spatial_w, self.w_overhead),
                    torch.full_like(spatial_w, self.w_interp),
                ),
            )
            spatial_w = torch.where(is_occ, occ_w, spatial_w)
            spatial_w = torch.where(is_occ & mixed_mask, spatial_w * self.w_mixed_factor, spatial_w)
        else:
            spatial_w = torch.ones_like(gt_eff, dtype=torch.float32)

        # Memory-efficient masked cross-entropy on valid voxels ONLY!
        # Avoids allocating huge (B, X, Y, Z) intermediate tensors at 0.2 m resolution.
        flat_valid = valid.reshape(-1)
        if not flat_valid.any():
            zero = logits.sum() * 0.0
            return zero, {"ce": 0.0, "dice": 0.0, "geo_dice": 0.0, "total": 0.0}

        logits_flat = logits.permute(0, 2, 3, 4, 1).reshape(-1, C)[flat_valid].float()
        gt_flat = gt_eff.reshape(-1)[flat_valid]
        sw_flat = spatial_w.reshape(-1)[flat_valid]

        ce_raw = F.cross_entropy(logits_flat, gt_flat, weight=self.class_weights, reduction="none")
        # Normalize by weighted class weight sum so loss scale stays invariant across supervision modes
        cw_per_vox = self.class_weights[gt_flat] * sw_flat
        loss_ce = (ce_raw * sw_flat).sum() / cw_per_vox.sum().clamp_min(1.0)

        # Probabilities on valid voxels for Soft Dice + Binary Geo Dice
        probs = F.softmax(logits_flat, dim=-1)  # (N_val, C)

        # Binary occupied vs free Soft Dice (sharpens Geo-IoU)
        p_occ = 1.0 - probs[:, FREE_CLASS]
        t_occ = (gt_flat != FREE_CLASS).float()
        inter_g = (p_occ * t_occ * sw_flat).sum()
        denom_g = ((p_occ + t_occ) * sw_flat).sum()
        loss_geo_dice = 1.0 - (2.0 * inter_g + 1.0) / (denom_g + 1.0)

        # Multi-class Soft Dice over occupied semantic classes 1..C-1 present in batch
        dice_losses = []
        for c in range(1, C):
            tc = (gt_flat == c).float()
            if tc.sum() < 1.0:
                continue
            pc = probs[:, c]
            inter = (pc * tc * sw_flat).sum()
            denom = ((pc + tc) * sw_flat).sum()
            dice_losses.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))
        loss_dice = torch.stack(dice_losses).mean() if dice_losses else loss_ce.new_tensor(0.0)

        total = loss_ce + self.dice_weight * loss_dice + self.geo_dice_weight * loss_geo_dice
        return total, {
            "ce": float(loss_ce.detach().item()),
            "dice": float(loss_dice.detach().item()),
            "geo_dice": float(loss_geo_dice.detach().item()),
            "total": float(total.detach().item()),
        }
