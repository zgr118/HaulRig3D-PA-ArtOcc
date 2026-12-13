"""Unified PyTorch Dataset for HaulRig3D ESWA Benchmark.

Loads pre-cached 2 Hz anchors from ./data/cache_2hz/
with configurable modalities (RGB, LiDAR, Radar), optional multi-frame temporal
history, optional 0.2 m GT, and real-time articulation-aware 3D trailer priors.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from haulrig3d.taxonomy import (
    FREE_CLASS,
    GRID_02_SHAPE,
    GRID_02_VOXEL_M,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    GRID_MIN_M,
    IGNORE_INDEX,
    IMG_H,
    IMG_W,
    NUM_CLASSES,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _unpack_occ_dense(
    xyz: np.ndarray,
    sem: np.ndarray,
    bits: np.ndarray,
    mixed: np.ndarray,
    free_packed: np.ndarray,
    self_packed: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct dense (gt_sem, source_bits, mixed_mask, self_mask) grids."""
    n_tot = int(np.prod(shape))
    free_mask = np.unpackbits(free_packed, bitorder="little")[:n_tot].reshape(shape).astype(bool)
    self_mask = np.unpackbits(self_packed, bitorder="little")[:n_tot].reshape(shape).astype(bool)

    gt = np.full(shape, IGNORE_INDEX, dtype=np.uint8)
    gt[free_mask] = FREE_CLASS

    src_bits = np.zeros(shape, dtype=np.uint8)
    mixed_grid = np.zeros(shape, dtype=bool)

    if len(xyz) > 0:
        ix, iy, iz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        gt[ix, iy, iz] = sem
        src_bits[ix, iy, iz] = bits
        mixed_grid[ix, iy, iz] = mixed

    # Ensure self voxels stay ignored
    gt[self_mask] = IGNORE_INDEX
    return gt, src_bits, mixed_grid, self_mask


def compute_trailer_prior_grid(
    T_world_tractor: np.ndarray,
    T_world_trailer_box: np.ndarray,
    trailer_extent_m: np.ndarray,
    grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
    voxel_size: float = GRID_04_VOXEL_M,
) -> np.ndarray:
    """Compute a 4-channel Articulation-Aware Trailer Geometry Prior in tractor frame.

    Uses ONLY platform kinematics (tractor pose + fifth-wheel trailer pose/size),
    zero ground-truth labels:
      ch 0: trailer_box_mask (1 inside trailer OBB, 0 outside)
      ch 1: trailer_shadow_cone (1 in geometric shadow cast by trailer from cab roof LiDAR)
      ch 2: signed_lateral_dist_norm (clipped [-1, 1] lateral coordinate in trailer box frame)
      ch 3: trailer_rear_zone_mask (1 in 8 m rear blind zone behind trailer)
    Returns float32 array of shape (4, nx, ny, nz).
    """
    nx, ny, nz = grid_shape
    xs = GRID_MIN_M[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size
    ys = GRID_MIN_M[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size
    zs = GRID_MIN_M[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size

    # Transform tractor grid centers into trailer box local frame
    T_tb_c = (np.linalg.inv(T_world_trailer_box) @ T_world_tractor).astype(np.float32)
    R = T_tb_c[:3, :3]
    t = T_tb_c[:3, 3]

    # Separable linear transform: p_tb = x*R[:,0] + y*R[:,1] + z*R[:,2] + t
    px = xs[:, None, None] * R[0, 0] + ys[None, :, None] * R[0, 1] + zs[None, None, :] * R[0, 2] + t[0]
    py = xs[:, None, None] * R[1, 0] + ys[None, :, None] * R[1, 1] + zs[None, None, :] * R[1, 2] + t[1]
    pz = xs[:, None, None] * R[2, 0] + ys[None, :, None] * R[2, 1] + zs[None, None, :] * R[2, 2] + t[2]

    ex, ey, ez = [float(v) for v in trailer_extent_m]
    in_box = (np.abs(px) <= ex) & (np.abs(py) <= ey) & (np.abs(pz) <= ez)

    # Geometric shadow from cab roof center (1.0, 0.0, 4.46) in tractor frame -> trailer box frame
    o_c = np.array([1.0, 0.0, 4.46], dtype=np.float32)
    o_tb = R @ o_c + t

    # Vectorized slab ray-AABB test for shadow behind trailer (only need points with px < ex)
    dx = px - o_tb[0]
    dy = py - o_tb[1]
    dz = pz - o_tb[2]
    tmin = np.full(grid_shape, 1e-4, dtype=np.float32)
    tmax = np.full(grid_shape, 1.0 - 1e-4, dtype=np.float32)
    for d_axis, o_axis, h_axis in [(dx, o_tb[0], ex), (dy, o_tb[1], ey), (dz, o_tb[2], ez)]:
        safe_d = np.where(np.abs(d_axis) < 1e-6, 1e-6, d_axis)
        t1 = (-h_axis - o_axis) / safe_d
        t2 = (h_axis - o_axis) / safe_d
        tmin = np.maximum(tmin, np.minimum(t1, t2))
        tmax = np.minimum(tmax, np.maximum(t1, t2))
    shadow = (tmin <= tmax) & (~in_box)

    lat_norm = np.clip(py / (ey + 8.0), -1.0, 1.0)
    z_band = (pz >= -ez - 0.5) & (pz <= -ez + 3.0)
    rear_zone = z_band & (px >= -(ex + 8.0)) & (px < -ex) & (np.abs(py) <= ey + 3.0)

    return np.stack(
        [in_box.astype(np.float32), shadow.astype(np.float32), lat_norm, rear_zone.astype(np.float32)],
        axis=0,
    )


class HaulRig3DDataset(Dataset):
    def __init__(
        self,
        cache_root: str | Path = "./data/cache_2hz",
        split: str = "train",
        load_rgb: bool = False,
        load_lidar: bool = True,
        load_radar: bool = False,
        load_occ02: bool = False,
        num_history: int = 0,
        build_articulation_prior: bool = False,
        augment: bool = False,
        index_file: str = "index.json",
    ) -> None:
        self.cache_root = Path(cache_root)
        self.split = split
        self.load_rgb = load_rgb
        self.load_lidar = load_lidar
        self.load_radar = load_radar
        self.load_occ02 = load_occ02
        self.num_history = num_history
        self.build_articulation_prior = build_articulation_prior
        self.augment = augment and (split == "train")

        with open(self.cache_root / index_file) as f:
            idx_obj = json.load(f)

        # Group anchors by scene in frame order
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for a in idx_obj["anchors"]:
            if a["split"] != split:
                continue
            by_scene.setdefault(a["scene_id"], []).append(a)

        self.samples: list[dict[str, Any]] = []
        for sid, alist in by_scene.items():
            alist.sort(key=lambda x: x["frame_index"])
            for i in range(num_history, len(alist)):
                entry = dict(alist[i])
                entry["history_paths"] = [alist[i - k]["rel_path"] for k in range(1, num_history + 1)]
                self.samples.append(entry)

    def __len__(self) -> int:
        return len(self.samples)

    def _decode_rgbs(self, z: Any, flip_y: bool = False) -> np.ndarray:
        imgs = np.empty((8, 3, IMG_H, IMG_W), dtype=np.float32)
        for ci in range(8):
            with Image.open(io.BytesIO(z[f"rgb_{ci}"].tobytes())) as im:
                arr = np.asarray(im, dtype=np.float32) / 255.0  # (H, W, 3)
            if flip_y:
                arr = arr[:, ::-1, :].copy()
            imgs[ci] = (arr.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
        return imgs

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.samples[idx]
        z = np.load(self.cache_root / meta["rel_path"])

        # Random lateral (Y) flip augmentation only for pure-LiDAR / single-frame when enabled
        # Note: for multi-camera, flipping Y swaps left/right cameras & alters P_img_ego;
        # keep augment=True safe across all modalities by applying point jitter/dropout + Y-flip only when no RGB.
        flip_y = self.augment and (not self.load_rgb) and (np.random.rand() < 0.5)

        if self.load_occ02:
            occ02_path = self.cache_root / "occ_02" / meta["scene_id"] / f"{meta['frame_index']:05d}.npz"
            z02 = np.load(occ02_path)
            gt, bits, mixed, self_mask = _unpack_occ_dense(
                z02["occ02_xyz"], z02["occ02_sem"], z02["occ02_bits"],
                z02["occ02_mixed"], z02["occ02_free_packed"], z02["occ02_self_packed"],
                GRID_02_SHAPE,
            )
            grid_shape = GRID_02_SHAPE
            voxel_size = GRID_02_VOXEL_M
        else:
            gt, bits, mixed, self_mask = _unpack_occ_dense(
                z["occ04_xyz"], z["occ04_sem"], z["occ04_bits"],
                z["occ04_mixed"], z["occ04_free_packed"], z["occ04_self_packed"],
                GRID_04_SHAPE,
            )
            grid_shape = GRID_04_SHAPE
            voxel_size = GRID_04_VOXEL_M

        if flip_y:
            gt = gt[:, ::-1, :].copy()
            bits = bits[:, ::-1, :].copy()
            mixed = mixed[:, ::-1, :].copy()
            self_mask = self_mask[:, ::-1, :].copy()

        T_w_c = z["T_world_tractor"].astype(np.float64)
        T_w_tb = z["T_world_trailer_box"].astype(np.float64)
        T_w_cb = z["T_world_tractor_box"].astype(np.float64)
        t_ext = z["trailer_extent_m"].astype(np.float32)
        c_ext = z["tractor_extent_m"].astype(np.float32)
        coupling = z["coupling"].astype(np.float32)

        if flip_y:
            # Mirror Y in tractor frame -> flip Y row/col of relative transforms
            F = np.diag([1.0, -1.0, 1.0, 1.0])
            T_w_tb = T_w_c @ F @ np.linalg.inv(T_w_c) @ T_w_tb @ F
            T_w_cb = T_w_c @ F @ np.linalg.inv(T_w_c) @ T_w_cb @ F
            coupling = coupling.copy()
            coupling[0] = -coupling[0]

        item: dict[str, Any] = {
            "scene_id": meta["scene_id"],
            "frame_index": meta["frame_index"],
            "family": meta["family"],
            "category": meta["category"],
            "weather_profile": meta["weather_profile"],
            "map": meta["map"],
            "yaw_deg": float(coupling[0]),
            "coupling": torch.from_numpy(coupling),
            "gt_sem": torch.from_numpy(gt.astype(np.int64)),
            "source_bits": torch.from_numpy(bits),
            "mixed_mask": torch.from_numpy(mixed),
            "self_mask": torch.from_numpy(self_mask),
            "T_world_tractor": torch.from_numpy(T_w_c),
            "T_world_trailer_box": torch.from_numpy(T_w_tb),
            "T_world_tractor_box": torch.from_numpy(T_w_cb),
            "trailer_extent_m": torch.from_numpy(t_ext),
            "tractor_extent_m": torch.from_numpy(c_ext),
        }

        if self.load_lidar:
            pts = z["lidar_xyzi_sid"].astype(np.float32)
            if flip_y:
                pts = pts.copy()
                pts[:, 1] = -pts[:, 1]
            if self.augment and len(pts) > 100:
                # Subtle Gaussian jitter (2 cm) + random 5% point drop
                keep = np.random.rand(len(pts)) > 0.05
                pts = pts[keep]
                pts[:, :3] += np.random.normal(0.0, 0.02, size=(len(pts), 3)).astype(np.float32)
            item["lidar"] = torch.from_numpy(pts)

        if self.load_radar:
            rpts = z["radar_xyzv_sid"].astype(np.float32)
            if flip_y:
                rpts = rpts.copy()
                rpts[:, 1] = -rpts[:, 1]
            item["radar"] = torch.from_numpy(rpts)

        if self.load_rgb:
            item["rgb"] = torch.from_numpy(self._decode_rgbs(z, flip_y=False))
            item["P_img_ego"] = torch.from_numpy(z["P_img_ego"].astype(np.float32))

            if self.num_history > 0:
                hist_rgbs = []
                hist_P = []
                hist_T_curr_prev = []
                T_c_w = np.linalg.inv(T_w_c)
                for hp in meta["history_paths"]:
                    zh = np.load(self.cache_root / hp)
                    hist_rgbs.append(self._decode_rgbs(zh, flip_y=False))
                    hist_P.append(zh["P_img_ego"].astype(np.float32))
                    T_w_prev = zh["T_world_tractor"].astype(np.float64)
                    hist_T_curr_prev.append((T_c_w @ T_w_prev).astype(np.float32))
                item["hist_rgb"] = torch.from_numpy(np.stack(hist_rgbs, axis=0))       # (H, 8, 3, H, W)
                item["hist_P_img_ego"] = torch.from_numpy(np.stack(hist_P, axis=0))    # (H, 8, 3, 4)
                item["hist_T_curr_prev"] = torch.from_numpy(np.stack(hist_T_curr_prev, axis=0))  # (H, 4, 4)

        if self.build_articulation_prior:
            prior = compute_trailer_prior_grid(
                T_w_c, T_w_tb, t_ext, grid_shape=grid_shape, voxel_size=voxel_size
            )
            item["articulation_prior"] = torch.from_numpy(prior)

        return item


def haulrig_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate keeping variable-length point clouds (lidar/radar) as lists."""
    out: dict[str, Any] = {}
    keys = batch[0].keys()
    for k in keys:
        if k in ("lidar", "radar"):
            out[k] = [b[k] for b in batch]
        elif isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = [b[k] for b in batch]
    return out
