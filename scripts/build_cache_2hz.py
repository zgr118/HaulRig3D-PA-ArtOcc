#!/usr/bin/env python3
"""Build compact 2 Hz multimodal cache for HaulRig3D ESWA Benchmark.

For all 188 articulated scenes, extracts the 40 canonical 2 Hz anchors
(frame indices 0, 5, 10, ..., 195 -> 7,520 anchors total) and saves one
self-contained compressed .npz per anchor under:
  <out_dir>/anchors/<scene_id>/<idx:05d>.npz

Also builds an index JSON with split assignments, class voxel counts,
and anchor metadata for instant zero-scan DataLoader startup.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
from pathlib import Path

REPO_ROOT_PKG = Path(__file__).resolve().parents[1]
if str(REPO_ROOT_PKG) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_PKG))
from typing import Any

import numpy as np
import yaml
from PIL import Image

from haulrig3d.taxonomy import (
    CAM_NAMES,
    CLASS_NAMES,
    CLASS_TIE_PRIORITY,
    GRID_02_SHAPE,
    GRID_04_SHAPE,
    GRID_MIN_M,
    IGNORE_INDEX,
    IMG_H,
    IMG_W,
    NATIVE_SHAPE,
    NATIVE_TO_BENCH,
    NUM_CLASSES,
    RADAR_NAMES,
)

MANIFEST_PATH = Path("./configs/haulrig3d_articulated_188_scenes.yaml")
SCENES_ROOT = Path("./raw_data/haulrig3d_articulated_188/scenes")
CACHE_ROOT = Path("./data/cache_2hz")

ANCHOR_INDICES = list(range(0, 200, 5))  # 40 anchors per scene at 2 Hz


def _coarsen_occupancy(
    xyz_native: np.ndarray,
    sem_native: np.ndarray,
    self_mask_native: np.ndarray,
    bits_native: np.ndarray,
    free_packed_native: np.ndarray,
    stride: int,
    out_shape: tuple[int, int, int],
) -> dict[str, np.ndarray]:
    """Coarsen native 0.1 m occupancy to 0.4 m (stride=4) or 0.2 m (stride=2)."""
    nx, ny, nz = out_shape

    # Crop Z < 148 so stride 2 and 4 divide evenly
    crop = xyz_native[:, 2] < 148
    xyz = xyz_native[crop].astype(np.int32)
    sem = sem_native[crop]
    smask = self_mask_native[crop]
    bits = bits_native[crop]

    # Self coarse cells
    self_grid = np.zeros(out_shape, dtype=bool)
    if smask.any():
        sxyz = xyz[smask]
        self_grid[sxyz[:, 0] // stride, sxyz[:, 1] // stride, sxyz[:, 2] // stride] = True

    # Valid non-self mapped voxels
    mapped = NATIVE_TO_BENCH[sem]
    valid = (~smask) & (mapped != IGNORE_INDEX)

    if valid.any():
        vxyz = xyz[valid]
        vsem = mapped[valid]
        vbits = bits[valid]

        gx = vxyz[:, 0] // stride
        gy = vxyz[:, 1] // stride
        gz = vxyz[:, 2] // stride
        flat = (gx * ny + gy) * nz + gz

        uniq_g, inv = np.unique(flat, return_inverse=True)
        n_u = len(uniq_g)
        counts = np.zeros((n_u, NUM_CLASSES), dtype=np.int32)
        np.add.at(counts, (inv, vsem), 1)

        occ_counts = counts[:, 1:]  # classes 1..13
        mixed = (occ_counts > 0).sum(axis=1) >= 2

        scores = np.where(
            occ_counts > 0,
            occ_counts * 16 + CLASS_TIE_PRIORITY[1:][None, :],
            -1,
        )
        win_sem = (np.argmax(scores, axis=1) + 1).astype(np.uint8)

        # Provenance bits aggregated over fine voxels voting for the winning class
        win_match = vsem == win_sem[inv]
        coarse_bits = np.zeros(n_u, dtype=np.uint8)
        np.bitwise_or.at(coarse_bits, inv[win_match], vbits[win_match])

        ux = uniq_g // (ny * nz)
        rem = uniq_g % (ny * nz)
        uy = rem // nz
        uz = rem % nz
        xyz_dtype = np.uint8 if max(out_shape) <= 255 else np.uint16
        occ_xyz = np.stack([ux, uy, uz], axis=1).astype(xyz_dtype)
    else:
        xyz_dtype = np.uint8 if max(out_shape) <= 255 else np.uint16
        occ_xyz = np.zeros((0, 3), dtype=xyz_dtype)
        win_sem = np.zeros((0,), dtype=np.uint8)
        coarse_bits = np.zeros((0,), dtype=np.uint8)
        mixed = np.zeros((0,), dtype=bool)

    # Unpack native free mask (768 * 512 * 149) and downsample via .any()
    n_native_total = 768 * 512 * 149
    free_3d = np.unpackbits(free_packed_native, bitorder="little")[:n_native_total].reshape(768, 512, 149)
    free_crop = free_3d[:, :, :148]
    free_coarse = free_crop.reshape(nx, stride, ny, stride, nz, stride).any(axis=(1, 3, 5))

    # Occupied and self override free
    if len(occ_xyz) > 0:
        free_coarse[occ_xyz[:, 0], occ_xyz[:, 1], occ_xyz[:, 2]] = False
    free_coarse &= ~self_grid

    free_packed = np.packbits(free_coarse.reshape(-1), bitorder="little")
    self_packed = np.packbits(self_grid.reshape(-1), bitorder="little")

    return {
        "xyz": occ_xyz,
        "sem": win_sem,
        "bits": coarse_bits,
        "mixed": mixed,
        "free_packed": free_packed,
        "self_packed": self_packed,
        "free_count": int(free_coarse.sum()),
        "self_count": int(self_grid.sum()),
    }


def _extract_lidar_ego(raw_npz: Any) -> np.ndarray:
    """Merge 3 LiDARs into (N, 5) float16 [x, y, z, intensity, sensor_id] inside grid box."""
    parts = []
    lidar_specs = [
        ("lidar_roof_long_ego_xyz", "lidar_roof_long_sensor_xyzi", 0.0),
        ("lidar_bumper_right_ego_xyz", "lidar_bumper_right_sensor_xyzi", 1.0),
        ("lidar_bumper_left_ego_xyz", "lidar_bumper_left_sensor_xyzi", 2.0),
    ]
    for ego_k, sens_k, sid in lidar_specs:
        xyz = raw_npz[ego_k].astype(np.float32)
        sens = raw_npz[sens_k].astype(np.float32)
        # Filter physical minimum-range housing returns (< 0.5 m from sensor origin)
        s_dist = np.linalg.norm(sens[:, :3], axis=1)
        valid_r = s_dist >= 0.5
        xyz = xyz[valid_r]
        inten = sens[valid_r, 3:4]
        sid_col = np.full((len(xyz), 1), sid, dtype=np.float32)
        parts.append(np.concatenate([xyz, inten, sid_col], axis=1))
    pts = np.concatenate(parts, axis=0)
    # Filter to grid bounds with small 1 m margin in XY for context
    m = (
        (pts[:, 0] >= -26.0) & (pts[:, 0] < 52.0)
        & (pts[:, 1] >= -26.0) & (pts[:, 1] < 26.0)
        & (pts[:, 2] >= -5.2) & (pts[:, 2] < 10.2)
    )
    return pts[m].astype(np.float16)


def _extract_radar_ego(raw_npz: Any, fm_sensors: dict[str, Any]) -> np.ndarray:
    """Transform 5 radars from spherical (vel, az, alt, depth) to ego (N, 5) float32 [x, y, z, vel, sid]."""
    parts = []
    for sid, rname in enumerate(RADAR_NAMES):
        arr = raw_npz[rname].astype(np.float64)  # (N, 4): velocity, azimuth, altitude, depth
        if len(arr) == 0:
            continue
        vel = arr[:, 0]
        az = arr[:, 1]
        alt = arr[:, 2]
        depth = arr[:, 3]
        cos_alt = np.cos(alt)
        xs = depth * cos_alt * np.cos(az)
        ys = depth * cos_alt * np.sin(az)
        zs = depth * np.sin(alt)
        p_s = np.stack([xs, ys, zs], axis=1)

        T_ego_s = np.array(fm_sensors[rname]["T_ego_sensor"], dtype=np.float64)
        p_e = (p_s @ T_ego_s[:3, :3].T) + T_ego_s[:3, 3]
        sid_col = np.full((len(p_e), 1), float(sid), dtype=np.float64)
        parts.append(np.concatenate([p_e, vel[:, None], sid_col], axis=1))

    if not parts:
        return np.zeros((0, 5), dtype=np.float32)
    pts = np.concatenate(parts, axis=0).astype(np.float32)
    m = (
        (pts[:, 0] >= -26.0) & (pts[:, 0] < 52.0)
        & (pts[:, 1] >= -26.0) & (pts[:, 1] < 26.0)
        & (pts[:, 2] >= -5.2) & (pts[:, 2] < 10.2)
    )
    return pts[m]


def _encode_cameras(
    scene_dir: Path,
    frame_idx: int,
    fm_sensors: dict[str, Any],
    jpeg_quality: int = 90,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Resize 8 cab RGB images to (IMG_H, IMG_W) JPEG bytes and compute exact scaled projection matrices."""
    jpegs: list[np.ndarray] = []
    P_img_ego = np.zeros((len(CAM_NAMES), 3, 4), dtype=np.float32)
    K_scaled_all = np.zeros((len(CAM_NAMES), 3, 3), dtype=np.float32)
    T_ego_cam_all = np.zeros((len(CAM_NAMES), 4, 4), dtype=np.float32)

    for ci, cname in enumerate(CAM_NAMES):
        s_meta = fm_sensors[f"{cname}_rgb"]
        orig_w = float(s_meta["width"])
        orig_h = float(s_meta["height"])
        K = np.array(s_meta["K"], dtype=np.float64)
        T_ego_s = np.array(s_meta["T_ego_sensor"], dtype=np.float64)
        T_opt_nat = np.array(s_meta["T_optical_native"], dtype=np.float64)

        sx = IMG_W / orig_w
        sy = IMG_H / orig_h
        K_sc = K.copy()
        K_sc[0, 0] *= sx
        K_sc[0, 2] *= sx
        K_sc[1, 1] *= sy
        K_sc[1, 2] *= sy

        T_opt_ego = T_opt_nat @ np.linalg.inv(T_ego_s)
        P = K_sc @ T_opt_ego[:3, :]

        P_img_ego[ci] = P.astype(np.float32)
        K_scaled_all[ci] = K_sc.astype(np.float32)
        T_ego_cam_all[ci] = T_ego_s.astype(np.float32)

        img_path = scene_dir / "perception_v1" / "camera" / f"rgb_{cname}" / f"{frame_idx:05d}.png"
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            buf = io.BytesIO()
            im_rgb.save(buf, format="JPEG", quality=jpeg_quality)
            jpegs.append(np.frombuffer(buf.getvalue(), dtype=np.uint8).copy())

    return jpegs, P_img_ego, K_scaled_all, T_ego_cam_all


def process_scene(
    scene_meta: dict[str, Any],
    build_occ02: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    sid = scene_meta["scene_id"]
    scene_dir = SCENES_ROOT / sid
    out_anchor_dir = CACHE_ROOT / "anchors" / sid
    out_anchor_dir.mkdir(parents=True, exist_ok=True)
    out_occ02_dir = CACHE_ROOT / "occ_02" / sid
    if build_occ02:
        out_occ02_dir.mkdir(parents=True, exist_ok=True)

    # Read native_frames.jsonl once for forward speed
    speeds = {}
    with open(scene_dir / "native_frames.jsonl") as f:
        for line in f:
            row = json.loads(line)
            speeds[int(row["index"])] = float(row.get("forward_speed_mps", 0.0))

    class_counts_04 = np.zeros(NUM_CLASSES, dtype=np.int64)
    anchor_records = []

    for idx in ANCHOR_INDICES:
        out_path = out_anchor_dir / f"{idx:05d}.npz"
        occ02_path = out_occ02_dir / f"{idx:05d}.npz"

        need_anchor = overwrite or (not out_path.exists())
        need_02 = build_occ02 and (overwrite or (not occ02_path.exists()))

        if not need_anchor and not need_02:
            z_old = np.load(out_path)
            sem = z_old["occ04_sem"]
            if len(sem) > 0:
                bc = np.bincount(sem, minlength=NUM_CLASSES)
                class_counts_04 += bc
            class_counts_04[0] += int(z_old["occ04_free_count"])
            coup = z_old["coupling"]
            anchor_records.append({
                "scene_id": sid,
                "frame_index": idx,
                "split": scene_meta["split"],
                "category": scene_meta["category"],
                "family": scene_meta["family"],
                "map": scene_meta["map"],
                "weather_profile": scene_meta["weather_profile"],
                "yaw_deg": float(coup[0]),
                "abs_yaw_deg": float(abs(coup[0])),
                "speed_mps": float(z_old["forward_speed_mps"]),
                "occ04_n": int(len(sem)),
                "rel_path": f"anchors/{sid}/{idx:05d}.npz",
            })
            continue

        occ_native = np.load(scene_dir / "occupancy" / "observed_native_v1" / f"{idx:05d}.npz")
        xyz_n = occ_native["xyz"]
        sem_n = occ_native["semantic"]
        smask_n = occ_native["self_mask"]
        bits_n = occ_native["source_bits"]
        free_n = occ_native["free_mask_packed"]

        if need_02:
            c02 = _coarsen_occupancy(xyz_n, sem_n, smask_n, bits_n, free_n, stride=2, out_shape=GRID_02_SHAPE)
            np.savez_compressed(
                occ02_path,
                occ02_xyz=c02["xyz"],
                occ02_sem=c02["sem"],
                occ02_bits=c02["bits"],
                occ02_mixed=c02["mixed"],
                occ02_free_packed=c02["free_packed"],
                occ02_self_packed=c02["self_packed"],
                occ02_free_count=np.int32(c02["free_count"]),
            )

        if need_anchor:
            with open(scene_dir / "perception_v1" / "frame_meta" / f"{idx:05d}.json") as f:
                fm = json.load(f)
            raw_npz = np.load(scene_dir / "perception_v1" / "raw" / f"{idx:05d}.npz")

            c04 = _coarsen_occupancy(xyz_n, sem_n, smask_n, bits_n, free_n, stride=4, out_shape=GRID_04_SHAPE)
            lidar_pts = _extract_lidar_ego(raw_npz)
            radar_pts = _extract_radar_ego(raw_npz, fm["sensors"])
            jpegs, P_img_ego, K_scaled, T_ego_cam = _encode_cameras(scene_dir, idx, fm["sensors"])

            plat = fm["platform"]
            coup = plat["coupling"]
            coup_arr = np.array(
                [coup["yaw_deg"], coup["pitch_deg"], coup["roll_deg"], coup["anchor_error_m"]],
                dtype=np.float32,
            )

            save_dict: dict[str, Any] = {
                "carla_frame": np.int64(fm["frame"]),
                "frame_index": np.int32(idx),
                "occ04_xyz": c04["xyz"],
                "occ04_sem": c04["sem"],
                "occ04_bits": c04["bits"],
                "occ04_mixed": c04["mixed"],
                "occ04_free_packed": c04["free_packed"],
                "occ04_self_packed": c04["self_packed"],
                "occ04_free_count": np.int32(c04["free_count"]),
                "lidar_xyzi_sid": lidar_pts,
                "radar_xyzv_sid": radar_pts,
                "P_img_ego": P_img_ego,
                "K_scaled": K_scaled,
                "T_ego_cam": T_ego_cam,
                "T_world_tractor": np.array(plat["tractor"]["T_world_actor"], dtype=np.float64),
                "T_world_trailer": np.array(plat["trailer"]["T_world_actor"], dtype=np.float64),
                "T_tractor_trailer": np.array(plat["T_tractor_trailer"], dtype=np.float32),
                "T_world_trailer_box": np.array(plat["trailer"]["box"]["T_world_box"], dtype=np.float64),
                "trailer_extent_m": np.array(plat["trailer"]["box"]["extent_m"], dtype=np.float32),
                "T_world_tractor_box": np.array(plat["tractor"]["box"]["T_world_box"], dtype=np.float64),
                "tractor_extent_m": np.array(plat["tractor"]["box"]["extent_m"], dtype=np.float32),
                "coupling": coup_arr,
                "forward_speed_mps": np.float32(speeds.get(idx, 0.0)),
            }
            for ci, jb in enumerate(jpegs):
                save_dict[f"rgb_{ci}"] = jb

            np.savez_compressed(out_path, **save_dict)

            if len(c04["sem"]) > 0:
                class_counts_04 += np.bincount(c04["sem"], minlength=NUM_CLASSES)
            class_counts_04[0] += c04["free_count"]

            anchor_records.append({
                "scene_id": sid,
                "frame_index": idx,
                "split": scene_meta["split"],
                "category": scene_meta["category"],
                "family": scene_meta["family"],
                "map": scene_meta["map"],
                "weather_profile": scene_meta["weather_profile"],
                "yaw_deg": float(coup["yaw_deg"]),
                "abs_yaw_deg": float(abs(coup["yaw_deg"])),
                "speed_mps": float(speeds.get(idx, 0.0)),
                "occ04_n": int(len(c04["sem"])),
                "rel_path": f"anchors/{sid}/{idx:05d}.npz",
            })

    return {
        "scene_id": sid,
        "split": scene_meta["split"],
        "class_counts_04": class_counts_04.tolist(),
        "anchors": anchor_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-scenes", type=int, default=0, help="If >0, only process first N scenes (smoke test)")
    parser.add_argument("--build-occ02", action="store_true", help="Also build 0.2 m occupancy cache")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    global MANIFEST_PATH, SCENES_ROOT, CACHE_ROOT
    MANIFEST_PATH = Path(args.manifest)
    SCENES_ROOT = Path(args.raw_scenes_dir)
    CACHE_ROOT = Path(args.out_dir)

    t0 = time.time()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH) as f:
        manifest = yaml.safe_load(f)
    scenes = manifest["scenes"]
    if args.limit_scenes > 0:
        scenes = scenes[: args.limit_scenes]

    print(
        f"Building 2 Hz cache for {len(scenes)} scenes ({len(scenes) * len(ANCHOR_INDICES)} anchors), "
        f"workers={args.workers}, build_occ02={args.build_occ02}"
    )

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(process_scene, sm, args.build_occ02, args.overwrite): sm["scene_id"]
            for sm in scenes
        }
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 10 == 0 or i == len(scenes):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(scenes) - i) / max(rate, 1e-6)
                print(f"  [{i:3d}/{len(scenes)}] elapsed={elapsed:.1f}s, eta={eta:.1f}s")

    # Sort canonically
    order_map = {sm["scene_id"]: idx for idx, sm in enumerate(scenes)}
    results.sort(key=lambda r: order_map[r["scene_id"]])

    all_anchors = []
    split_class_counts = {
        sp: np.zeros(NUM_CLASSES, dtype=np.int64) for sp in ("train", "val", "test")
    }
    for r in results:
        all_anchors.extend(r["anchors"])
        split_class_counts[r["split"]] += np.array(r["class_counts_04"], dtype=np.int64)

    index_obj = {
        "schema": "haulrig3d_eswa_cache_2hz_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_scenes": len(scenes),
        "num_anchors": len(all_anchors),
        "anchor_indices": ANCHOR_INDICES,
        "grid_min_m": GRID_MIN_M.tolist(),
        "grid_04_shape": list(GRID_04_SHAPE),
        "grid_02_shape": list(GRID_02_SHAPE),
        "img_hw": [IMG_H, IMG_W],
        "cam_names": CAM_NAMES,
        "radar_names": RADAR_NAMES,
        "class_names": CLASS_NAMES,
        "split_counts": {
            sp: sum(1 for a in all_anchors if a["split"] == sp) for sp in ("train", "val", "test")
        },
        "split_class_voxels_04": {
            sp: {CLASS_NAMES[c]: int(split_class_counts[sp][c]) for c in range(NUM_CLASSES)}
            for sp in ("train", "val", "test")
        },
        "anchors": all_anchors,
    }
    idx_name = "index.json" if args.limit_scenes == 0 else f"index_smoke_{args.limit_scenes}.json"
    with open(CACHE_ROOT / idx_name, "w") as f:
        json.dump(index_obj, f, ensure_ascii=False, indent=2)

    print(f"Finished in {time.time() - t0:.1f}s! Saved {CACHE_ROOT / idx_name}")


if __name__ == "__main__":
    main()
