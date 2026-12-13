#!/usr/bin/env python3
"""Verify integrity of extracted HaulRig3D 2 Hz benchmark cache and manifests."""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify HaulRig3D-2Hz cache layout and counts.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to extracted cache_2hz/")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/haulrig3d_articulated_188_scenes.yaml"),
        help="Path to 188-scene manifest YAML",
    )
    parser.add_argument("--check-occ02", action="store_true", help="Also verify 0.2 m occ_02 files")
    args = parser.parse_args()

    index_path = args.data_root / "index.json"
    if not index_path.exists():
        print(f"[ERROR] Missing index file: {index_path}", file=sys.stderr)
        return 1

    with index_path.open("r", encoding="utf-8") as f:
        index_data = json.load(f)

    records = index_data["anchors"] if isinstance(index_data, dict) and "anchors" in index_data else index_data
    split_counts = Counter()
    scene_ids = set()
    missing_anchors = 0
    missing_occ02 = 0

    for rec in records:
        sid = rec["scene_id"]
        split = rec["split"]
        fidx = int(rec.get("frame_index", rec.get("frame_idx", 0)))
        scene_ids.add(sid)
        split_counts[split] += 1

        rel_npz = rec.get("rel_path") or f"anchors/{sid}/{fidx:05d}.npz"
        if not (args.data_root / rel_npz).exists():
            missing_anchors += 1

        if args.check_occ02:
            rel_02 = f"occ_02/{sid}/{fidx:05d}.npz"
            if not (args.data_root / rel_02).exists():
                missing_occ02 += 1

    print(f"Scenes present in index.json : {len(scene_ids)} (expected 188)")
    print(f"Total 2 Hz anchor records    : {len(records)} (expected 7520)")
    print(f"Split breakdown              : {dict(split_counts)}")
    print(f"Missing anchor .npz files    : {missing_anchors}")
    if args.check_occ02:
        print(f"Missing 0.2m occ_02 files    : {missing_occ02}")

    if args.manifest.exists():
        with args.manifest.open("r", encoding="utf-8") as f:
            manifest = yaml.safe_load(f)
        print(f"Loaded manifest schema       : {manifest.get('schema', 'unknown')}")

    ok = (len(scene_ids) == 188 and len(records) == 7520 and missing_anchors == 0 and missing_occ02 == 0)
    print("STATUS:", "PASS" if ok else "INCOMPLETE")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
