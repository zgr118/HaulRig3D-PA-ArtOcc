#!/usr/bin/env python3
"""Unified Training & Stratified Evaluation Runner for HaulRig3D ESWA Benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from haulrig3d.dataset import HaulRig3DDataset, haulrig_collate_fn
from haulrig3d.evaluator import HaulRig3DEvaluator
from haulrig3d.losses import OccupancyLoss, compute_class_weights
from haulrig3d.models.cam_bevocc import CamBEVOcc
from haulrig3d.models.lidar_spocc import LiDARSpOcc
from haulrig3d.models.mm_artocc import MMArtOcc
from haulrig3d.taxonomy import GRID_02_SHAPE, GRID_02_VOXEL_M, GRID_04_SHAPE, GRID_04_VOXEL_M



def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args: argparse.Namespace) -> tuple[torch.nn.Module, dict[str, Any]]:
    grid_shape = GRID_02_SHAPE if args.res == "0.2m" else GRID_04_SHAPE
    voxel_size = GRID_02_VOXEL_M if args.res == "0.2m" else GRID_04_VOXEL_M

    if args.model == "lidar_spocc":
        model = LiDARSpOcc(
            grid_shape=grid_shape,
            voxel_size=voxel_size,
            base_ch=args.base_ch,
            use_articulation_prior=args.use_atge,
            use_radar=args.use_radar,
        )
        ds_cfg = dict(
            load_rgb=False,
            load_lidar=True,
            load_radar=args.use_radar,
            load_occ02=(args.res == "0.2m"),
            num_history=0,
            build_articulation_prior=args.use_atge,
        )
    elif args.model == "cam_bevocc":
        model = CamBEVOcc(
            grid_shape=grid_shape,
            feat_ch=args.cam_ch,
            num_history=args.num_history,
            use_articulation_prior=args.use_atge,
            pretrained=not args.no_pretrained,
        )
        ds_cfg = dict(
            load_rgb=True,
            load_lidar=False,
            load_radar=False,
            load_occ02=False,
            num_history=args.num_history,
            build_articulation_prior=args.use_atge,
        )
    elif args.model == "mm_artocc":
        model = MMArtOcc(
            grid_shape=grid_shape,
            voxel_size=voxel_size,
            base_ch=args.base_ch,
            cam_ch=args.cam_ch,
            use_radar=args.use_radar,
            use_atge=args.use_atge,
            pretrained=not args.no_pretrained,
        )
        ds_cfg = dict(
            load_rgb=True,
            load_lidar=True,
            load_radar=args.use_radar,
            load_occ02=False,
            num_history=0,
            build_articulation_prior=args.use_atge,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    return model, ds_cfg


def forward_model(model: torch.nn.Module, batch: dict[str, Any], args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    art_prior = batch["articulation_prior"].to(device, non_blocking=True) if args.use_atge else None
    if args.model == "lidar_spocc":
        radar = batch["radar"] if args.use_radar else None
        return model(batch["lidar"], radar_list=radar, articulation_prior=art_prior)
    if args.model == "cam_bevocc":
        rgb = batch["rgb"].to(device, non_blocking=True)
        P = batch["P_img_ego"].to(device, non_blocking=True)
        if args.num_history > 0:
            h_rgb = batch["hist_rgb"].to(device, non_blocking=True)
            h_P = batch["hist_P_img_ego"].to(device, non_blocking=True)
            h_T = batch["hist_T_curr_prev"].to(device, non_blocking=True)
            return model(rgb, P, hist_rgb=h_rgb, hist_P_img_ego=h_P, hist_T_curr_prev=h_T, articulation_prior=art_prior)
        return model(rgb, P, articulation_prior=art_prior)
    if args.model == "mm_artocc":
        rgb = batch["rgb"].to(device, non_blocking=True)
        P = batch["P_img_ego"].to(device, non_blocking=True)
        radar = batch["radar"] if args.use_radar else None
        return model(rgb, P, batch["lidar"], radar_list=radar, articulation_prior=art_prior)
    raise ValueError(args.model)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    max_batches: int = 0,
) -> dict[str, Any]:
    model.eval()
    grid_shape = GRID_02_SHAPE if args.res == "0.2m" else GRID_04_SHAPE
    voxel_size = GRID_02_VOXEL_M if args.res == "0.2m" else GRID_04_VOXEL_M
    ev = HaulRig3DEvaluator(grid_shape=grid_shape, voxel_size=voxel_size)

    t0 = time.time()
    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        with autocast(dtype=torch.float16):
            logits = forward_model(model, batch, args, device)
            preds = logits.argmax(dim=1).to(torch.uint8).cpu().numpy()

        B = preds.shape[0]
        gt_np = batch["gt_sem"].numpy()
        bits_np = batch["source_bits"].numpy()
        mixed_np = batch["mixed_mask"].numpy()
        T_wc = batch["T_world_tractor"].numpy()
        T_wtb = batch["T_world_trailer_box"].numpy()
        T_wcb = batch["T_world_tractor_box"].numpy()
        t_ext = batch["trailer_extent_m"].numpy()
        c_ext = batch["tractor_extent_m"].numpy()

        for i in range(B):
            ev.update_sample(
                pred=preds[i],
                gt=gt_np[i],
                source_bits=bits_np[i],
                mixed_mask=mixed_np[i],
                T_world_tractor=T_wc[i],
                T_world_trailer_box=T_wtb[i],
                T_world_tractor_box=T_wcb[i],
                trailer_extent_m=t_ext[i],
                tractor_extent_m=c_ext[i],
                yaw_deg=float(batch["yaw_deg"][i]),
                category=batch["category"][i],
                family=batch["family"][i],
                weather_profile=batch["weather_profile"][i],
            )
    summary = ev.summarize()
    summary["eval_seconds"] = round(time.time() - t0, 1)
    return summary


def format_brief(res: dict[str, Any]) -> str:
    ov = res["overall"]
    cl = res["overall_clean_nonmixed"]
    pr = res["provenance_surfaces"]
    tz = res["trailer_zones"]
    return (
        f"GeoIoU={ov['geo_iou']:.2f} Sem-mIoU={ov['sem_miou']:.2f} (Clean={cl['sem_miou']:.2f}) "
        f"FG={ov['fg_miou']:.2f} | "
        f"OnbAcc={pr['onboard_direct']['occ_sem_acc']:.1f} AuxAcc={pr['aux_only']['occ_sem_acc']:.1f} | "
        f"L/R/Rear-mIoU={tz['left']['sem_miou']:.1f}/{tz['right']['sem_miou']:.1f}/{tz['rear']['sem_miou']:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="./data/cache_2hz", help="Path to HaulRig3D 2 Hz cache directory")
    parser.add_argument("--work-dir", type=str, default="./work_dirs", help="Output root for checkpoints, logs, and eval JSONs")
    parser.add_argument("--model", type=str, default="lidar_spocc", choices=["lidar_spocc", "cam_bevocc", "mm_artocc"])
    parser.add_argument("--res", type=str, default="0.4m", choices=["0.4m", "0.2m"])
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--cam-ch", type=int, default=64)
    parser.add_argument("--num-history", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--supervision", type=str, default="full", choices=["full", "onboard_only", "paws"])
    parser.add_argument("--use-atge", action="store_true")
    parser.add_argument("--use-radar", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int, default=0, help="Smoke test limit")
    parser.add_argument("--max-eval-batches", type=int, default=0, help="Smoke test limit")
    parser.add_argument("--eval-only", type=str, default="", help="Path to checkpoint for eval only")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    work_root = Path(args.work_dir)
    run_dir = work_root / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    model, ds_cfg = build_model(args)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] model={args.model} res={args.res} sup={args.supervision} "
          f"atge={args.use_atge} radar={args.use_radar} params={n_params:.2f}M")

    val_ds = HaulRig3DDataset(cache_root=args.data_root, split="val", augment=False, **ds_cfg)
    test_ds = HaulRig3DDataset(cache_root=args.data_root, split="test", augment=False, **ds_cfg)
    val_loader = DataLoader(
        val_ds, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=haulrig_collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=haulrig_collate_fn,
    )

    if args.eval_only:
        ckpt = torch.load(args.eval_only, map_location=device)
        model.load_state_dict(ckpt["model"])
        val_res = evaluate_split(model, val_loader, args, device, max_batches=args.max_eval_batches)
        test_res = evaluate_split(model, test_loader, args, device, max_batches=args.max_eval_batches)
        print("VAL :", format_brief(val_res))
        print("TEST:", format_brief(test_res))
        with open(run_dir / "val_metrics.json", "w") as f:
            json.dump(val_res, f, indent=2)
        with open(run_dir / "test_metrics.json", "w") as f:
            json.dump(test_res, f, indent=2)
        return

    train_ds = HaulRig3DDataset(cache_root=args.data_root, split="train", augment=True, **ds_cfg)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=True, collate_fn=haulrig_collate_fn,
    )

    class_weights = compute_class_weights(index_json=Path(args.data_root) / "index.json", )
    criterion = OccupancyLoss(class_weights=class_weights, supervision_mode=args.supervision).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = args.max_train_batches if args.max_train_batches > 0 else len(train_loader)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = min(steps_per_epoch, max(total_steps // 15, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=True)

    best_val_miou = -1.0
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        loss_acc = {"ce": 0.0, "dice": 0.0, "geo_dice": 0.0, "total": 0.0}
        n_steps = 0

        for b_idx, batch in enumerate(train_loader):
            if args.max_train_batches > 0 and b_idx >= args.max_train_batches:
                break
            gt = batch["gt_sem"].to(device, non_blocking=True)
            bits = batch["source_bits"].to(device, non_blocking=True)
            mixed = batch["mixed_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(dtype=torch.float16):
                logits = forward_model(model, batch, args, device)
                loss, parts = criterion(logits, gt, bits, mixed)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            for k in loss_acc:
                loss_acc[k] += parts[k]
            n_steps += 1

            if (b_idx + 1) % 200 == 0 or (b_idx + 1) == steps_per_epoch:
                lr_now = optimizer.param_groups[0]["lr"]
                vram_gb = torch.cuda.max_memory_allocated() / 1024**3
                print(
                    f"  Ep {epoch:02d}/{args.epochs:02d} [{b_idx+1:4d}/{steps_per_epoch:4d}] "
                    f"loss={loss_acc['total']/n_steps:.4f} (ce={loss_acc['ce']/n_steps:.3f} "
                    f"dice={loss_acc['dice']/n_steps:.3f} geo={loss_acc['geo_dice']/n_steps:.3f}) "
                    f"lr={lr_now:.2e} vram={vram_gb:.1f}GB ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        ep_rec = {
            "epoch": epoch,
            "train_seconds": round(time.time() - t_ep, 1),
            "train_loss": {k: round(v / max(n_steps, 1), 4) for k, v in loss_acc.items()},
        }

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_res = evaluate_split(model, val_loader, args, device, max_batches=args.max_eval_batches)
            val_miou = val_res["overall"]["sem_miou"]
            print(f"  [VAL Ep {epoch:02d}] {format_brief(val_res)} ({val_res['eval_seconds']}s)", flush=True)
            ep_rec["val_brief"] = {
                "geo_iou": val_res["overall"]["geo_iou"],
                "sem_miou": val_miou,
                "clean_sem_miou": val_res["overall_clean_nonmixed"]["sem_miou"],
                "fg_miou": val_res["overall"]["fg_miou"],
                "onb_acc": val_res["provenance_surfaces"]["onboard_direct"]["occ_sem_acc"],
                "aux_acc": val_res["provenance_surfaces"]["aux_only"]["occ_sem_acc"],
                "rear_miou": val_res["trailer_zones"]["rear"]["sem_miou"],
            }
            if val_miou > best_val_miou:
                best_val_miou = val_miou
                torch.save({"epoch": epoch, "model": model.state_dict(), "val_miou": val_miou}, run_dir / "best.pt")
                with open(run_dir / "best_val_metrics.json", "w") as f:
                    json.dump(val_res, f, indent=2)

        history.append(ep_rec)
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    # Final evaluation of best checkpoint on BOTH val and test splits
    print(f"\n[{args.run_name}] Evaluating best checkpoint (val mIoU={best_val_miou:.2f}) on TEST split...", flush=True)
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    test_res = evaluate_split(model, test_loader, args, device, max_batches=args.max_eval_batches)
    print(f"[{args.run_name}] FINAL TEST (best ep {best_ckpt['epoch']}): {format_brief(test_res)}", flush=True)
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(test_res, f, indent=2)

    # Save also a copy in eval_results/
    eval_dir = work_root / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_eval = eval_dir / f"{args.run_name}_test.json"
    with open(out_eval, "w") as f:
        json.dump(test_res, f, indent=2)
    print(f"Saved test results to {out_eval}")


if __name__ == "__main__":
    main()
