#!/usr/bin/env bash
# Reproduce all 10 HaulRig3D ESWA Benchmark & Ablation Experiments sequentially.
# Usage:
#   bash scripts/run_all_10_experiments.sh [DATA_ROOT] [WORK_DIR]

set -euo pipefail

DATA_ROOT="${1:-./data/cache_2hz}"
WORK_DIR="${2:-./work_dirs}"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "================================================================"
echo "HaulRig3D ESWA 10-Experiment Benchmark Suite"
echo "  DATA_ROOT = ${DATA_ROOT}"
echo "  WORK_DIR  = ${WORK_DIR}"
echo "================================================================"

# B1: 8C Single-Frame Vision Baseline
${PYTHON_BIN} scripts/train_eval.py --run-name b1_cam_bevocc_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model cam_bevocc --res 0.4m --supervision full --num-history 0 \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2

# B2: 8C 4-Frame Temporal Vision Baseline (1.5 s @ 2 Hz)
${PYTHON_BIN} scripts/train_eval.py --run-name b2_cam_tempocc_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model cam_bevocc --res 0.4m --supervision full --num-history 3 \
  --epochs 10 --batch-size 4 --val-batch-size 4 --lr 1e-3 --eval-every 2

# B3: 3L LiDAR Baseline (0.4 m, Full)
${PYTHON_BIN} scripts/train_eval.py --run-name b3_lidar_spocc_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model lidar_spocc --res 0.4m --supervision full \
  --epochs 12 --batch-size 8 --val-batch-size 8 --lr 2e-3 --eval-every 2

# A1: LiDAR Onboard-Only Supervision Ablation
${PYTHON_BIN} scripts/train_eval.py --run-name a1_lidar_04_onboard_only \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model lidar_spocc --res 0.4m --supervision onboard_only \
  --epochs 12 --batch-size 8 --val-batch-size 8 --lr 2e-3 --eval-every 2

# A2: LiDAR + PAWS Supervision Ablation
${PYTHON_BIN} scripts/train_eval.py --run-name a2_lidar_04_paws \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model lidar_spocc --res 0.4m --supervision paws \
  --epochs 12 --batch-size 8 --val-batch-size 8 --lr 2e-3 --eval-every 2

# C1: High-Resolution 0.2 m LiDAR Ablation
${PYTHON_BIN} scripts/train_eval.py --run-name c1_lidar_02_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model lidar_spocc --res 0.2m --supervision full \
  --epochs 8 --batch-size 4 --val-batch-size 4 --lr 2e-3 --eval-every 2

# M1: Camera + LiDAR Gated Fusion
${PYTHON_BIN} scripts/train_eval.py --run-name m1_cam_lidar_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model mm_artocc --res 0.4m --supervision full \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2

# B4: Tri-Modal (Camera + LiDAR + Radar) Baseline
${PYTHON_BIN} scripts/train_eval.py --run-name b4_mm_bevocc_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model mm_artocc --res 0.4m --supervision full --use-radar \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2

# M2: Tri-Modal + ATGE FiLM Conditioning (Full Supervision)
${PYTHON_BIN} scripts/train_eval.py --run-name m2_mm_atge_04_full \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model mm_artocc --res 0.4m --supervision full --use-radar --use-atge \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2

# Ours: Full PA-ArtOcc (Tri-Modal + ATGE FiLM + PAWS Supervision)
${PYTHON_BIN} scripts/train_eval.py --run-name ours_pa_artocc_04 \
  --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}" \
  --model mm_artocc --res 0.4m --supervision paws --use-radar --use-atge \
  --epochs 10 --batch-size 6 --val-batch-size 6 --lr 1e-3 --eval-every 2

# Aggregate tables & figures
${PYTHON_BIN} scripts/summarize_and_plot.py --data-root "${DATA_ROOT}" --work-dir "${WORK_DIR}"
echo "All 10 experiments and summary figures completed!"
