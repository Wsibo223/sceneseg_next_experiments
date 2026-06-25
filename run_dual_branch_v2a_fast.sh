#!/usr/bin/env bash
set -euo pipefail

# V2-A differs from V1 only by using a squared boundary gate:
#   final = coarse + scale * boundary_probability^2 * residual
# This isolates whether stricter gating reduces interior leakage.

GPU="${GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM_STEPS="${ACCUM_STEPS:-6}"
WORKERS="${WORKERS:-8}"
GATE_POWER="${GATE_POWER:-2.0}"

BASELINE_CKPT="${BASELINE_CKPT:-runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt}"
OUT_DIR="${OUT_DIR:-runs/ade20k6_dual_branch_v2a/square_gate_seed2026}"

mkdir -p "${OUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_dual_branch_v2a.py \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint "${BASELINE_CKPT}" \
  --out_dir "${OUT_DIR}" \
  --img_size 384 \
  --epochs 40 \
  --batch_size "${BATCH_SIZE}" \
  --accum_steps "${ACCUM_STEPS}" \
  --workers "${WORKERS}" \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --early_stop 8 \
  --seed 2026 \
  --precision fp16 \
  --train_boundary_width 4 \
  --eval_boundary_width 5 \
  --lambda_boundary 0.30 \
  --lambda_leak 0.05 \
  --initial_residual_scale 0.10 \
  --gate_power "${GATE_POWER}" \
  2>&1 | tee "${OUT_DIR}/train_console.log"
