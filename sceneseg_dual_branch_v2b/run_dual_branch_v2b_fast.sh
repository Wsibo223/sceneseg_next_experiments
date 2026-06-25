#!/usr/bin/env bash
set -euo pipefail

# Uses only one physical GPU. Inside Python it is remapped to logical cuda:0.
GPU="${GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM_STEPS="${ACCUM_STEPS:-6}"
WORKERS="${WORKERS:-8}"

LAMBDA_INTERIOR_RESIDUAL="${LAMBDA_INTERIOR_RESIDUAL:-0.05}"
INTERIOR_PROTECT_WIDTH="${INTERIOR_PROTECT_WIDTH:-8}"

BASELINE_CKPT="${BASELINE_CKPT:-runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt}"
OUT_DIR="${OUT_DIR:-runs/ade20k6_dual_branch_v2b/interior_res_lambda0.05_seed2026}"

mkdir -p "${OUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_dual_branch_v2b.py \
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
  --interior_protect_width "${INTERIOR_PROTECT_WIDTH}" \
  --lambda_boundary 0.30 \
  --lambda_leak 0.05 \
  --lambda_interior_residual "${LAMBDA_INTERIOR_RESIDUAL}" \
  --initial_residual_scale 0.10 \
  2>&1 | tee "${OUT_DIR}/train_console.log"
