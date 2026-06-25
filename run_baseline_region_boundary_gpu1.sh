#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM_STEPS="${ACCUM_STEPS:-6}"
EPOCHS="${EPOCHS:-120}"
EARLY_STOP="${EARLY_STOP:-18}"
WORKERS="${WORKERS:-8}"
BASELINE_CKPT="${BASELINE_CKPT:-runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt}"
OUT_DIR="${OUT_DIR:-runs/ade20k6_requested_ablation/baseline_region_boundary_seed2026}"
mkdir -p "${OUT_DIR}"
CUDA_VISIBLE_DEVICES="${GPU}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_boundary_only.py \
  --variant boundary_only \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint "${BASELINE_CKPT}" \
  --out_dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --early_stop "${EARLY_STOP}" \
  --batch_size "${BATCH_SIZE}" --accum_steps "${ACCUM_STEPS}" \
  --workers "${WORKERS}" --precision fp16 \
  2>&1 | tee "${OUT_DIR}/train_console.log"
