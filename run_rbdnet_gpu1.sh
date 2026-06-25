#!/usr/bin/env bash
set -euo pipefail

# Physical GPU 1 (the second GPU) is remapped to logical cuda:0.
GPU="${GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ACCUM_STEPS="${ACCUM_STEPS:-12}"
WORKERS="${WORKERS:-8}"
EPOCHS="${EPOCHS:-120}"
EARLY_STOP="${EARLY_STOP:-30}"

BASELINE_CKPT="${BASELINE_CKPT:-runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt}"
OUT_DIR="${OUT_DIR:-runs/ade20k6_rbdnet/final_seed2026}"

mkdir -p "${OUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_rbdnet.py \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint "${BASELINE_CKPT}" \
  --out_dir "${OUT_DIR}" \
  --img_size 384 \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --accum_steps "${ACCUM_STEPS}" \
  --workers "${WORKERS}" \
  --region_lr 2e-4 \
  --boundary_lr 3e-4 \
  --weight_decay 1e-4 \
  --early_stop "${EARLY_STOP}" \
  --seed 2026 \
  --precision fp16 \
  --train_boundary_width 4 \
  --eval_boundary_width 5 \
  --interior_protect_width 8 \
  --hard_interior_ratio 0.30 \
  --lambda_region_interior 0.35 \
  --lambda_region_consistency 0.05 \
  --lambda_boundary 0.30 \
  --lambda_boundary_ce 0.40 \
  --lambda_boundary_leak 0.05 \
  --lambda_interior_residual 0.05 \
  --initial_region_scale 0.05 \
  --initial_boundary_scale 0.10 \
  2>&1 | tee "${OUT_DIR}/train_console.log"
