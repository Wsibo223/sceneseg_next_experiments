#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM_STEPS="${ACCUM_STEPS:-6}"
EPOCHS="${EPOCHS:-120}"
EARLY_STOP="${EARLY_STOP:-18}"
WORKERS="${WORKERS:-8}"
RABNET_CKPT="${RABNET_CKPT:-runs/ade20k6_rabnet/final_seed2026/best.pt}"
OUT_DIR="${OUT_DIR:-runs/ade20k6_requested_ablation/rabnet_plus_arc_seed2026}"
if [[ ! -f "${RABNET_CKPT}" ]]; then
  echo "RABNet checkpoint not found: ${RABNET_CKPT}" >&2
  exit 2
fi
mkdir -p "${OUT_DIR}"
CUDA_VISIBLE_DEVICES="${GPU}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_rabnet_arc.py \
  --data_root data/ADEChallengeData2016 \
  --rabnet_checkpoint "${RABNET_CKPT}" \
  --out_dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --early_stop "${EARLY_STOP}" \
  --batch_size "${BATCH_SIZE}" --accum_steps "${ACCUM_STEPS}" \
  --workers "${WORKERS}" --precision fp16 \
  --arc_steps 6 --max_arc_scale 0.35 --initial_arc_scale 0.0 \
  2>&1 | tee "${OUT_DIR}/train_console.log"
