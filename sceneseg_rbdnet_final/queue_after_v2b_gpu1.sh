#!/usr/bin/env bash
set -euo pipefail

QUEUE_LOG="${QUEUE_LOG:-runs/ade20k6_rbdnet/queue_gpu1.log}"
mkdir -p "$(dirname "${QUEUE_LOG}")"

echo "[$(date '+%F %T')] Waiting for the current V2-B process to finish..." | tee -a "${QUEUE_LOG}"
while pgrep -u "$(id -u)" -f '[p]ython .*train_dual_branch_v2b.py' >/dev/null; do
  echo "[$(date '+%F %T')] V2-B is still running; checking again in 60 s." | tee -a "${QUEUE_LOG}"
  sleep 60
done

echo "[$(date '+%F %T')] V2-B finished. Starting SceneSeg-RBDNet on physical GPU 1." | tee -a "${QUEUE_LOG}"
GPU=1 BATCH_SIZE="${BATCH_SIZE:-4}" ACCUM_STEPS="${ACCUM_STEPS:-12}" EPOCHS="${EPOCHS:-120}" EARLY_STOP="${EARLY_STOP:-30}" \
  bash run_rbdnet_gpu1.sh 2>&1 | tee -a "${QUEUE_LOG}"
