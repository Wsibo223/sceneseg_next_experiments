#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-1}"
EPOCHS="${EPOCHS:-120}"
EARLY_STOP="${EARLY_STOP:-18}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM_STEPS="${ACCUM_STEPS:-6}"
WAIT_FOR_RABNET="${WAIT_FOR_RABNET:-1}"

mkdir -p runs/ade20k6_requested_ablation

if [[ "${WAIT_FOR_RABNET}" == "1" ]]; then
  while pgrep -f '[t]rain_rabnet.py' >/dev/null; do
    echo "[$(date '+%F %T')] Existing SceneSeg-RABNet is still running; waiting..."
    sleep 120
  done
fi

echo "[$(date '+%F %T')] Experiment 1/2: baseline region + boundary branch"
GPU="${GPU}" EPOCHS="${EPOCHS}" EARLY_STOP="${EARLY_STOP}" \
BATCH_SIZE="${BATCH_SIZE}" ACCUM_STEPS="${ACCUM_STEPS}" \
bash run_baseline_region_boundary_gpu1.sh

echo "[$(date '+%F %T')] Experiment 2/2: frozen full RABNet + boundary-arc refinement"
GPU="${GPU}" EPOCHS="${EPOCHS}" EARLY_STOP="${EARLY_STOP}" \
BATCH_SIZE="${BATCH_SIZE}" ACCUM_STEPS="${ACCUM_STEPS}" \
bash run_rabnet_arc_gpu1.sh

echo "[$(date '+%F %T')] Both requested experiments finished."
