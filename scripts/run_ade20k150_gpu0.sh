#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python benchmark.py \
  --data_root data/ADEChallengeData2016 \
  --task ade20k150 \
  --out_root runs/ade20k150_standard_benchmark_gpu0 \
  --models deeplabv3_r50 deeplabv3plus_r50 segformer_b0 scenesegnet \
  --gpu 0 \
  --img_size 512 \
  --epochs 80 \
  --early_stop 15 \
  --workers 12 \
  --seed 2026
