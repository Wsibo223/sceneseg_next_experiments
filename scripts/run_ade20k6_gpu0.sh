#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python benchmark.py \
  --data_root data/ADEChallengeData2016 \
  --task ade20k6 \
  --out_root runs/ade20k6_public_benchmark_gpu0 \
  --models deeplabv3_r50 deeplabv3plus_r50 pspnet_r50 segformer_b0 scenesegnet \
  --gpu 0 \
  --img_size 384 \
  --epochs 90 \
  --early_stop 18 \
  --workers 12 \
  --seed 2026
