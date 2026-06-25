#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
python benchmark.py \
  --data_root data/ADEChallengeData2016 \
  --task ade20k6 \
  --out_root runs/smoke_test \
  --models deeplabv3_r50 deeplabv3plus_r50 pspnet_r50 segformer_b0 scenesegnet \
  --gpu 0 --img_size 256 --epochs 1 --early_stop 0 --workers 4 \
  --max_train 64 --max_val 32 --force
