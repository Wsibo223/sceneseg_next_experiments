# SceneSeg 双分支 V2-A：平方边界门控

本版本只改变一个变量，以便与 V1 公平比较。

V1：

```text
final = coarse + scale × p_boundary × residual
```

V2-A：

```text
final = coarse + scale × p_boundary² × residual
```

平方门控会显著压低低置信度区域，例如：

```text
0.8 → 0.64
0.5 → 0.25
0.2 → 0.04
```

目标是在保留边界修正收益的同时，减少细节残差向区域内部泄漏。

## 安装

在项目根目录执行：

```bash
unzip -o sceneseg_dual_branch_v2a.zip
cp sceneseg_dual_branch_v2a/src/scenesegnet_dual_v2a.py src/
cp sceneseg_dual_branch_v2a/train_dual_branch_v2a.py .
cp sceneseg_dual_branch_v2a/run_dual_branch_v2a_fast.sh .
chmod +x run_dual_branch_v2a_fast.sh
python -m py_compile src/scenesegnet_dual_v2a.py train_dual_branch_v2a.py
```

## 烟雾测试

```bash
CUDA_VISIBLE_DEVICES=1 python train_dual_branch_v2a.py --data_root data/ADEChallengeData2016 --baseline_checkpoint runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt --out_dir runs/smoke_dual_branch_v2a --img_size 384 --epochs 1 --batch_size 2 --accum_steps 1 --workers 4 --max_train 64 --max_val 32 --precision fp16 --gate_power 2.0
```

## 正式快速实验

```bash
GPU=1 BATCH_SIZE=8 ACCUM_STEPS=6 bash run_dual_branch_v2a_fast.sh
```

显存不足时：

```bash
GPU=1 BATCH_SIZE=4 ACCUM_STEPS=12 bash run_dual_branch_v2a_fast.sh
```

输出目录：

```text
runs/ade20k6_dual_branch_v2a/square_gate_seed2026/
```

重点比较：

```text
V1 best:
  mIoU-fg       0.769254
  interior err  0.083083
  boundary err  0.261300

V2-A目标：
  interior err 低于 0.083083，最好接近 baseline 0.082199
  boundary err 保持在约 0.2613
  mIoU-fg 高于 0.769254
```

注意：V2-A应从同一个 DeepLabV3 baseline 初始化重新训练，不要从 V1 best.pt 继续训练，否则不能形成公平消融。
