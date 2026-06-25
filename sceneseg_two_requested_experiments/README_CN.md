# 仅运行两个指定实验

本包只包含：

1. **Baseline 区域预测 + 当前双侧对比边界分支**
2. **已有完整 RABNet + 边界弧修正头**

不会重新训练现有 RABNet。第二个实验读取：

```text
runs/ade20k6_rabnet/final_seed2026/best.pt
```

并冻结完整 RABNet，只训练后融合的边界弧修正头，属于干净的增量消融。

默认配置：

```text
GPU：物理 GPU 1（第二张卡）
epochs：120
early stop：18
micro batch：8
accumulation：6
effective batch：48
precision：FP16
```

## 安装

```bash
cd ~/cv_project/sceneseg_next_experiments
unzip -o sceneseg_two_requested_experiments.zip
cp sceneseg_two_requested_experiments/src/*.py src/
cp sceneseg_two_requested_experiments/train_boundary_only.py .
cp sceneseg_two_requested_experiments/train_rabnet_arc.py .
cp sceneseg_two_requested_experiments/run_baseline_region_boundary_gpu1.sh .
cp sceneseg_two_requested_experiments/run_rabnet_arc_gpu1.sh .
cp sceneseg_two_requested_experiments/run_two_requested_gpu1.sh .
cp sceneseg_two_requested_experiments/compare_requested_results.py .
chmod +x run_*gpu1.sh
python -m py_compile \
  src/sceneseg_boundary_arc.py \
  src/sceneseg_rabnet_arc.py \
  train_boundary_only.py \
  train_rabnet_arc.py
```

## 当前 RABNet 仍在运行时排队执行

```bash
mkdir -p runs/ade20k6_requested_ablation
nohup env GPU=1 EPOCHS=120 EARLY_STOP=18 \
  BATCH_SIZE=8 ACCUM_STEPS=6 WAIT_FOR_RABNET=1 \
  bash run_two_requested_gpu1.sh \
  > runs/ade20k6_requested_ablation/launcher.log 2>&1 &
```

查看：

```bash
tail -f runs/ade20k6_requested_ablation/launcher.log
```

## 显存不足时

将 micro-batch 改为 6，同时保持有效 batch 为 48：

```bash
BATCH_SIZE=6 ACCUM_STEPS=8
```

## 比较结果

```bash
python compare_requested_results.py
```
