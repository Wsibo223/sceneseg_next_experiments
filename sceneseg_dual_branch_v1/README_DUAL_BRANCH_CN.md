# SceneSeg-Net 双分支受控边界修正版本

## 设计目标

- 保留已经训练好的 DeepLabV3 语义主分支；
- 高分辨率分支只预测边界与局部类别残差；
- 最终融合为：`final = coarse + scale * boundary_prob * residual`；
- 第一个实验冻结语义分支，只训练新增分支，速度快且能隔离新增模块的作用。

## 文件放置

将以下文件放到项目根目录：

- `train_dual_branch.py`
- `run_dual_branch_fast.sh`
- `README_DUAL_BRANCH_CN.md`

将 `scenesegnet_dual.py` 放到：

- `src/scenesegnet_dual.py`

现有 `src/scenesegnet.py`、`src/models.py` 和已有训练结果均不覆盖。

## 先做烟雾测试

```bash
CUDA_VISIBLE_DEVICES=1 python train_dual_branch.py \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
  --out_dir runs/smoke_dual_branch \
  --img_size 384 \
  --epochs 1 \
  --batch_size 2 \
  --accum_steps 1 \
  --workers 4 \
  --max_train 64 \
  --max_val 32 \
  --precision fp16
```

程序首先打印 `[INITIAL BASELINE CHECK]`。由于残差头为零初始化，这个结果应与同一批数据上的 DeepLabV3 基本一致。

## 快速完整实验

```bash
GPU=1 BATCH_SIZE=8 ACCUM_STEPS=6 bash run_dual_branch_fast.sh
```

GPU空闲显存较多时可使用：

```bash
GPU=1 BATCH_SIZE=16 ACCUM_STEPS=3 bash run_dual_branch_fast.sh
```

## 结果位置

默认输出：

```text
runs/ade20k6_dual_branch/frozen_semantic_seed2026/
```

重点查看：

- `best_metrics.json`
- `log.csv`
- `train_console.log`
- `initial_baseline_check.json`

`log.csv` 每轮同时记录：

- `miou_fg`
- `interior_error`
- `boundary_error`
- `residual_scale`

理想结果是：内部错误不高于 baseline，边界错误下降，并且 mIoU-fg 超过 76.80%。
