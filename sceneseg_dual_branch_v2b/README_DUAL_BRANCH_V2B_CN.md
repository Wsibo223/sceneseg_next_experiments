# SceneSeg-Net 双分支 V2-B

## 目的

V2-A 的平方门控略微降低了内部错误，但也削弱了边界修正。

V2-B 恢复 V1 的线性门控：

```text
final = coarse + scale × boundary_probability × residual
```

只增加一个“远离边界的内部残差抑制损失”：

```text
L_total =
    L_seg
  + lambda_boundary × L_boundary
  + lambda_leak × L_gate_leak
  + lambda_interior_residual × L_interior_residual
```

其中，`L_interior_residual` 只在距离真实边界较远的内部区域计算，
约束真正能改变类别分布的有效残差接近零。

本版本保持：

- DeepLabV3 语义主分支冻结；
- 模型结构和 V1 相同；
- 线性边界门控；
- 训练设置与 V1 相同；
- 仅新增内部残差损失，构成干净消融。

## 安装

```bash
cd ~/cv_project/sceneseg_next_experiments
unzip -o sceneseg_dual_branch_v2b.zip

cp sceneseg_dual_branch_v2b/src/scenesegnet_dual_v2b.py src/
cp sceneseg_dual_branch_v2b/train_dual_branch_v2b.py .
cp sceneseg_dual_branch_v2b/run_dual_branch_v2b_fast.sh .
cp sceneseg_dual_branch_v2b/compare_dual_branch_results.py .

chmod +x run_dual_branch_v2b_fast.sh
python -m py_compile src/scenesegnet_dual_v2b.py train_dual_branch_v2b.py
```

## 烟雾测试

```bash
CUDA_VISIBLE_DEVICES=1 python train_dual_branch_v2b.py \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
  --out_dir runs/smoke_dual_branch_v2b \
  --img_size 384 \
  --epochs 1 \
  --batch_size 2 \
  --accum_steps 1 \
  --workers 4 \
  --max_train 64 \
  --max_val 32 \
  --precision fp16 \
  --interior_protect_width 8 \
  --lambda_interior_residual 0.05
```

烟雾测试的 32 张验证图只用于检查代码，不能当正式成绩。

## 单 GPU 正式运行

```bash
GPU=1 BATCH_SIZE=8 ACCUM_STEPS=6 bash run_dual_branch_v2b_fast.sh
```

显存不足时：

```bash
GPU=1 BATCH_SIZE=4 ACCUM_STEPS=12 bash run_dual_branch_v2b_fast.sh
```

只会使用一张物理 GPU。

默认输出：

```text
runs/ade20k6_dual_branch_v2b/interior_res_lambda0.05_seed2026/
```

## 结果比较

```bash
python compare_dual_branch_results.py
```

重点目标：

- V1：mIoU-fg 76.9254%，内部错误 8.3083%，边界错误 26.1300%。
- V2-B 希望内部错误下降；
- 边界错误尽量维持在约 26.13%；
- mIoU-fg 超过 76.9254%。

## 新增日志

`log.csv` 新增：

- `train_interior_residual_loss`
- `interior_residual_l1`
- `boundary_residual_l1`

理想现象是：

- `interior_residual_l1` 低于 V1；
- `boundary_residual_l1` 仍明显高于内部；
- 边界修正能力没有被整体压制。

## 参数说明

默认：

```text
lambda_interior_residual = 0.05
interior_protect_width = 8
```

这是单 GPU 的首个平衡设置。不要从 V1 或 V2-A 的 checkpoint 续训，
应从同一个 DeepLabV3 baseline 重新开始，保证比较公平。
