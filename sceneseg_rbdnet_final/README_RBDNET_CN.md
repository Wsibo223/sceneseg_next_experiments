# SceneSeg-RBDNet 最终双分支实验

## 模型定位

这是一个**非对称双分支模型**：

- **区域/像素分支**负责降低内部错误率；
- **边界分支**负责降低边界错误率；
- 边界分支只能通过边界门控残差修正区域分支，不能无约束地重写内部。

设计参考了：

- DeepLabV3 的 ASPP 多尺度上下文；
- BiSeNet 的空间信息与上下文信息分工；
- Gated-SCNN 的独立形状/边界流和语义门控；
- PIDNet 对直接融合细节与上下文可能产生过冲问题的分析。

## 与此前 V1/V2 的关键区别

此前模型主要是在 DeepLabV3 后增加一个受门控的边界残差分支，内部区域仍主要依赖原 baseline。

RBDNet 新增了真正独立的**区域上下文适配器**：

- 多膨胀率深度可分离卷积；
- 全局上下文；
- 通道门控；
- 内部困难像素挖掘；
- 同类内部一致性约束。

边界分支则只使用浅层/中层空间特征，并接受高层语义门控，因此两个分支并不对称。

## 安装

```bash
cd ~/cv_project/sceneseg_next_experiments
unzip -o sceneseg_rbdnet_final.zip

cp sceneseg_rbdnet_final/src/sceneseg_rbdnet.py src/
cp sceneseg_rbdnet_final/train_rbdnet.py .
cp sceneseg_rbdnet_final/run_rbdnet_gpu1.sh .
cp sceneseg_rbdnet_final/queue_after_v2b_gpu1.sh .
cp sceneseg_rbdnet_final/compare_rbdnet_results.py .

chmod +x run_rbdnet_gpu1.sh queue_after_v2b_gpu1.sh
python -m py_compile src/sceneseg_rbdnet.py train_rbdnet.py
```

## 烟雾测试

```bash
CUDA_VISIBLE_DEVICES=1 python train_rbdnet.py \
  --data_root data/ADEChallengeData3016 \
  --baseline_checkpoint runs/ade30k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
  --out_dir runs/smoke_rbdnet \
  --img_size 384 \
  --epochs 1 \
  --batch_size 2 \
  --accum_steps 1 \
  --workers 4 \
  --max_train 64 \
  --max_val 32 \
  --precision fp16
```

烟雾测试的 32 张验证图只用于检查代码。

## 当前 V2-B 仍在 GPU 1 运行时：排队启动

不要让两个训练进程同时占用 GPU 1。使用排队脚本：

```bash
nohup bash queue_after_v2b_gpu1.sh \
  > runs/ade30k6_rbdnet/queue_launcher.log 2>&1 &
```

查看排队状态：

```bash
tail -f runs/ade30k6_rbdnet/queue_launcher.log
```

脚本检测到当前 `train_dual_branch_v2b.py` 结束后，会自动在**物理 GPU 1（第二张 GPU）**启动 RBDNet。

## 直接启动

仅在确认 GPU 1 上的 V2-B 已结束后运行：

```bash
GPU=1 BATCH_SIZE=4 ACCUM_STEPS=12 bash run_rbdnet_gpu1.sh
```

默认设置：

```text
130 epochs
early stop = 30
physical GPU = 1
logical device inside process = cuda:0
FP16
effective batch = 48
DeepLabV3 baseline frozen
region branch LR = 2e-4
boundary branch LR = 3e-4
```

默认输出：

```text
runs/ade30k6_rbdnet/final_seed3026/
```

## 查看结果

```bash
tail -f runs/ade30k6_rbdnet/final_seed3026/train_console.log
```

```bash
cat runs/ade30k6_rbdnet/final_seed3026/best_metrics.json
```

训练结束后比较：

```bash
python compare_rbdnet_results.py
```

## 输出文件

- `best.pt`：mIoU-fg 最优模型；
- `best_interior.pt`：内部错误率最低模型；
- `best_boundary.pt`：边界错误率最低模型；
- `best_metrics.json`：最终主模型指标；
- `log.csv`：每轮完整指标；
- `initial_baseline_check.json`：同一验证协议下的 baseline；
- `train_console.log`：训练日志。

## 日志中最重要的额外指标

- `region_miou_fg`：只看区域分支的 mIoU-fg；
- `region_interior_error`：区域分支本身的内部错误率；
- `boundary_gain_vs_region`：边界分支相对区域分支降低的边界错误率；
- `interior_change_vs_region`：加入边界分支后内部错误的变化；
- `interior_boundary_residual_l1`：边界分支向内部泄漏的残差强度。

理想结果：

```text
region_interior_error < baseline interior error
boundary_gain_vs_region > 0
interior_change_vs_region 接近 0
final mIoU-fg > 76.9254%
```

## 直接后台启动（V2-B 已结束）

先创建日志目录，再启动。外层 shell 重定向会在脚本运行前发生，因此目录必须提前存在：

```bash
mkdir -p runs/ade20k6_rbdnet
nohup env GPU=1 EPOCHS=120 EARLY_STOP=30 BATCH_SIZE=4 ACCUM_STEPS=12 \
  bash run_rbdnet_gpu1.sh \
  > runs/ade20k6_rbdnet/launcher.log 2>&1 &
```

查看：

```bash
tail -f runs/ade20k6_rbdnet/final_seed2026/train_console.log
```
