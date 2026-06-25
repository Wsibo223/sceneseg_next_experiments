# SceneSeg-RABNet（区域亲和传播 + 双侧对比边界）

## 设计目标

本模型针对已经验证的两类错误分别设计非对称分支：

- **区域分支**：降低内部错误率；
- **边界分支**：降低边界错误率；
- 冻结的 DeepLabV3 作为语义锚点，避免新分支整体重写已有正确预测。

## 区域分支

```text
DeepLabV3 高层语义与粗概率
        ↓
Semantic Seed Head
寻找“高置信、局部一致、远离边界”的可靠类别种子
        ↓
Region Affinity Head
预测每个像素与八邻域属于同一区域的概率
        ↓
Boundary-Stopped Propagation
类别概率沿高亲和路径传播，遇到边界分支的方向屏障停止
        ↓
Conservative Region Residual
只对原始 DeepLabV3 结果做小幅内部纠错
```

传播不是简单按欧氏距离扩散。传播强度由整条局部路径上的亲和度和边界屏障决定，因此距离越远、路径越不可靠，影响自然衰减。

## 边界分支

```text
Layer1 外观细节 + Layer2 结构 + DeepLabV3 语义概率
        ↓
Bilateral Contrast
在 8 个方向、2 个半径比较候选位置两侧差异
        ↓
Directional Barrier Head
判断相邻像素之间是否应阻断区域传播
        ↓
Scalar Boundary + Boundary Class Residual
输出精细语义边界，并只在边界附近修正类别
```

边界判断同时使用外观、结构和语义差异，因此不会把普通纹理变化直接当成语义边界。

## 工程适配

- DeepLabV3 主干默认冻结；
- 新分支使用 GroupNorm，适合 `batch_size=4`；
- 区域增益从 0 开始，边界类别残差零初始化；
- 初始输出等于原始 baseline；
- 单张物理 GPU 1；
- FP16、梯度累积，有效 batch=48；
- 120 epochs，早停 30；
- 分别保存整体最佳、内部最佳、边界最佳模型。

## 安装

```bash
cd ~/cv_project/sceneseg_next_experiments
unzip -o sceneseg_rabnet_final.zip
cp sceneseg_rabnet_final/src/sceneseg_rabnet.py src/
cp sceneseg_rabnet_final/train_rabnet.py .
cp sceneseg_rabnet_final/run_rabnet_gpu1.sh .
cp sceneseg_rabnet_final/compare_rabnet_results.py .
chmod +x run_rabnet_gpu1.sh
python -m py_compile src/sceneseg_rabnet.py train_rabnet.py
```

## 烟雾测试

```bash
CUDA_VISIBLE_DEVICES=1 python train_rabnet.py \
  --data_root data/ADEChallengeData2016 \
  --baseline_checkpoint runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
  --out_dir runs/smoke_rabnet \
  --img_size 384 --epochs 1 --early_stop 0 \
  --batch_size 2 --accum_steps 1 --workers 4 \
  --max_train 64 --max_val 32 --precision fp16
```

烟雾测试的子集指标只用于检查代码。

## 正式后台运行（物理 GPU 1）

```bash
mkdir -p runs/ade20k6_rabnet/final_seed2026
nohup env GPU=1 EPOCHS=120 EARLY_STOP=30 BATCH_SIZE=4 ACCUM_STEPS=12 \
  bash run_rabnet_gpu1.sh \
  > runs/ade20k6_rabnet/launcher.log 2>&1 &
```

查看：

```bash
pgrep -af train_rabnet.py
tail -f runs/ade20k6_rabnet/final_seed2026/train_console.log
```

## 结果文件

```text
runs/ade20k6_rabnet/final_seed2026/
├── best.pt
├── best_metrics.json
├── best_interior.pt
├── best_interior_metrics.json
├── best_boundary.pt
├── best_boundary_metrics.json
├── last.pt
├── log.csv
└── train_console.log
```

训练结束后：

```bash
python compare_rabnet_results.py
```

最关键的诊断字段：

- `region_interior_gain_vs_baseline > 0`：区域传播真正降低内部错误；
- `boundary_gain_vs_region > 0`：边界分支真正降低边界错误；
- `interior_change_vs_region` 越接近 0 越好：边界分支没有污染内部。
