# SceneSeg 后续实验：公开模型公平对比 + ADE20K 标准 150 类验证

这套代码用于完成两条实验线：

1. **ADE20K-6 主实验**：在项目重构后的 6 类任务上，统一训练公开模型与 SceneSeg-Net。
2. **ADE20K-150 标准实验**：取消标签重映射，恢复官方 150 类协议，验证改进是否具有通用性。

## 1. 包含的公开模型

- DeepLabV3-ResNet50（2017，Torchvision）
- DeepLabV3+-ResNet50（2018 ECCV，segmentation-models-pytorch）
- PSPNet-ResNet50（2017 CVPR，segmentation-models-pytorch）
- SegFormer-B0（2021 NeurIPS，NVIDIA/Hugging Face）
- 可选 FCN-ResNet50（2015 CVPR，Torchvision）
- SceneSeg-Net（本项目：ASPP + Decoder Fusion + CBAM）

详细来源见 `MODEL_SOURCES.md`。

## 2. 环境安装

建议在已有 PyTorch CUDA 环境中执行：

```bash
cd sceneseg_next_experiments
pip install -r requirements.txt
```

项目默认数据目录：

```text
data/ADEChallengeData2016/
├── images/
│   ├── training/
│   └── validation/
└── annotations/
    ├── training/
    └── validation/
```

若你的数据在其他位置，修改脚本中的 `--data_root`。

## 3. 先做冒烟测试

正式训练前必须先运行：

```bash
bash scripts/run_smoke_test_gpu0.sh
```

它只读取 64 张训练图和 32 张验证图，每个模型训练 1 轮，用于检查依赖、模型下载和显存。

## 4. 在重构后的 ADE20K-6 上跑公开模型

```bash
nohup bash scripts/run_ade20k6_gpu0.sh > ade20k6_public_benchmark.log 2>&1 &
tail -f ade20k6_public_benchmark.log
```

默认依次训练：

```text
DeepLabV3-R50
DeepLabV3+-R50
PSPNet-R50
SegFormer-B0
SceneSeg-Net
```

RTX 4090 配置：384×384、AMP、TF32、12 workers、模型专属 micro-batch、有效 batch 约 48。

结果目录：

```text
runs/ade20k6_public_benchmark_gpu0/
├── deeplabv3_r50/
├── deeplabv3plus_r50/
├── pspnet_r50/
├── segformer_b0/
├── scenesegnet/
├── benchmark_results.csv
└── benchmark_results.md
```

查看汇总：

```bash
cat runs/ade20k6_public_benchmark_gpu0/benchmark_results.md
```

## 5. 恢复 ADE20K 官方 150 类协议

不需要重新下载数据，代码会自动：

- 取消 150→6 标签重映射；
- 将 raw label 0 设为 ignore=255；
- 将 raw labels 1..150 转为 train ids 0..149；
- 将模型输出头改成 150 类；
- 报告标准 mIoU、mAcc、Pixel Accuracy。

运行：

```bash
nohup bash scripts/run_ade20k150_gpu0.sh > ade20k150_standard.log 2>&1 &
tail -f ade20k150_standard.log
```

结果目录：

```text
runs/ade20k150_standard_benchmark_gpu0/
```

## 6. 用真实图片统一推理比较

示例（按实际 checkpoint 调整）：

```bash
CUDA_VISIBLE_DEVICES=0 python infer_compare.py \
  --task ade20k6 \
  --img_size 384 \
  --input_dir campus_photos \
  --out_dir outputs/public_model_comparison \
  --checkpoints \
    deeplabv3_r50=runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
    deeplabv3plus_r50=runs/ade20k6_public_benchmark_gpu0/deeplabv3plus_r50/best.pt \
    pspnet_r50=runs/ade20k6_public_benchmark_gpu0/pspnet_r50/best.pt \
    segformer_b0=runs/ade20k6_public_benchmark_gpu0/segformer_b0/best.pt \
    scenesegnet=runs/ade20k6_public_benchmark_gpu0/scenesegnet/best.pt
```

每张照片会单独生成文件夹，包含原图、每个模型的 mask、overlay 和总对比图。

## 7. 4090 显存说明

默认 micro-batch 是保守估计，并未在你的具体服务器环境中实测。若出现 OOM：

1. 只把发生 OOM 的模型 batch size 减半；
2. 将 `accum_steps` 加倍，保持有效 batch 近似不变；
3. 不要修改其他模型结果或训练协议。

例如 DeepLabV3 384 输入默认 `batch=12, accum=4`。若 OOM，可改为 `batch=6, accum=8`。

## 8. 最终报告建议

主表一：ADE20K-6 统一协议公开模型对比。  
主表二：ADE20K-150 标准协议 DeepLabV3 / DeepLabV3+ / SegFormer / SceneSeg-Net。  
消融表：DeepLabV3 → +Decoder → +Decoder+CBAM。

所有最终数值必须从 `best_metrics.json` 和 `benchmark_results.csv` 中读取，不要使用期中 PPT 的示意数字。
