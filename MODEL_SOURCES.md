# 公开模型来源与年份

| 代码键 | 模型 | 年份 / 论文来源 | 本工程实现来源 |
|---|---|---|---|
| `fcn_r50` | FCN-ResNet50 | 2015, Long et al., CVPR | PyTorch Torchvision `fcn_resnet50` |
| `deeplabv3_r50` | DeepLabV3-ResNet50 | 2017, Chen et al. | PyTorch Torchvision `deeplabv3_resnet50` |
| `deeplabv3plus_r50` | DeepLabV3+-ResNet50 | 2018, Chen et al., ECCV | `segmentation-models-pytorch` |
| `pspnet_r50` | PSPNet-ResNet50 | 2017, Zhao et al., CVPR | `segmentation-models-pytorch` |
| `segformer_b0` | SegFormer-B0 | 2021, Xie et al., NeurIPS | Hugging Face Transformers; NVIDIA `nvidia/mit-b0` ImageNet encoder |
| `scenesegnet` | SceneSeg-Net | 本项目 | DeepLabV3-style ASPP + Decoder Fusion + CBAM |

## 公平比较说明

- 全部模型都在同一个 ADE20K-6 或 ADE20K-150 任务上重新训练。
- 全部模型仅使用 ImageNet 预训练编码器，不直接加载 ADE20K 分割微调权重，避免数据泄漏和不公平初始化。
- 相同任务下统一图像尺寸、数据增强、评价代码、随机种子、优化器和最优模型选择标准。
- 不同模型使用适合 RTX 4090 24GB 的 micro-batch，并通过梯度累积将有效 batch size 控制在约 48。
