from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    FCN_ResNet50_Weights,
    deeplabv3_resnet50,
    fcn_resnet50,
)

from .scenesegnet import SceneSegNet


@dataclass(frozen=True)
class ModelInfo:
    key: str
    display_name: str
    architecture_year: int
    architecture_source: str
    code_source: str
    recommended_batch_384: int
    recommended_batch_512: int


MODEL_INFO = {
    "fcn_r50": ModelInfo(
        "fcn_r50", "FCN-ResNet50", 2015, "Long et al., CVPR 2015",
        "torchvision.models.segmentation.fcn_resnet50", 16, 8,
    ),
    "deeplabv3_r50": ModelInfo(
        "deeplabv3_r50", "DeepLabV3-ResNet50", 2017, "Chen et al., arXiv 2017",
        "torchvision.models.segmentation.deeplabv3_resnet50", 12, 6,
    ),
    "deeplabv3plus_r50": ModelInfo(
        "deeplabv3plus_r50", "DeepLabV3+-ResNet50", 2018, "Chen et al., ECCV 2018",
        "segmentation_models_pytorch.DeepLabV3Plus", 16, 8,
    ),
    "pspnet_r50": ModelInfo(
        "pspnet_r50", "PSPNet-ResNet50", 2017, "Zhao et al., CVPR 2017",
        "segmentation_models_pytorch.PSPNet", 16, 8,
    ),
    "segformer_b0": ModelInfo(
        "segformer_b0", "SegFormer-B0", 2021, "Xie et al., NeurIPS 2021",
        "Hugging Face Transformers, NVIDIA nvidia/mit-b0 ImageNet encoder", 24, 12,
    ),
    "scenesegnet": ModelInfo(
        "scenesegnet", "SceneSeg-Net (Ours)", 2026, "Project model",
        "Local implementation: ASPP + decoder fusion + CBAM", 12, 6,
    ),
}


class TorchvisionSegWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["out"]


class HFSegFormerWrapper(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        try:
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        except ImportError as exc:
            raise ImportError("Install transformers to use segformer_b0") from exc

        if pretrained:
            source = os.environ.get("SEGFORMER_B0_PATH", "nvidia/mit-b0")
            is_local = Path(source).expanduser().exists()
            try:
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    source,
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                    local_files_only=is_local,
                )
            except OSError as exc:
                raise OSError(
                    "SegFormer-B0 pretrained weights could not be loaded. "
                    "Either connect to Hugging Face, or download nvidia/mit-b0 on another "
                    "machine, upload the folder to the server, and run with "
                    "SEGFORMER_B0_PATH=/absolute/path/to/mit-b0."
                ) from exc
        else:
            # Transformers' default SegformerConfig corresponds to the MiT-B0-sized setup.
            config = SegformerConfig(num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "fcn_r50":
        model = fcn_resnet50(
            weights=None,
            weights_backbone=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None,
            num_classes=num_classes,
            aux_loss=False,
        )
        return TorchvisionSegWrapper(model)
    if name == "deeplabv3_r50":
        model = deeplabv3_resnet50(
            weights=None,
            weights_backbone=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None,
            num_classes=num_classes,
            aux_loss=False,
        )
        return TorchvisionSegWrapper(model)
    if name in {"deeplabv3plus_r50", "pspnet_r50"}:
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise ImportError("Install segmentation-models-pytorch for DeepLabV3+/PSPNet") from exc
        cls = smp.DeepLabV3Plus if name == "deeplabv3plus_r50" else smp.PSPNet
        return cls(
            encoder_name="resnet50",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=num_classes,
        )
    if name == "segformer_b0":
        return HFSegFormerWrapper(num_classes, pretrained)
    if name == "scenesegnet":
        return SceneSegNet(num_classes, pretrained_backbone=pretrained)
    raise ValueError(f"Unknown model: {name}. Choices: {list(MODEL_INFO)}")
