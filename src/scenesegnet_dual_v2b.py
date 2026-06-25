from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            ConvBNReLU(
                in_channels,
                in_channels,
                kernel_size=3,
                groups=in_channels,
            ),
            ConvBNReLU(in_channels, out_channels, kernel_size=1),
        )


class DualBranchSceneSegNetV2B(nn.Module):
    """V1 linear boundary gate + interior residual suppression during training.

    Semantic branch:
        Frozen trained DeepLabV3-ResNet50 baseline.

    Detail branch:
        Uses layer1 high-resolution features and ASPP semantic features to
        predict boundary probability and class-logit residuals.

    Fusion:
        final = coarse + scale * sigmoid(boundary) * residual

    V2-B keeps the V1 forward structure unchanged. The only experimental
    difference is an additional training loss that suppresses class-changing
    residuals far from ground-truth boundaries.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        detail_channels: int = 128,
        initial_residual_scale: float = 0.10,
    ) -> None:
        super().__init__()
        weights_backbone = (
            ResNet50_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        )
        baseline = deeplabv3_resnet50(
            weights=None,
            weights_backbone=weights_backbone,
            num_classes=num_classes,
            aux_loss=False,
        )

        self.backbone = baseline.backbone
        self.semantic_head = baseline.classifier

        self.low_project = ConvBNReLU(256, 48, kernel_size=1)
        self.semantic_project = ConvBNReLU(256, 80, kernel_size=1)

        fused_channels = 48 + 80
        self.detail_decoder = nn.Sequential(
            ConvBNReLU(fused_channels, detail_channels, kernel_size=3),
            DepthwiseSeparableConv(detail_channels, detail_channels),
        )
        self.boundary_head = nn.Conv2d(detail_channels, 1, kernel_size=1)
        self.residual_head = nn.Conv2d(
            detail_channels, num_classes, kernel_size=1
        )

        # Epoch 0 exactly reproduces the baseline.
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.boundary_head.weight)
        nn.init.constant_(self.boundary_head.bias, -2.0)

        initial_residual_scale = float(
            min(max(initial_residual_scale, 1e-4), 1.0 - 1e-4)
        )
        initial_logit = torch.log(
            torch.tensor(
                initial_residual_scale / (1.0 - initial_residual_scale)
            )
        )
        self.residual_scale_logit = nn.Parameter(initial_logit.clone())
        self.semantic_frozen = False

    @property
    def residual_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.residual_scale_logit)

    def set_semantic_frozen(self, frozen: bool = True) -> None:
        self.semantic_frozen = bool(frozen)
        for module in (self.backbone, self.semantic_head):
            for parameter in module.parameters():
                parameter.requires_grad = not frozen
            if frozen:
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.semantic_frozen:
            self.backbone.eval()
            self.semantic_head.eval()
        return self

    @staticmethod
    def _extract_baseline_state(
        checkpoint: Any,
    ) -> dict[str, torch.Tensor]:
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            state = checkpoint
        else:
            raise TypeError("Unsupported checkpoint object.")

        mapped: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("model.backbone."):
                mapped[
                    "backbone." + key[len("model.backbone."):]
                ] = value
            elif key.startswith("model.classifier."):
                mapped[
                    "semantic_head." + key[len("model.classifier."):]
                ] = value
            elif key.startswith("backbone."):
                mapped[key] = value
            elif key.startswith("classifier."):
                mapped[
                    "semantic_head." + key[len("classifier."):]
                ] = value
            elif key.startswith("semantic_head."):
                mapped[key] = value
        return mapped

    def load_semantic_checkpoint(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        path = Path(checkpoint_path)
        try:
            checkpoint = torch.load(
                path,
                map_location=map_location,
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(path, map_location=map_location)

        mapped = self._extract_baseline_state(checkpoint)
        if not mapped:
            raise ValueError(
                f"No DeepLabV3 backbone/classifier weights found in {path}."
            )

        incompatible = self.load_state_dict(mapped, strict=False)
        semantic_missing = [
            key
            for key in incompatible.missing_keys
            if key.startswith("backbone.")
            or key.startswith("semantic_head.")
        ]
        semantic_unexpected = [
            key
            for key in incompatible.unexpected_keys
            if key.startswith("backbone.")
            or key.startswith("semantic_head.")
        ]
        if semantic_missing or semantic_unexpected:
            raise RuntimeError(
                "Baseline checkpoint did not match the semantic branch. "
                f"missing={semantic_missing[:8]}, "
                f"unexpected={semantic_unexpected[:8]}"
            )

        return {
            "path": str(path),
            "epoch": (
                checkpoint.get("epoch")
                if isinstance(checkpoint, dict)
                else None
            ),
            "best_metric": (
                checkpoint.get("best_metric")
                if isinstance(checkpoint, dict)
                else None
            ),
            "loaded_tensors": len(mapped),
        }

    def _semantic_forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        low = self.backbone.layer1(x)
        x = self.backbone.layer2(low)
        x = self.backbone.layer3(x)
        high = self.backbone.layer4(x)

        semantic_feature = self.semantic_head[0](high)
        coarse_logits = semantic_feature
        for index in range(1, len(self.semantic_head)):
            coarse_logits = self.semantic_head[index](coarse_logits)

        return low, semantic_feature, coarse_logits

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        input_size = x.shape[-2:]

        if self.semantic_frozen:
            with torch.no_grad():
                low, semantic_feature, coarse_logits = (
                    self._semantic_forward(x)
                )
            low = low.detach()
            semantic_feature = semantic_feature.detach()
            coarse_logits = coarse_logits.detach()
        else:
            low, semantic_feature, coarse_logits = self._semantic_forward(x)

        semantic_up = F.interpolate(
            self.semantic_project(semantic_feature),
            size=low.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        detail_feature = self.detail_decoder(
            torch.cat([self.low_project(low), semantic_up], dim=1)
        )

        boundary_logits = self.boundary_head(detail_feature)
        boundary_probability = torch.sigmoid(boundary_logits)
        residual_logits = self.residual_head(detail_feature)

        # Same linear gate as V1.
        gated_residual = (
            self.residual_scale
            * boundary_probability
            * residual_logits
        )

        coarse_full = F.interpolate(
            coarse_logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        residual_full = F.interpolate(
            gated_residual,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        final_logits = coarse_full + residual_full

        if not return_aux:
            return final_logits

        return {
            "logits": final_logits,
            "coarse_logits": coarse_full,
            "boundary_logits": boundary_logits,
            "boundary_probability": boundary_probability,
            "residual_logits": residual_logits,
            "gated_residual": gated_residual,
            "residual_full": residual_full,
            "residual_scale": self.residual_scale,
        }
