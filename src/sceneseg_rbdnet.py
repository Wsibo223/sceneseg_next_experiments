from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        padding = dilation * (kernel_size // 2)
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            ConvBNAct(
                in_channels,
                in_channels,
                kernel_size=3,
                dilation=dilation,
                groups=in_channels,
            ),
            ConvBNAct(in_channels, out_channels, kernel_size=1),
        )


class ChannelGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        descriptor = F.adaptive_avg_pool2d(x, 1)
        return x * torch.sigmoid(self.mlp(descriptor))


class RegionContextAdapter(nn.Module):
    """High-level context adapter used only by the region/pixel branch.

    It deliberately differs from the boundary stream: multi-dilation context,
    global pooling, and channel reweighting are used to reduce within-class
    appearance variation and strengthen region-level semantics.
    """

    def __init__(self, channels: int = 256, branch_channels: int = 64) -> None:
        super().__init__()
        self.local = ConvBNAct(channels, branch_channels, kernel_size=1)
        self.context_3 = nn.Sequential(
            ConvBNAct(channels, branch_channels, kernel_size=1),
            DepthwiseSeparableConv(branch_channels, branch_channels, dilation=3),
        )
        self.context_6 = nn.Sequential(
            ConvBNAct(channels, branch_channels, kernel_size=1),
            DepthwiseSeparableConv(branch_channels, branch_channels, dilation=6),
        )
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNAct(channels, branch_channels, kernel_size=1),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(branch_channels * 4, channels, kernel_size=1),
            DepthwiseSeparableConv(channels, channels, dilation=1),
            ChannelGate(channels),
            nn.Dropout2d(0.10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        pooled = F.interpolate(
            self.global_context(x),
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        fused = torch.cat(
            [self.local(x), self.context_3(x), self.context_6(x), pooled],
            dim=1,
        )
        return self.fuse(fused)


class BoundaryDetailStream(nn.Module):
    """Shallow high-resolution branch dedicated to semantic boundaries.

    The branch uses low/mid-level spatial features plus a semantic gate from
    the region stream. It does not mirror the region branch and does not use a
    large context pyramid.
    """

    def __init__(
        self,
        low_channels: int = 256,
        mid_channels: int = 512,
        semantic_channels: int = 256,
        hidden_channels: int = 128,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.low_project = nn.Sequential(
            ConvBNAct(low_channels, 64, kernel_size=1),
            DepthwiseSeparableConv(64, 64),
        )
        self.mid_project = ConvBNAct(mid_channels, 48, kernel_size=1)
        self.semantic_gate = nn.Sequential(
            ConvBNAct(semantic_channels, 32, kernel_size=1),
            nn.Conv2d(32, 1, kernel_size=1, bias=True),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(64 + 48, hidden_channels, kernel_size=3),
            DepthwiseSeparableConv(hidden_channels, hidden_channels),
            DepthwiseSeparableConv(hidden_channels, hidden_channels),
        )
        self.boundary_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.class_residual_head = nn.Conv2d(
            hidden_channels,
            num_classes,
            kernel_size=1,
        )

        nn.init.zeros_(self.class_residual_head.weight)
        nn.init.zeros_(self.class_residual_head.bias)
        nn.init.zeros_(self.boundary_head.weight)
        nn.init.constant_(self.boundary_head.bias, -2.0)

    def forward(
        self,
        low: torch.Tensor,
        mid: torch.Tensor,
        semantic_feature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        target_size = low.shape[-2:]
        low_feature = self.low_project(low)
        mid_feature = F.interpolate(
            self.mid_project(mid),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        feature = self.fuse(torch.cat([low_feature, mid_feature], dim=1))

        semantic_gate = F.interpolate(
            torch.sigmoid(self.semantic_gate(semantic_feature)),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        feature = feature * (0.5 + semantic_gate)

        boundary_logits = self.boundary_head(feature)
        boundary_probability = torch.sigmoid(boundary_logits)
        class_residual = self.class_residual_head(feature)
        return {
            "feature": feature,
            "semantic_gate": semantic_gate,
            "boundary_logits": boundary_logits,
            "boundary_probability": boundary_probability,
            "class_residual": class_residual,
        }


class SceneSegRBDNet(nn.Module):
    """Region-Boundary Decoupled Scene Segmentation Network.

    Region branch:
        Frozen DeepLabV3 semantic baseline + trainable multi-scale region
        adapter. It is optimized for interior pixels and class consistency.

    Boundary branch:
        A shallow high-resolution stream using layer1/layer2 features. It
        predicts a boundary map and class-logit residuals.

    Controlled fusion:
        final = region_logits + boundary_scale * p_boundary * boundary_residual

    Both residual heads are zero initialized, therefore epoch-0 output exactly
    reproduces the trained DeepLabV3 baseline.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        initial_region_scale: float = 0.05,
        initial_boundary_scale: float = 0.10,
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

        self.region_adapter = RegionContextAdapter(channels=256)
        self.region_delta_head = nn.Sequential(
            ConvBNAct(256, 128, kernel_size=3),
            nn.Dropout2d(0.10),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )
        nn.init.zeros_(self.region_delta_head[-1].weight)
        nn.init.zeros_(self.region_delta_head[-1].bias)

        self.boundary_stream = BoundaryDetailStream(
            low_channels=256,
            mid_channels=512,
            semantic_channels=256,
            hidden_channels=128,
            num_classes=num_classes,
        )

        self.region_scale_logit = nn.Parameter(
            self._probability_to_logit(initial_region_scale)
        )
        self.boundary_scale_logit = nn.Parameter(
            self._probability_to_logit(initial_boundary_scale)
        )
        self.semantic_frozen = False

    @staticmethod
    def _probability_to_logit(value: float) -> torch.Tensor:
        value = float(min(max(value, 1e-4), 1.0 - 1e-4))
        return torch.log(torch.tensor(value / (1.0 - value)))

    @property
    def region_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.region_scale_logit)

    @property
    def boundary_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.boundary_scale_logit)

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
                mapped["backbone." + key[len("model.backbone."):]] = value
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
            "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        low = self.backbone.layer1(x)
        mid = self.backbone.layer2(low)
        x = self.backbone.layer3(mid)
        high = self.backbone.layer4(x)

        semantic_feature = self.semantic_head[0](high)
        baseline_logits = semantic_feature
        for index in range(1, len(self.semantic_head)):
            baseline_logits = self.semantic_head[index](baseline_logits)
        return low, mid, semantic_feature, baseline_logits

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        input_size = x.shape[-2:]

        if self.semantic_frozen:
            with torch.no_grad():
                low, mid, semantic_feature, baseline_logits = (
                    self._semantic_forward(x)
                )
            low = low.detach()
            mid = mid.detach()
            semantic_feature = semantic_feature.detach()
            baseline_logits = baseline_logits.detach()
        else:
            low, mid, semantic_feature, baseline_logits = self._semantic_forward(x)

        region_feature = semantic_feature + self.region_adapter(semantic_feature)
        region_delta = self.region_delta_head(region_feature)
        region_logits_low = baseline_logits + self.region_scale * region_delta
        region_logits = F.interpolate(
            region_logits_low,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        boundary = self.boundary_stream(low, mid, region_feature)
        gated_boundary_residual = (
            self.boundary_scale
            * boundary["boundary_probability"]
            * boundary["class_residual"]
        )
        boundary_residual_full = F.interpolate(
            gated_boundary_residual,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        final_logits = region_logits + boundary_residual_full

        if not return_aux:
            return final_logits

        return {
            "logits": final_logits,
            "baseline_logits": F.interpolate(
                baseline_logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            ),
            "region_logits": region_logits,
            "region_logits_low": region_logits_low,
            "region_feature": region_feature,
            "region_delta": region_delta,
            "boundary_feature": boundary["feature"],
            "boundary_semantic_gate": boundary["semantic_gate"],
            "boundary_logits": boundary["boundary_logits"],
            "boundary_probability": boundary["boundary_probability"],
            "boundary_class_residual": boundary["class_residual"],
            "gated_boundary_residual": gated_boundary_residual,
            "boundary_residual_full": boundary_residual_full,
            "region_scale": self.region_scale,
            "boundary_scale": self.boundary_scale,
        }
