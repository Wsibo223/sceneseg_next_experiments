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


class DualBranchSceneSegNetV2A(nn.Module):
    """Semantic main branch + boundary-gated local residual branch.

    Semantic branch
        The original torchvision DeepLabV3-ResNet50 baseline. It produces the
        coarse category logits and is initialized from the already trained
        baseline checkpoint.

    Detail branch
        Combines 1/4-resolution layer1 features with ASPP semantic features,
        predicts a boundary probability and a class-logit residual.

    Controlled fusion
        final = coarse + scale * sigmoid(boundary)^gate_power * residual

    Therefore the detail branch receives local correction authority near
    predicted boundaries, rather than the authority to rewrite the whole image.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        detail_channels: int = 128,
        initial_residual_scale: float = 0.10,
        gate_power: float = 2.0,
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

        # Keep the exact baseline module structure so its trained checkpoint can
        # be loaded without approximating or reimplementing DeepLabV3.
        self.backbone = baseline.backbone
        self.semantic_head = baseline.classifier

        # layer1: 256 channels at 1/4 resolution.
        self.low_project = ConvBNReLU(256, 48, kernel_size=1)
        # torchvision DeepLabV3 ASPP output: 256 channels at 1/8 resolution.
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

        # Start exactly from the coarse baseline prediction: the residual head
        # is zero-initialized. The learnable scale starts near 0.10 and remains
        # bounded in (0, 1) through a sigmoid.
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.boundary_head.weight)
        nn.init.constant_(self.boundary_head.bias, -2.0)

        initial_residual_scale = float(
            min(max(initial_residual_scale, 1e-4), 1.0 - 1e-4)
        )
        initial_logit = torch.log(
            torch.tensor(initial_residual_scale / (1.0 - initial_residual_scale))
        )
        self.residual_scale_logit = nn.Parameter(initial_logit.clone())
        if gate_power < 1.0:
            raise ValueError("gate_power must be >= 1.0")
        self.gate_power = float(gate_power)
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
    def _extract_baseline_state(checkpoint: Any) -> dict[str, torch.Tensor]:
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            state = checkpoint
        else:
            raise TypeError("Unsupported checkpoint object.")

        mapped: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            # Project wrapper checkpoint: model.backbone.*, model.classifier.*
            if key.startswith("model.backbone."):
                mapped["backbone." + key[len("model.backbone."):]] = value
            elif key.startswith("model.classifier."):
                mapped["semantic_head." + key[len("model.classifier."):]] = value
            # Raw torchvision checkpoint: backbone.*, classifier.*
            elif key.startswith("backbone."):
                mapped[key] = value
            elif key.startswith("classifier."):
                mapped["semantic_head." + key[len("classifier."):]] = value
            # Already mapped checkpoint.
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
            if key.startswith("backbone.") or key.startswith("semantic_head.")
        ]
        semantic_unexpected = [
            key
            for key in incompatible.unexpected_keys
            if key.startswith("backbone.") or key.startswith("semantic_head.")
        ]
        if semantic_missing or semantic_unexpected:
            raise RuntimeError(
                "Baseline semantic checkpoint did not match the model. "
                f"missing={semantic_missing[:8]}, "
                f"unexpected={semantic_unexpected[:8]}"
            )

        metadata = {
            "path": str(path),
            "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
            "best_metric": (
                checkpoint.get("best_metric")
                if isinstance(checkpoint, dict)
                else None
            ),
            "loaded_tensors": len(mapped),
        }
        return metadata

    def _semantic_forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Manually traverse the torchvision IntermediateLayerGetter so layer1
        # can be reused as the high-resolution detail feature.
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        low = self.backbone.layer1(x)
        x = self.backbone.layer2(low)
        x = self.backbone.layer3(x)
        high = self.backbone.layer4(x)

        semantic_feature = self.semantic_head[0](high)  # ASPP output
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
                low, semantic_feature, coarse_logits = self._semantic_forward(x)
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
        # V2-A: sharpen the boundary gate without changing the boundary head.
        # Values near zero are strongly suppressed, while confident boundary
        # positions retain most of their correction authority.
        effective_gate = boundary_probability.pow(self.gate_power)
        residual_logits = self.residual_head(detail_feature)

        coarse_full = F.interpolate(
            coarse_logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        gated_residual = (
            self.residual_scale
            * effective_gate
            * residual_logits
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
            "effective_gate": effective_gate,
            "residual_logits": residual_logits,
            "residual_scale": self.residual_scale,
        }
