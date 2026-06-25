from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

# Direction d means: compare/propagate from the pixel at (y + dy, x + dx).
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
OPPOSITE_DIRECTION: tuple[int, ...] = (1, 0, 3, 2, 7, 6, 5, 4)


def shift_replicate(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Return neighboring values aligned with each center pixel."""
    h, w = x.shape[-2:]
    pad = max(abs(dy), abs(dx), 1)
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    y0 = pad + dy
    x0 = pad + dx
    return padded[..., y0:y0 + h, x0:x0 + w]


def symmetrize_directional_probability(
    probability: torch.Tensor,
    directions: Sequence[tuple[int, int]] = DIRECTIONS,
) -> torch.Tensor:
    """Make pairwise edge/affinity probabilities approximately symmetric."""
    result: list[torch.Tensor] = []
    for index, (dy, dx) in enumerate(directions):
        opposite = OPPOSITE_DIRECTION[index]
        reverse_at_neighbor = shift_replicate(
            probability[:, opposite:opposite + 1], dy, dx
        )
        result.append(
            0.5 * (probability[:, index:index + 1] + reverse_at_neighbor)
        )
    return torch.cat(result, dim=1)


class ConvGNAct(nn.Sequential):
    """GroupNorm is used because the practical micro-batch is only 4."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        padding = kernel_size // 2
        norm_groups = 8
        while out_channels % norm_groups != 0 and norm_groups > 1:
            norm_groups //= 2
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(norm_groups, out_channels),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class DepthwiseSeparableGN(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            ConvGNAct(
                in_channels,
                in_channels,
                kernel_size=3,
                groups=in_channels,
            ),
            ConvGNAct(in_channels, out_channels, kernel_size=1),
        )


class BilateralContrastBoundaryBranch(nn.Module):
    """Boundary branch based on differences across both sides of an edge.

    It compares appearance, mid-level structure, and coarse semantic
    probability in eight directions and two radii. The branch predicts:
      1) directional barriers used to stop region propagation;
      2) a scalar semantic-boundary probability;
      3) class-logit residuals used only near predicted boundaries.
    """

    def __init__(
        self,
        num_classes: int,
        low_channels: int = 256,
        mid_channels: int = 512,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        self.low_project = nn.Sequential(
            ConvGNAct(low_channels, 64, kernel_size=1),
            DepthwiseSeparableGN(64, 64),
        )
        self.mid_project = nn.Sequential(
            ConvGNAct(mid_channels, 40, kernel_size=1),
            DepthwiseSeparableGN(40, 40),
        )
        self.semantic_project = ConvGNAct(
            num_classes, 24, kernel_size=1
        )

        # 8 directions x {appearance, structure, semantic} = 24 maps.
        self.contrast_encoder = nn.Sequential(
            ConvGNAct(24, 48, kernel_size=3),
            DepthwiseSeparableGN(48, 48),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(64 + 40 + 24 + 48, hidden_channels, kernel_size=3),
            DepthwiseSeparableGN(hidden_channels, hidden_channels),
            DepthwiseSeparableGN(hidden_channels, hidden_channels),
        )

        self.directional_barrier_head = nn.Conv2d(
            hidden_channels, len(DIRECTIONS), kernel_size=1
        )
        self.scalar_boundary_head = nn.Conv2d(
            hidden_channels, 1, kernel_size=1
        )
        self.class_residual_head = nn.Conv2d(
            hidden_channels, num_classes, kernel_size=1
        )

        # Start from a conservative boundary prior and zero class correction.
        nn.init.zeros_(self.directional_barrier_head.weight)
        nn.init.constant_(self.directional_barrier_head.bias, -1.5)
        nn.init.zeros_(self.scalar_boundary_head.weight)
        nn.init.constant_(self.scalar_boundary_head.bias, -2.0)
        nn.init.zeros_(self.class_residual_head.weight)
        nn.init.zeros_(self.class_residual_head.bias)

    @staticmethod
    def _directional_contrast(
        feature: torch.Tensor,
        radii: tuple[int, ...] = (1, 2),
    ) -> torch.Tensor:
        maps: list[torch.Tensor] = []
        for dy, dx in DIRECTIONS:
            contrast = feature.new_zeros(
                (feature.shape[0], 1, *feature.shape[-2:])
            )
            normalizer = 0.0
            for radius in radii:
                weight = 1.0 / float(radius)
                neighbor = shift_replicate(
                    feature, dy * radius, dx * radius
                )
                contrast = contrast + weight * (
                    feature - neighbor
                ).abs().mean(dim=1, keepdim=True)
                normalizer += weight
            maps.append(contrast / normalizer)
        return torch.cat(maps, dim=1)

    def forward(
        self,
        low: torch.Tensor,
        mid: torch.Tensor,
        coarse_probability_low: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        target_size = low.shape[-2:]
        low_feature = self.low_project(low)
        mid_feature = F.interpolate(
            self.mid_project(mid),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        semantic_feature = F.interpolate(
            self.semantic_project(coarse_probability_low),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        coarse_probability = F.interpolate(
            coarse_probability_low,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        appearance_contrast = self._directional_contrast(low_feature)
        structure_contrast = self._directional_contrast(mid_feature)
        semantic_contrast = self._directional_contrast(coarse_probability)
        all_contrast = torch.cat(
            [appearance_contrast, structure_contrast, semantic_contrast],
            dim=1,
        )
        contrast_feature = self.contrast_encoder(all_contrast)

        feature = self.fuse(
            torch.cat(
                [low_feature, mid_feature, semantic_feature, contrast_feature],
                dim=1,
            )
        )
        directional_logits = self.directional_barrier_head(feature)
        directional_probability = symmetrize_directional_probability(
            torch.sigmoid(directional_logits)
        )
        scalar_logits = self.scalar_boundary_head(feature)
        scalar_probability_raw = torch.sigmoid(scalar_logits)

        # Union of a point boundary prediction and directional pair barriers.
        directional_union = directional_probability.max(dim=1, keepdim=True).values
        scalar_probability = 1.0 - (
            1.0 - scalar_probability_raw
        ) * (1.0 - directional_union)

        return {
            "feature": feature,
            "appearance_contrast": appearance_contrast,
            "structure_contrast": structure_contrast,
            "semantic_contrast": semantic_contrast,
            "directional_barrier_logits": directional_logits,
            "directional_barrier_probability": directional_probability,
            "scalar_boundary_logits": scalar_logits,
            "scalar_boundary_probability_raw": scalar_probability_raw,
            "scalar_boundary_probability": scalar_probability,
            "class_residual": self.class_residual_head(feature),
        }


class SeedAffinityRegionBranch(nn.Module):
    """Region branch: reliable seeds + local semantic affinity + propagation."""

    def __init__(
        self,
        semantic_channels: int,
        num_classes: int,
        hidden_channels: int = 128,
        propagation_steps: int = 4,
    ) -> None:
        super().__init__()
        self.propagation_steps = int(propagation_steps)
        seed_in = semantic_channels + num_classes + 3
        self.seed_encoder = nn.Sequential(
            ConvGNAct(seed_in, hidden_channels, kernel_size=3),
            DepthwiseSeparableGN(hidden_channels, hidden_channels),
        )
        self.seed_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

        affinity_in = semantic_channels + num_classes + 1
        self.affinity_encoder = nn.Sequential(
            ConvGNAct(affinity_in, hidden_channels, kernel_size=3),
            DepthwiseSeparableGN(hidden_channels, hidden_channels),
            DepthwiseSeparableGN(hidden_channels, hidden_channels),
        )
        self.affinity_head = nn.Conv2d(
            hidden_channels, len(DIRECTIONS), kernel_size=1
        )

        nn.init.zeros_(self.seed_head.weight)
        nn.init.zeros_(self.seed_head.bias)
        nn.init.zeros_(self.affinity_head.weight)
        nn.init.constant_(self.affinity_head.bias, 0.5)

        # Stable, learnable diffusion strength in (0.25, 0.85).
        self.propagation_logit = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _local_semantic_consistency(
        probability: torch.Tensor,
    ) -> torch.Tensor:
        distances: list[torch.Tensor] = []
        for dy, dx in DIRECTIONS[:4]:
            neighbor = shift_replicate(probability, dy, dx)
            total_variation = 0.5 * (
                probability - neighbor
            ).abs().sum(dim=1, keepdim=True)
            distances.append(total_variation)
        mean_distance = torch.stack(distances, dim=0).mean(dim=0)
        return (1.0 - mean_distance).clamp(0.0, 1.0)

    @property
    def propagation_strength(self) -> torch.Tensor:
        return 0.25 + 0.60 * torch.sigmoid(self.propagation_logit)

    def forward(
        self,
        semantic_feature: torch.Tensor,
        coarse_probability: torch.Tensor,
        scalar_boundary_probability: torch.Tensor,
        directional_barrier_probability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        target_size = semantic_feature.shape[-2:]
        boundary = F.interpolate(
            scalar_boundary_probability,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        barriers = F.interpolate(
            directional_barrier_probability,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        confidence = coarse_probability.max(dim=1, keepdim=True).values
        consistency = self._local_semantic_consistency(coarse_probability)
        interior_prior = (1.0 - boundary).clamp(0.0, 1.0)

        seed_feature = self.seed_encoder(
            torch.cat(
                [
                    semantic_feature,
                    coarse_probability,
                    confidence,
                    consistency,
                    interior_prior,
                ],
                dim=1,
            )
        )
        seed_logits = self.seed_head(seed_feature)
        seed_probability = torch.sigmoid(seed_logits)

        affinity_feature = self.affinity_encoder(
            torch.cat(
                [semantic_feature, coarse_probability, seed_probability],
                dim=1,
            )
        )
        affinity_logits = self.affinity_head(affinity_feature)
        affinity_probability = symmetrize_directional_probability(
            torch.sigmoid(affinity_logits)
        )

        effective_affinity = (
            affinity_probability * (1.0 - barriers)
        ).clamp(0.0, 1.0)

        # Reliable seeds are confident, locally consistent, and not near edges.
        anchor = (
            seed_probability
            * (0.40 + 0.60 * confidence)
            * consistency
            * interior_prior.square()
        ).clamp(0.0, 0.98)

        propagated = coarse_probability
        strength = self.propagation_strength
        for step in range(self.propagation_steps):
            numerator = propagated.new_zeros(propagated.shape)
            denominator = propagated.new_zeros(
                (propagated.shape[0], 1, *propagated.shape[-2:])
            )
            for index, (dy, dx) in enumerate(DIRECTIONS):
                weight = effective_affinity[:, index:index + 1]
                neighbor = shift_replicate(propagated, dy, dx)
                numerator = numerator + weight * neighbor
                denominator = denominator + weight
            neighbor_average = numerator / denominator.clamp_min(1e-6)

            # Later steps are slightly more conservative to avoid over-smoothing.
            step_strength = strength / (1.0 + 0.20 * float(step))
            candidate = (
                (1.0 - step_strength) * propagated
                + step_strength * neighbor_average
            )
            propagated = anchor * coarse_probability + (1.0 - anchor) * candidate
            propagated = propagated.clamp_min(1e-7)
            propagated = propagated / propagated.sum(dim=1, keepdim=True)

        return {
            "seed_logits": seed_logits,
            "seed_probability": seed_probability,
            "confidence": confidence,
            "consistency": consistency,
            "interior_prior": interior_prior,
            "anchor": anchor,
            "affinity_logits": affinity_logits,
            "affinity_probability": affinity_probability,
            "effective_affinity": effective_affinity,
            "propagated_probability": propagated,
            "propagation_strength": strength,
        }


class SceneSegRABNet(nn.Module):
    """Region-Affinity and Boundary Network for six-class scene segmentation.

    The two branches are intentionally asymmetric:

    Region branch:
        DeepLabV3 semantic anchor -> reliable semantic seeds -> learned local
        affinity -> boundary-stopped iterative propagation. It produces only a
        conservative residual over the frozen baseline, mainly inside regions.

    Boundary branch:
        high-resolution appearance + mid-level structure + semantic bilateral
        contrasts -> directional barriers + scalar boundary + class residual.

    Initial output reproduces the trained DeepLabV3 baseline because the
    region gain starts at zero and the boundary residual head is zero-initialized.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        propagation_steps: int = 4,
        max_region_scale: float = 0.50,
        max_boundary_scale: float = 0.50,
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
        self.num_classes = num_classes

        self.boundary_branch = BilateralContrastBoundaryBranch(
            num_classes=num_classes
        )
        self.region_branch = SeedAffinityRegionBranch(
            semantic_channels=256,
            num_classes=num_classes,
            propagation_steps=propagation_steps,
        )

        self.max_region_scale = float(max_region_scale)
        self.max_boundary_scale = float(max_boundary_scale)
        self.region_scale_raw = nn.Parameter(torch.tensor(0.0))
        boundary_ratio = max(
            min(initial_boundary_scale / self.max_boundary_scale, 0.999),
            -0.999,
        )
        self.boundary_scale_raw = nn.Parameter(
            torch.atanh(torch.tensor(boundary_ratio, dtype=torch.float32))
        )
        self.semantic_frozen = False

    @property
    def region_scale(self) -> torch.Tensor:
        # Signed residual gain, exactly zero at initialization.
        return self.max_region_scale * torch.tanh(self.region_scale_raw)

    @property
    def boundary_scale(self) -> torch.Tensor:
        return self.max_boundary_scale * torch.tanh(self.boundary_scale_raw)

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
                path, map_location=map_location, weights_only=False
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
            key for key in incompatible.missing_keys
            if key.startswith("backbone.") or key.startswith("semantic_head.")
        ]
        semantic_unexpected = [
            key for key in incompatible.unexpected_keys
            if key.startswith("backbone.") or key.startswith("semantic_head.")
        ]
        if semantic_missing or semantic_unexpected:
            raise RuntimeError(
                "Baseline checkpoint did not match semantic branch. "
                f"missing={semantic_missing[:8]}, "
                f"unexpected={semantic_unexpected[:8]}"
            )
        return {
            "path": str(path),
            "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
            "best_metric": (
                checkpoint.get("best_metric")
                if isinstance(checkpoint, dict) else None
            ),
            "loaded_tensors": len(mapped),
        }

    def _semantic_forward(
        self, x: torch.Tensor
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
        baseline_logits_low = semantic_feature
        for index in range(1, len(self.semantic_head)):
            baseline_logits_low = self.semantic_head[index](baseline_logits_low)
        return low, mid, semantic_feature, baseline_logits_low

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        input_size = x.shape[-2:]
        if self.semantic_frozen:
            with torch.no_grad():
                low, mid, semantic_feature, baseline_logits_low = (
                    self._semantic_forward(x)
                )
            low = low.detach()
            mid = mid.detach()
            semantic_feature = semantic_feature.detach()
            baseline_logits_low = baseline_logits_low.detach()
        else:
            low, mid, semantic_feature, baseline_logits_low = (
                self._semantic_forward(x)
            )

        coarse_probability_low = torch.softmax(
            baseline_logits_low.float(), dim=1
        ).to(baseline_logits_low.dtype)

        boundary = self.boundary_branch(
            low, mid, coarse_probability_low
        )
        region = self.region_branch(
            semantic_feature,
            coarse_probability_low,
            boundary["scalar_boundary_probability"],
            boundary["directional_barrier_probability"],
        )

        eps = 1e-6
        propagated = region["propagated_probability"].clamp_min(eps)
        coarse = coarse_probability_low.clamp_min(eps)
        propagation_delta = torch.log(propagated) - torch.log(coarse)
        propagation_delta = propagation_delta - propagation_delta.mean(
            dim=1, keepdim=True
        )

        boundary_low = F.interpolate(
            boundary["scalar_boundary_probability"],
            size=baseline_logits_low.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        correction_gate = (
            (1.0 - boundary_low).square()
            * (0.25 + 0.75 * (1.0 - region["anchor"]))
        )
        region_residual_low = (
            self.region_scale * correction_gate * propagation_delta
        )
        region_logits_low = baseline_logits_low + region_residual_low
        region_logits = F.interpolate(
            region_logits_low,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        gated_boundary_residual = (
            self.boundary_scale
            * boundary["scalar_boundary_probability"]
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
                baseline_logits_low,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            ),
            "baseline_logits_low": baseline_logits_low,
            "coarse_probability_low": coarse_probability_low,
            "region_logits": region_logits,
            "region_logits_low": region_logits_low,
            "region_residual_low": region_residual_low,
            "propagation_delta": propagation_delta,
            "correction_gate": correction_gate,
            "seed_logits": region["seed_logits"],
            "seed_probability": region["seed_probability"],
            "seed_anchor": region["anchor"],
            "affinity_logits": region["affinity_logits"],
            "affinity_probability": region["affinity_probability"],
            "effective_affinity": region["effective_affinity"],
            "propagated_probability": region["propagated_probability"],
            "propagation_strength": region["propagation_strength"],
            "boundary_feature": boundary["feature"],
            "appearance_contrast": boundary["appearance_contrast"],
            "structure_contrast": boundary["structure_contrast"],
            "semantic_contrast": boundary["semantic_contrast"],
            "directional_barrier_logits": boundary[
                "directional_barrier_logits"
            ],
            "directional_barrier_probability": boundary[
                "directional_barrier_probability"
            ],
            "scalar_boundary_logits": boundary["scalar_boundary_logits"],
            "scalar_boundary_probability": boundary[
                "scalar_boundary_probability"
            ],
            "boundary_class_residual": boundary["class_residual"],
            "boundary_residual_full": boundary_residual_full,
            "region_scale": self.region_scale,
            "boundary_scale": self.boundary_scale,
        }
