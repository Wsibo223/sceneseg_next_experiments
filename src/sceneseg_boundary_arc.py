from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.segmentation import deeplabv3_resnet50

from src.sceneseg_rabnet import (
    BilateralContrastBoundaryBranch,
    DIRECTIONS,
    ConvGNAct,
    shift_replicate,
)


class BoundaryArcRefiner(nn.Module):
    """Contour-guided interior consistency refinement.

    This module is intentionally placed after boundary residual fusion.
    It does not detect boundaries by itself. Instead, it uses the predicted
    boundary as a barrier and lets class evidence diffuse only inside regions.
    Isolated class islands that disagree with a strongly supported surrounding
    region can therefore be corrected, while diffusion is suppressed across
    predicted boundaries.
    """

    def __init__(
        self,
        num_classes: int,
        steps: int = 6,
        max_scale: float = 0.50,
        initial_scale: float = 0.0,
        barrier_power: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.steps = int(steps)
        self.max_scale = float(max_scale)
        self.barrier_power = float(barrier_power)

        # Inputs: boundary, confidence, entropy, support confidence,
        # disagreement with neighborhood, support margin.
        self.gate_head = nn.Sequential(
            ConvGNAct(6, 32, kernel_size=3),
            ConvGNAct(32, 16, kernel_size=3),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -2.0)

        ratio = max(min(initial_scale / self.max_scale, 0.999), -0.999)
        self.scale_raw = nn.Parameter(
            torch.atanh(torch.tensor(ratio, dtype=torch.float32))
        )

    @property
    def scale(self) -> torch.Tensor:
        return self.max_scale * torch.tanh(self.scale_raw)

    def _barrier_diffusion(
        self,
        probability: torch.Tensor,
        boundary: torch.Tensor,
    ) -> torch.Tensor:
        propagated = probability
        for step in range(self.steps):
            numerator = propagated.new_zeros(propagated.shape)
            denominator = propagated.new_zeros(
                (propagated.shape[0], 1, *propagated.shape[-2:])
            )
            for dy, dx in DIRECTIONS:
                neighbor_prob = shift_replicate(propagated, dy, dx)
                neighbor_boundary = shift_replicate(boundary, dy, dx)
                pair_barrier = torch.maximum(boundary, neighbor_boundary)
                weight = (1.0 - pair_barrier).clamp(0.0, 1.0).pow(
                    self.barrier_power
                )
                if dy != 0 and dx != 0:
                    weight = weight * 0.70710678
                numerator = numerator + weight * neighbor_prob
                denominator = denominator + weight
            neighbor_average = numerator / denominator.clamp_min(1e-6)
            # Conservative schedule: later iterations have smaller steps.
            alpha = 0.55 / (1.0 + 0.15 * float(step))
            propagated = (1.0 - alpha) * propagated + alpha * neighbor_average
            propagated = propagated.clamp_min(1e-7)
            propagated = propagated / propagated.sum(dim=1, keepdim=True)
        return propagated

    def forward(
        self,
        logits_full: torch.Tensor,
        boundary_probability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        low_size = boundary_probability.shape[-2:]
        logits_low = F.interpolate(
            logits_full,
            size=low_size,
            mode='bilinear',
            align_corners=False,
        )
        probability = torch.softmax(logits_low.float(), dim=1).to(
            logits_low.dtype
        )
        boundary = boundary_probability.clamp(0.0, 1.0)
        support = self._barrier_diffusion(probability, boundary)

        confidence, current_label = probability.max(dim=1, keepdim=True)
        support_sorted = torch.topk(support, k=2, dim=1).values
        support_confidence = support_sorted[:, 0:1]
        support_margin = support_sorted[:, 0:1] - support_sorted[:, 1:2]
        current_support = torch.gather(support, 1, current_label)
        disagreement = (support_confidence - current_support).clamp(0.0, 1.0)
        entropy = -(
            probability.clamp_min(1e-7)
            * probability.clamp_min(1e-7).log()
        ).sum(dim=1, keepdim=True)
        entropy = entropy / max(float(torch.log(torch.tensor(self.num_classes))), 1e-6)

        gate_input = torch.cat(
            [
                boundary,
                confidence,
                entropy,
                support_confidence,
                disagreement,
                support_margin,
            ],
            dim=1,
        )
        learned_gate = torch.sigmoid(self.gate_head(gate_input))
        interior_gate = (
            learned_gate
            * (1.0 - boundary).clamp(0.0, 1.0).square()
            * disagreement
            * support_confidence
        )

        eps = 1e-6
        delta = torch.log(support.clamp_min(eps)) - torch.log(
            probability.clamp_min(eps)
        )
        delta = delta - delta.mean(dim=1, keepdim=True)
        arc_residual_low = self.scale * interior_gate * delta
        arc_residual_full = F.interpolate(
            arc_residual_low,
            size=logits_full.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
        refined_logits = logits_full + arc_residual_full

        return {
            'logits': refined_logits,
            'support_probability': support,
            'interior_gate': interior_gate,
            'disagreement': disagreement,
            'arc_residual_low': arc_residual_low,
            'arc_residual_full': arc_residual_full,
            'arc_scale': self.scale,
        }


class BaselineRegionBoundaryAblation(nn.Module):
    """Baseline region prediction + current boundary branch, optionally arc refinement.

    Variant A (boundary_only):
        final = baseline logits + boundary probability * boundary residual

    Variant B (boundary_arc):
        boundary_only result + contour-guided interior consistency residual

    The region branch from SceneSeg-RABNet is completely absent. This is the
    clean ablation requested to isolate the boundary branch.
    """

    def __init__(
        self,
        num_classes: int,
        use_arc: bool = False,
        max_boundary_scale: float = 0.50,
        initial_boundary_scale: float = 0.10,
        arc_steps: int = 6,
        max_arc_scale: float = 0.50,
        initial_arc_scale: float = 0.0,
    ) -> None:
        super().__init__()
        baseline = deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
            aux_loss=False,
        )
        self.backbone = baseline.backbone
        self.semantic_head = baseline.classifier
        self.boundary_branch = BilateralContrastBoundaryBranch(
            num_classes=num_classes
        )
        self.use_arc = bool(use_arc)
        self.arc_refiner = (
            BoundaryArcRefiner(
                num_classes=num_classes,
                steps=arc_steps,
                max_scale=max_arc_scale,
                initial_scale=initial_arc_scale,
            )
            if self.use_arc
            else None
        )
        self.max_boundary_scale = float(max_boundary_scale)
        ratio = max(
            min(initial_boundary_scale / self.max_boundary_scale, 0.999),
            -0.999,
        )
        self.boundary_scale_raw = nn.Parameter(
            torch.atanh(torch.tensor(ratio, dtype=torch.float32))
        )
        self.semantic_frozen = False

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
    def _extract_baseline_state(checkpoint: Any) -> dict[str, torch.Tensor]:
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            state = checkpoint['model']
        elif isinstance(checkpoint, dict):
            state = checkpoint
        else:
            raise TypeError('Unsupported checkpoint object.')

        mapped: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith('model.backbone.'):
                mapped['backbone.' + key[len('model.backbone.'):]] = value
            elif key.startswith('model.classifier.'):
                mapped['semantic_head.' + key[len('model.classifier.'):]] = value
            elif key.startswith('backbone.'):
                mapped[key] = value
            elif key.startswith('classifier.'):
                mapped['semantic_head.' + key[len('classifier.'):]] = value
            elif key.startswith('semantic_head.'):
                mapped[key] = value
        return mapped

    def load_semantic_checkpoint(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = 'cpu',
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
            raise ValueError(f'No semantic weights found in {path}.')
        incompatible = self.load_state_dict(mapped, strict=False)
        semantic_missing = [
            key for key in incompatible.missing_keys
            if key.startswith('backbone.') or key.startswith('semantic_head.')
        ]
        semantic_unexpected = [
            key for key in incompatible.unexpected_keys
            if key.startswith('backbone.') or key.startswith('semantic_head.')
        ]
        if semantic_missing or semantic_unexpected:
            raise RuntimeError(
                'Checkpoint did not match semantic path. '
                f'missing={semantic_missing[:8]}, '
                f'unexpected={semantic_unexpected[:8]}'
            )
        return {
            'path': str(path),
            'epoch': checkpoint.get('epoch') if isinstance(checkpoint, dict) else None,
            'best_metric': checkpoint.get('best_metric') if isinstance(checkpoint, dict) else None,
            'loaded_tensors': len(mapped),
        }

    def _semantic_forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        low = self.backbone.layer1(x)
        mid = self.backbone.layer2(low)
        x = self.backbone.layer3(mid)
        high = self.backbone.layer4(x)
        semantic_feature = self.semantic_head[0](high)
        logits_low = semantic_feature
        for index in range(1, len(self.semantic_head)):
            logits_low = self.semantic_head[index](logits_low)
        return low, mid, logits_low

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        input_size = x.shape[-2:]
        if self.semantic_frozen:
            with torch.no_grad():
                low, mid, baseline_logits_low = self._semantic_forward(x)
            low = low.detach()
            mid = mid.detach()
            baseline_logits_low = baseline_logits_low.detach()
        else:
            low, mid, baseline_logits_low = self._semantic_forward(x)

        coarse_probability_low = torch.softmax(
            baseline_logits_low.float(), dim=1
        ).to(baseline_logits_low.dtype)
        boundary = self.boundary_branch(
            low, mid, coarse_probability_low
        )

        baseline_logits = F.interpolate(
            baseline_logits_low,
            size=input_size,
            mode='bilinear',
            align_corners=False,
        )
        gated_boundary_residual = (
            self.boundary_scale
            * boundary['scalar_boundary_probability']
            * boundary['class_residual']
        )
        boundary_residual_full = F.interpolate(
            gated_boundary_residual,
            size=input_size,
            mode='bilinear',
            align_corners=False,
        )
        boundary_only_logits = baseline_logits + boundary_residual_full

        if self.arc_refiner is not None:
            arc = self.arc_refiner(
                boundary_only_logits,
                boundary['scalar_boundary_probability'],
            )
            final_logits = arc['logits']
        else:
            arc = None
            final_logits = boundary_only_logits

        if not return_aux:
            return final_logits

        result = {
            'logits': final_logits,
            'baseline_logits': baseline_logits,
            'baseline_logits_low': baseline_logits_low,
            'coarse_probability_low': coarse_probability_low,
            'boundary_only_logits': boundary_only_logits,
            'boundary_residual_full': boundary_residual_full,
            'boundary_scale': self.boundary_scale,
            'boundary_feature': boundary['feature'],
            'appearance_contrast': boundary['appearance_contrast'],
            'structure_contrast': boundary['structure_contrast'],
            'semantic_contrast': boundary['semantic_contrast'],
            'directional_barrier_logits': boundary['directional_barrier_logits'],
            'directional_barrier_probability': boundary['directional_barrier_probability'],
            'scalar_boundary_logits': boundary['scalar_boundary_logits'],
            'scalar_boundary_probability': boundary['scalar_boundary_probability'],
            'class_residual': boundary['class_residual'],
            'use_arc': self.use_arc,
        }
        if arc is not None:
            result.update({
                'arc_support_probability': arc['support_probability'],
                'arc_interior_gate': arc['interior_gate'],
                'arc_disagreement': arc['disagreement'],
                'arc_residual_low': arc['arc_residual_low'],
                'arc_residual_full': arc['arc_residual_full'],
                'arc_scale': arc['arc_scale'],
            })
        return result
