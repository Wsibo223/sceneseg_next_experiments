from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.sceneseg_rabnet import SceneSegRABNet
from src.sceneseg_boundary_arc import BoundaryArcRefiner


class FrozenRABNetWithArc(nn.Module):
    """Add a trainable boundary-enclosed region refiner after a trained RABNet.

    The existing RABNet is loaded from its best checkpoint and completely
    frozen. Only the post-fusion boundary-arc refiner is trained. Therefore,
    this experiment does not retrain RABNet and cleanly measures the incremental
    value of the boundary-arc idea.
    """

    def __init__(
        self,
        rabnet: SceneSegRABNet,
        num_classes: int,
        arc_steps: int = 6,
        max_arc_scale: float = 0.35,
        initial_arc_scale: float = 0.0,
        barrier_power: float = 2.0,
    ) -> None:
        super().__init__()
        self.rabnet = rabnet
        self.arc_refiner = BoundaryArcRefiner(
            num_classes=num_classes,
            steps=arc_steps,
            max_scale=max_arc_scale,
            initial_scale=initial_arc_scale,
            barrier_power=barrier_power,
        )
        self.freeze_rabnet()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        num_classes: int,
        arc_steps: int = 6,
        max_arc_scale: float = 0.35,
        initial_arc_scale: float = 0.0,
        barrier_power: float = 2.0,
        map_location: str | torch.device = "cpu",
    ) -> tuple["FrozenRABNetWithArc", dict[str, Any]]:
        path = Path(checkpoint_path)
        try:
            checkpoint = torch.load(
                path, map_location=map_location, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(path, map_location=map_location)

        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(
                f"{path} is not a SceneSeg-RABNet training checkpoint."
            )

        args = checkpoint.get("args", {}) or {}
        rabnet = SceneSegRABNet(
            num_classes=num_classes,
            pretrained_backbone=False,
            propagation_steps=int(args.get("propagation_steps", 4)),
            max_region_scale=float(args.get("max_region_scale", 0.50)),
            max_boundary_scale=float(args.get("max_boundary_scale", 0.50)),
            initial_boundary_scale=float(
                args.get("initial_boundary_scale", 0.10)
            ),
        )
        state = checkpoint["model"]
        if any(key.startswith("module.") for key in state):
            state = {
                key[len("module."):] if key.startswith("module.") else key: value
                for key, value in state.items()
            }
        rabnet.load_state_dict(state, strict=True)
        rabnet.set_semantic_frozen(True)

        model = cls(
            rabnet=rabnet,
            num_classes=num_classes,
            arc_steps=arc_steps,
            max_arc_scale=max_arc_scale,
            initial_arc_scale=initial_arc_scale,
            barrier_power=barrier_power,
        )
        metadata = {
            "path": str(path),
            "epoch": checkpoint.get("epoch"),
            "best_metric": checkpoint.get("best_metric"),
            "args": args,
        }
        return model, metadata

    def freeze_rabnet(self) -> None:
        for parameter in self.rabnet.parameters():
            parameter.requires_grad = False
        self.rabnet.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.rabnet.eval()
        self.arc_refiner.train(mode)
        return self

    @property
    def arc_scale(self) -> torch.Tensor:
        return self.arc_refiner.scale

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.rabnet(x, return_aux=True)
        base = {
            key: value.detach() if isinstance(value, torch.Tensor) else value
            for key, value in base.items()
        }
        arc = self.arc_refiner(
            logits_full=base["logits"],
            boundary_probability=base["scalar_boundary_probability"],
        )
        if not return_aux:
            return arc["logits"]
        return {
            "logits": arc["logits"],
            "rabnet_logits": base["logits"],
            "rabnet_region_logits": base["region_logits"],
            "boundary_probability": base["scalar_boundary_probability"],
            "support_probability": arc["support_probability"],
            "arc_gate": arc["interior_gate"],
            "arc_disagreement": arc["disagreement"],
            "arc_residual_low": arc["arc_residual_low"],
            "arc_residual_full": arc["arc_residual_full"],
            "arc_scale": arc["arc_scale"],
        }
