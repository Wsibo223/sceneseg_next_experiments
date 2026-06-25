#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path

FILES = {
    "Baseline": Path(
        "runs/ade20k6_requested_ablation/"
        "baseline_region_boundary_seed2026/initial_baseline_check.json"
    ),
    "BoundaryOnly": Path(
        "runs/ade20k6_requested_ablation/"
        "baseline_region_boundary_seed2026/best_metrics.json"
    ),
    "RABNet": Path(
        "runs/ade20k6_requested_ablation/"
        "rabnet_plus_arc_seed2026/initial_rabnet_check.json"
    ),
    "RABNet+Arc": Path(
        "runs/ade20k6_requested_ablation/"
        "rabnet_plus_arc_seed2026/best_metrics.json"
    ),
}

print(
    f"{'Model':<14} {'Epoch':>6} {'mIoU-fg':>10} {'mIoU-all':>10} "
    f"{'PixelAcc':>10} {'Interior':>10} {'Boundary':>10}"
)
for name, path in FILES.items():
    if not path.exists():
        print(f"{name:<14} {'missing':>66}  {path}")
        continue
    d = json.loads(path.read_text(encoding="utf-8"))
    epoch = int(d.get("epoch", 0))
    print(
        f"{name:<14} {epoch:>6} "
        f"{d['miou_fg']*100:9.4f}% "
        f"{d['miou']*100:9.4f}% "
        f"{d['pixel_acc']*100:9.4f}% "
        f"{d['interior_error']*100:9.4f}% "
        f"{d['boundary_error']*100:9.4f}%"
    )
