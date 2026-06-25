#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


FILES = {
    "Baseline": Path(
        "runs/ade20k6_dual_branch_v2b/"
        "interior_res_lambda0.05_seed2026/"
        "initial_baseline_check.json"
    ),
    "V1": Path(
        "runs/ade20k6_dual_branch/"
        "frozen_semantic_seed2026/"
        "best_metrics.json"
    ),
    "V2-A": Path(
        "runs/ade20k6_dual_branch_v2a/"
        "square_gate_seed2026/"
        "best_metrics.json"
    ),
    "V2-B": Path(
        "runs/ade20k6_dual_branch_v2b/"
        "interior_res_lambda0.05_seed2026/"
        "best_metrics.json"
    ),
}


print(
    f"{'Model':<10} {'Epoch':>6} {'mIoU-fg':>10} "
    f"{'mIoU-all':>10} {'PixelAcc':>10} "
    f"{'Interior':>10} {'Boundary':>10}"
)

for name, path in FILES.items():
    if not path.exists():
        print(f"{name:<10} {'missing':>66}  {path}")
        continue

    data = json.loads(path.read_text(encoding="utf-8"))
    epoch = int(data.get("epoch", 0))
    print(
        f"{name:<10} {epoch:>6} "
        f"{data['miou_fg'] * 100:9.4f}% "
        f"{data['miou'] * 100:9.4f}% "
        f"{data['pixel_acc'] * 100:9.4f}% "
        f"{data['interior_error'] * 100:9.4f}% "
        f"{data['boundary_error'] * 100:9.4f}%"
    )
