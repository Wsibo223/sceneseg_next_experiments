#!/usr/bin/env python3
"""
Compute interior-vs-boundary errors for the trained DeepLabV3-ResNet50 baseline.

The definitions exactly match the previous SceneSeg-Net diagnostic:
- Ground-truth semantic boundaries are dilated by +/- boundary_width pixels.
- Pixels inside that band are "boundary" pixels.
- Other valid pixels are "interior" pixels.

It can also read the previously saved SceneSeg-Net confusion matrices and
produce a direct baseline-vs-SceneSeg-Net comparison.

Example:
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python analyze_baseline_interior_boundary.py \
  --data_root data/ADEChallengeData2016 \
  --checkpoint runs/ade20k6_public_benchmark_gpu0/deeplabv3_r50/best.pt \
  --out_dir outputs/deeplabv3_baseline_diagnostic \
  --compare_dir outputs/scenesegnet_current_epoch43 \
  --device cuda:0 \
  --img_size 384 \
  --scan_limit 300 \
  --batch_size 2 \
  --workers 8 \
  --boundary_width 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ade20k import ADE20KDataset, ADE6_NAMES, get_task_spec  # noqa: E402
from src.models import build_model  # noqa: E402
from src.transforms import SegTransform  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", default="outputs/deeplabv3_baseline_diagnostic")
    p.add_argument(
        "--compare_dir",
        default="",
        help="Optional SceneSeg-Net diagnostic directory containing confusion_*.npy",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--scan_limit", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--boundary_width", type=int, default=5)
    return p.parse_args()


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def semantic_boundary(mask: torch.Tensor) -> torch.Tensor:
    """mask: [B,H,W] -> one-pixel semantic boundary [B,H,W]."""
    boundary = torch.zeros_like(mask, dtype=torch.bool)
    boundary[:, 1:, :] |= mask[:, 1:, :] != mask[:, :-1, :]
    boundary[:, :-1, :] |= mask[:, :-1, :] != mask[:, 1:, :]
    boundary[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    boundary[:, :, :-1] |= mask[:, :, :-1] != mask[:, :, 1:]
    return boundary


def dilate_bool(mask: torch.Tensor, width: int) -> torch.Tensor:
    if width <= 0:
        return mask
    kernel = 2 * width + 1
    return (
        F.max_pool2d(
            mask.float().unsqueeze(1),
            kernel_size=kernel,
            stride=1,
            padding=width,
        ).squeeze(1)
        > 0
    )


def confusion_matrix(
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    num_classes: int = 6,
) -> np.ndarray:
    gt_valid = gt[valid].astype(np.int64)
    pred_valid = pred[valid].astype(np.int64)
    index = num_classes * gt_valid + pred_valid
    return np.bincount(
        index, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)


def metrics_from_confusion(cm: np.ndarray) -> dict:
    total = int(cm.sum())
    correct = int(np.trace(cm))
    wrong = total - correct

    tp = np.diag(cm).astype(np.float64)
    gt_count = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    union = gt_count + pred_count - tp

    iou = np.divide(
        tp,
        union,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=union > 0,
    )
    class_acc = np.divide(
        tp,
        gt_count,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=gt_count > 0,
    )

    return {
        "pixels": total,
        "correct": correct,
        "wrong": wrong,
        "error_rate": wrong / max(total, 1),
        "pixel_accuracy": correct / max(total, 1),
        "miou": float(np.nanmean(iou)),
        "miou_fg": float(np.nanmean(iou[1:])),
        "mean_class_accuracy": float(np.nanmean(class_acc)),
        "iou_per_class": {
            name: None if np.isnan(value) else float(value)
            for name, value in zip(ADE6_NAMES, iou)
        },
    }


def load_baseline(checkpoint: Path, device: torch.device):
    model = build_model(
        name="deeplabv3_r50",
        num_classes=6,
        pretrained=False,
    )
    ckpt = safe_torch_load(checkpoint)

    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(
            f"{checkpoint} is not a project training checkpoint with a 'model' field."
        )

    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()

    metadata = {
        "checkpoint": str(checkpoint),
        "epoch": ckpt.get("epoch"),
        "best_metric": ckpt.get("best_metric"),
        "args": ckpt.get("args"),
    }
    return model, metadata


@torch.inference_mode()
def evaluate(
    model,
    loader,
    device: torch.device,
    boundary_width: int,
):
    cm_all = np.zeros((6, 6), dtype=np.int64)
    cm_interior = np.zeros((6, 6), dtype=np.int64)
    cm_boundary = np.zeros((6, 6), dtype=np.int64)
    rows: list[dict] = []

    for batch_index, (images, masks, names) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(images)

        predictions = logits.argmax(dim=1)

        valid = masks != 255
        boundary = dilate_bool(semantic_boundary(masks), boundary_width) & valid
        interior = valid & (~boundary)
        wrong = predictions != masks

        for i, image_name in enumerate(names):
            gt_np = masks[i].cpu().numpy()
            pred_np = predictions[i].cpu().numpy()
            valid_np = valid[i].cpu().numpy()
            interior_np = interior[i].cpu().numpy()
            boundary_np = boundary[i].cpu().numpy()

            cm_all += confusion_matrix(gt_np, pred_np, valid_np)
            cm_interior += confusion_matrix(gt_np, pred_np, interior_np)
            cm_boundary += confusion_matrix(gt_np, pred_np, boundary_np)

            valid_count = int(valid[i].sum().item())
            interior_count = int(interior[i].sum().item())
            boundary_count = int(boundary[i].sum().item())

            total_wrong = int((wrong[i] & valid[i]).sum().item())
            interior_wrong = int((wrong[i] & interior[i]).sum().item())
            boundary_wrong = int((wrong[i] & boundary[i]).sum().item())

            rows.append(
                {
                    "image": image_name,
                    "total_error": total_wrong / max(valid_count, 1),
                    "interior_error": interior_wrong / max(interior_count, 1),
                    "boundary_error": boundary_wrong / max(boundary_count, 1),
                    "error_interior_share": interior_wrong / max(total_wrong, 1),
                }
            )

        if batch_index % 20 == 0:
            print(f"[scan] processed {batch_index * loader.batch_size} images")

    return rows, cm_all, cm_interior, cm_boundary


def save_confusion_csv(cm: np.ndarray, path: Path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ground_truth/predicted", *ADE6_NAMES])
        for name, row in zip(ADE6_NAMES, cm):
            writer.writerow([name, *row.tolist()])


def diagnostic_from_directory(directory: Path) -> dict:
    cms = {
        "all": np.load(directory / "confusion_all.npy"),
        "interior": np.load(directory / "confusion_interior.npy"),
        "boundary": np.load(directory / "confusion_boundary.npy"),
    }
    metrics = {name: metrics_from_confusion(cm) for name, cm in cms.items()}
    all_wrong = metrics["all"]["wrong"]
    metrics["interior_error_share"] = (
        metrics["interior"]["wrong"] / max(all_wrong, 1)
    )
    metrics["boundary_error_share"] = (
        metrics["boundary"]["wrong"] / max(all_wrong, 1)
    )
    return metrics


def print_summary(model_name: str, summary: dict):
    print("\n" + "=" * 74)
    print(model_name)
    print("=" * 74)
    for region, label in [
        ("all", "全图"),
        ("interior", "内部"),
        ("boundary", "边界"),
    ]:
        m = summary[region]
        print(
            f"{label}: pixels={m['pixels']:,}, wrong={m['wrong']:,}, "
            f"error_rate={m['error_rate']:.4%}, "
            f"mIoU_fg={m['miou_fg']:.4%}"
        )
    print(
        f"全部错误中，内部错误占比: "
        f"{summary['interior_error_share']:.4%}"
    )
    print(
        f"全部错误中，边界错误占比: "
        f"{summary['boundary_error_share']:.4%}"
    )


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    device = torch.device(args.device)
    if device.type == "cuda":
        print("Visible CUDA device count:", torch.cuda.device_count())
        print("Using logical device:", device)
        print("GPU name:", torch.cuda.get_device_name(device))

    model, checkpoint_metadata = load_baseline(Path(args.checkpoint), device)
    print(
        "Checkpoint metadata:\n"
        + json.dumps(checkpoint_metadata, ensure_ascii=False, indent=2)
    )

    dataset = ADE20KDataset(
        root=args.data_root,
        split="validation",
        task="ade20k6",
        transform=SegTransform(args.img_size, train=False),
        max_samples=args.scan_limit,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    rows, cm_all, cm_interior, cm_boundary = evaluate(
        model=model,
        loader=loader,
        device=device,
        boundary_width=args.boundary_width,
    )

    with (out_dir / "per_image_error.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for name, cm in [
        ("all", cm_all),
        ("interior", cm_interior),
        ("boundary", cm_boundary),
    ]:
        np.save(out_dir / f"confusion_{name}.npy", cm)
        save_confusion_csv(cm, out_dir / f"confusion_{name}.csv")

    summary = {
        "model": "deeplabv3_r50",
        "scan_count": len(dataset),
        "img_size": args.img_size,
        "boundary_width": args.boundary_width,
        "checkpoint": checkpoint_metadata,
        "all": metrics_from_confusion(cm_all),
        "interior": metrics_from_confusion(cm_interior),
        "boundary": metrics_from_confusion(cm_boundary),
    }
    all_wrong = summary["all"]["wrong"]
    summary["interior_error_share"] = (
        summary["interior"]["wrong"] / max(all_wrong, 1)
    )
    summary["boundary_error_share"] = (
        summary["boundary"]["wrong"] / max(all_wrong, 1)
    )

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print_summary("DeepLabV3-ResNet50 baseline", summary)

    if args.compare_dir:
        compare_dir = Path(args.compare_dir)
        scene_summary = diagnostic_from_directory(compare_dir)
        print_summary("SceneSeg-Net", scene_summary)

        comparison_rows = []
        for metric_label, region, key in [
            ("全图错误率", "all", "error_rate"),
            ("内部错误率", "interior", "error_rate"),
            ("边界错误率", "boundary", "error_rate"),
            ("全图 mIoU-fg", "all", "miou_fg"),
            ("内部 mIoU-fg", "interior", "miou_fg"),
            ("边界 mIoU-fg", "boundary", "miou_fg"),
        ]:
            baseline_value = summary[region][key]
            scene_value = scene_summary[region][key]
            comparison_rows.append(
                {
                    "metric": metric_label,
                    "baseline": baseline_value,
                    "scenesegnet": scene_value,
                    "scenesegnet_minus_baseline": scene_value - baseline_value,
                }
            )

        for metric_label, key in [
            ("内部错误占全部错误", "interior_error_share"),
            ("边界错误占全部错误", "boundary_error_share"),
        ]:
            baseline_value = summary[key]
            scene_value = scene_summary[key]
            comparison_rows.append(
                {
                    "metric": metric_label,
                    "baseline": baseline_value,
                    "scenesegnet": scene_value,
                    "scenesegnet_minus_baseline": scene_value - baseline_value,
                }
            )

        comparison_path = out_dir / "baseline_vs_scenesegnet.csv"
        with comparison_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "metric",
                    "baseline",
                    "scenesegnet",
                    "scenesegnet_minus_baseline",
                ],
            )
            writer.writeheader()
            writer.writerows(comparison_rows)

        print("\n直接对比：")
        for row in comparison_rows:
            print(
                f"{row['metric']}: baseline={row['baseline']:.4%}, "
                f"SceneSeg-Net={row['scenesegnet']:.4%}, "
                f"差值={row['scenesegnet_minus_baseline']:+.4%}"
            )
        print(f"\nSaved comparison: {comparison_path}")

    print(f"\nAll outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
