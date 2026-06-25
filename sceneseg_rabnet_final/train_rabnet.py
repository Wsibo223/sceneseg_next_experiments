from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.ade20k import ADE20KDataset, get_task_spec
from src.metrics import ConfusionMatrix
from src.sceneseg_rabnet import DIRECTIONS, SceneSegRABNet
from src.transforms import SegTransform
from src.utils import (
    atomic_torch_save,
    configure_cuda,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train SceneSeg-RABNet: seed-affinity region propagation plus "
            "bilateral-contrast boundary refinement."
        )
    )
    p.add_argument("--data_root", required=True)
    p.add_argument("--baseline_checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum_steps", type=int, default=12)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--region_lr", type=float, default=2e-4)
    p.add_argument("--boundary_lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--early_stop", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument(
        "--precision", choices=["fp32", "fp16", "bf16"], default="fp16"
    )
    p.add_argument("--propagation_steps", type=int, default=4)
    p.add_argument("--train_boundary_width", type=int, default=4)
    p.add_argument("--eval_boundary_width", type=int, default=5)
    p.add_argument("--interior_protect_width", type=int, default=8)
    p.add_argument("--hard_interior_ratio", type=float, default=0.30)

    p.add_argument("--lambda_region_interior", type=float, default=0.35)
    p.add_argument("--lambda_seed", type=float, default=0.10)
    p.add_argument("--lambda_affinity", type=float, default=0.15)
    p.add_argument("--lambda_anchor_kl", type=float, default=0.08)
    p.add_argument("--lambda_boundary", type=float, default=0.30)
    p.add_argument("--lambda_directional_boundary", type=float, default=0.15)
    p.add_argument("--lambda_boundary_ce", type=float, default=0.35)
    p.add_argument("--lambda_boundary_leak", type=float, default=0.05)
    p.add_argument("--lambda_interior_boundary_residual", type=float, default=0.05)

    p.add_argument("--max_region_scale", type=float, default=0.50)
    p.add_argument("--max_boundary_scale", type=float, default=0.50)
    p.add_argument("--initial_boundary_scale", type=float, default=0.10)
    p.add_argument(
        "--train_semantic",
        action="store_true",
        help="Fine-tune DeepLabV3. Omit for the clean final experiment.",
    )
    p.add_argument("--resume", default="")
    return p.parse_args()


def amp_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type=device.type, enabled=enabled, dtype=dtype
    )


def poly_factor(step: int, total_steps: int, power: float = 0.9) -> float:
    return max(0.0, 1.0 - step / max(total_steps, 1)) ** power


def shift_constant(
    x: torch.Tensor,
    dy: int,
    dx: int,
    value: float | int,
) -> torch.Tensor:
    h, w = x.shape[-2:]
    pad = max(abs(dy), abs(dx), 1)
    padded = F.pad(x, (pad, pad, pad, pad), value=value)
    y0 = pad + dy
    x0 = pad + dx
    return padded[..., y0:y0 + h, x0:x0 + w]


def one_pixel_boundary(mask: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    valid = mask != ignore_index
    boundary = torch.zeros_like(mask, dtype=torch.bool)
    different = mask[:, 1:, :] != mask[:, :-1, :]
    pair_valid = valid[:, 1:, :] & valid[:, :-1, :]
    different &= pair_valid
    boundary[:, 1:, :] |= different
    boundary[:, :-1, :] |= different
    different = mask[:, :, 1:] != mask[:, :, :-1]
    pair_valid = valid[:, :, 1:] & valid[:, :, :-1]
    different &= pair_valid
    boundary[:, :, 1:] |= different
    boundary[:, :, :-1] |= different
    return boundary


def dilate_boundary(boundary: torch.Tensor, width: int) -> torch.Tensor:
    if width <= 0:
        return boundary
    kernel = 2 * width + 1
    return (
        F.max_pool2d(
            boundary.float().unsqueeze(1),
            kernel_size=kernel,
            stride=1,
            padding=width,
        ).squeeze(1) > 0
    )


def region_masks(
    masks: torch.Tensor,
    boundary_width: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = masks != ignore_index
    boundary = dilate_boundary(
        one_pixel_boundary(masks, ignore_index), boundary_width
    ) & valid
    interior = valid & (~boundary)
    return valid, interior, boundary


def resize_labels_and_valid(
    masks: torch.Tensor,
    size: tuple[int, int],
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = F.interpolate(
        masks.float().unsqueeze(1), size=size, mode="nearest"
    ).squeeze(1).long()
    valid = labels != ignore_index
    return labels, valid


def directional_pair_targets(
    masks: torch.Tensor,
    size: tuple[int, int],
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    labels, valid = resize_labels_and_valid(masks, size, ignore_index)
    same_targets: list[torch.Tensor] = []
    boundary_targets: list[torch.Tensor] = []
    pair_valids: list[torch.Tensor] = []
    for dy, dx in DIRECTIONS:
        neighbor_label = shift_constant(labels, dy, dx, ignore_index)
        neighbor_valid = shift_constant(valid.float(), dy, dx, 0.0) > 0.5
        pair_valid = valid & neighbor_valid
        same = (labels == neighbor_label) & pair_valid
        different = (labels != neighbor_label) & pair_valid
        same_targets.append(same.float().unsqueeze(1))
        boundary_targets.append(different.float().unsqueeze(1))
        pair_valids.append(pair_valid.unsqueeze(1))
    return (
        torch.cat(same_targets, dim=1),
        torch.cat(boundary_targets, dim=1),
        torch.cat(pair_valids, dim=1),
    )


def scalar_boundary_target_at(
    masks: torch.Tensor,
    size: tuple[int, int],
    width: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid, _, boundary = region_masks(masks, width, ignore_index)
    target = F.interpolate(
        boundary.float().unsqueeze(1), size=size, mode="nearest"
    )
    valid_low = F.interpolate(
        valid.float().unsqueeze(1), size=size, mode="nearest"
    ) > 0.5
    return target, valid_low


def masked_cross_entropy(
    logits: torch.Tensor,
    masks: torch.Tensor,
    selected: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    loss_map = F.cross_entropy(
        logits, masks, ignore_index=ignore_index, reduction="none"
    )
    if not selected.any():
        return loss_map.new_zeros(())
    return loss_map[selected].mean()


def hard_interior_cross_entropy(
    logits: torch.Tensor,
    masks: torch.Tensor,
    interior: torch.Tensor,
    ratio: float,
    ignore_index: int,
) -> torch.Tensor:
    loss_map = F.cross_entropy(
        logits, masks, ignore_index=ignore_index, reduction="none"
    )
    values = loss_map[interior]
    if values.numel() == 0:
        return loss_map.new_zeros(())
    ratio = float(min(max(ratio, 0.01), 1.0))
    k = max(1, int(math.ceil(values.numel() * ratio)))
    hard = torch.topk(values, k=k, sorted=False).values
    return 0.5 * values.mean() + 0.5 * hard.mean()


def balanced_binary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid_f = valid.float()
    positive = (target * valid_f).sum()
    negative = ((1.0 - target) * valid_f).sum()
    pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
    loss = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=pos_weight
    )
    return (loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)


def scalar_boundary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    bce = balanced_binary_loss(logits, target, valid)
    probability = torch.sigmoid(logits) * valid.float()
    target_valid = target * valid.float()
    intersection = (probability * target_valid).sum()
    dice = 1.0 - (
        (2.0 * intersection + 1.0)
        / (probability.sum() + target_valid.sum() + 1.0)
    )
    return 0.5 * bce + 0.5 * dice


def soft_seed_target(
    masks: torch.Tensor,
    baseline_logits_low: torch.Tensor,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = baseline_logits_low.shape[-2:]
    labels, valid = resize_labels_and_valid(masks, size, ignore_index)
    base_boundary = one_pixel_boundary(labels, ignore_index)
    near1 = dilate_boundary(base_boundary, 1)
    near2 = dilate_boundary(base_boundary, 2)
    near4 = dilate_boundary(base_boundary, 4)

    distance_score = torch.ones_like(labels, dtype=torch.float32)
    distance_score[near4] = 0.65
    distance_score[near2] = 0.35
    distance_score[near1] = 0.05

    probability = torch.softmax(baseline_logits_low.detach().float(), dim=1)
    confidence, prediction = probability.max(dim=1)
    correct = (prediction == labels).float()

    # Correct, confident and far-from-boundary pixels become strong seeds.
    target = distance_score * confidence * (0.20 + 0.80 * correct)
    target = target.clamp(0.0, 1.0).unsqueeze(1)
    return target, valid.unsqueeze(1)


def soft_seed_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    valid_f = valid.float()
    return (loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)


def anchor_preservation_kl(
    region_logits: torch.Tensor,
    baseline_logits: torch.Tensor,
    masks: torch.Tensor,
    far_interior: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    baseline_prediction = baseline_logits.argmax(dim=1)
    selected = far_interior & (baseline_prediction == masks)
    if not selected.any():
        return region_logits.new_zeros(())
    teacher = torch.softmax(baseline_logits.detach().float(), dim=1)
    student_log = torch.log_softmax(region_logits.float(), dim=1)
    kl_map = F.kl_div(student_log, teacher, reduction="none").sum(dim=1)
    return kl_map[selected].mean()


def class_changing_residual_magnitude(residual: torch.Tensor) -> torch.Tensor:
    centered = residual - residual.mean(dim=1, keepdim=True)
    return centered.abs().mean(dim=1)


@torch.inference_mode()
def evaluate(
    model: SceneSegRABNet,
    loader: DataLoader,
    device: torch.device,
    spec,
    precision: str,
    eval_boundary_width: int,
) -> dict:
    model.eval()
    cms = {
        "baseline": ConfusionMatrix(spec.num_classes, spec.ignore_index),
        "region": ConfusionMatrix(spec.num_classes, spec.ignore_index),
        "final": ConfusionMatrix(spec.num_classes, spec.ignore_index),
    }
    loss_sum = 0.0
    count = 0
    stats = {
        "interior_pixels": 0,
        "boundary_pixels": 0,
        "baseline_interior_wrong": 0,
        "baseline_boundary_wrong": 0,
        "region_interior_wrong": 0,
        "region_boundary_wrong": 0,
        "final_interior_wrong": 0,
        "final_boundary_wrong": 0,
        "seed_sum": 0.0,
        "seed_count": 0,
        "anchor_sum": 0.0,
        "anchor_count": 0,
        "boundary_probability_sum": 0.0,
        "boundary_probability_count": 0,
        "interior_region_residual_sum": 0.0,
        "boundary_region_residual_sum": 0.0,
        "interior_boundary_residual_sum": 0.0,
        "boundary_boundary_residual_sum": 0.0,
    }

    for images, masks, _ in tqdm(loader, desc="validate", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with amp_context(device, precision):
            outputs = model(images, return_aux=True)
            final_logits = outputs["logits"]
            loss = F.cross_entropy(
                final_logits, masks, ignore_index=spec.ignore_index
            )
        baseline_logits = outputs["baseline_logits"]
        region_logits = outputs["region_logits"]
        cms["baseline"].update(baseline_logits, masks)
        cms["region"].update(region_logits, masks)
        cms["final"].update(final_logits, masks)
        loss_sum += float(loss.item()) * images.size(0)
        count += images.size(0)

        _, interior, boundary = region_masks(
            masks, eval_boundary_width, spec.ignore_index
        )
        stats["interior_pixels"] += int(interior.sum().item())
        stats["boundary_pixels"] += int(boundary.sum().item())
        for prefix, logits in (
            ("baseline", baseline_logits),
            ("region", region_logits),
            ("final", final_logits),
        ):
            prediction = logits.argmax(dim=1)
            stats[f"{prefix}_interior_wrong"] += int(
                ((prediction != masks) & interior).sum().item()
            )
            stats[f"{prefix}_boundary_wrong"] += int(
                ((prediction != masks) & boundary).sum().item()
            )

        seed = outputs["seed_probability"]
        anchor = outputs["seed_anchor"]
        boundary_probability = outputs["scalar_boundary_probability"]
        stats["seed_sum"] += float(seed.sum().item())
        stats["seed_count"] += seed.numel()
        stats["anchor_sum"] += float(anchor.sum().item())
        stats["anchor_count"] += anchor.numel()
        stats["boundary_probability_sum"] += float(
            boundary_probability.sum().item()
        )
        stats["boundary_probability_count"] += boundary_probability.numel()

        region_residual = F.interpolate(
            outputs["region_residual_low"],
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        region_magnitude = class_changing_residual_magnitude(region_residual)
        boundary_magnitude = class_changing_residual_magnitude(
            outputs["boundary_residual_full"]
        )
        stats["interior_region_residual_sum"] += float(
            region_magnitude[interior].sum().item()
        )
        stats["boundary_region_residual_sum"] += float(
            region_magnitude[boundary].sum().item()
        )
        stats["interior_boundary_residual_sum"] += float(
            boundary_magnitude[interior].sum().item()
        )
        stats["boundary_boundary_residual_sum"] += float(
            boundary_magnitude[boundary].sum().item()
        )

    metrics = {name: cm.compute(foreground_from=1) for name, cm in cms.items()}
    result = {
        "loss": loss_sum / max(count, 1),
        "pixel_acc": metrics["final"]["pixel_acc"],
        "miou": metrics["final"]["miou"],
        "miou_fg": metrics["final"]["miou_fg"],
        "mean_acc": metrics["final"]["mean_acc"],
        "iou_per_class": metrics["final"]["iou_per_class"],
    }
    for prefix in ("baseline", "region", "final"):
        result[f"{prefix}_pixel_acc"] = metrics[prefix]["pixel_acc"]
        result[f"{prefix}_miou"] = metrics[prefix]["miou"]
        result[f"{prefix}_miou_fg"] = metrics[prefix]["miou_fg"]
        result[f"{prefix}_interior_error"] = (
            stats[f"{prefix}_interior_wrong"] / max(stats["interior_pixels"], 1)
        )
        result[f"{prefix}_boundary_error"] = (
            stats[f"{prefix}_boundary_wrong"] / max(stats["boundary_pixels"], 1)
        )
    result.update({
        "interior_error": result["final_interior_error"],
        "boundary_error": result["final_boundary_error"],
        "region_interior_gain_vs_baseline": (
            result["baseline_interior_error"] - result["region_interior_error"]
        ),
        "region_boundary_change_vs_baseline": (
            result["region_boundary_error"] - result["baseline_boundary_error"]
        ),
        "boundary_gain_vs_region": (
            result["region_boundary_error"] - result["final_boundary_error"]
        ),
        "interior_change_vs_region": (
            result["final_interior_error"] - result["region_interior_error"]
        ),
        "mean_seed_probability": stats["seed_sum"] / max(stats["seed_count"], 1),
        "mean_seed_anchor": stats["anchor_sum"] / max(stats["anchor_count"], 1),
        "mean_boundary_probability": (
            stats["boundary_probability_sum"]
            / max(stats["boundary_probability_count"], 1)
        ),
        "interior_region_residual_l1": (
            stats["interior_region_residual_sum"]
            / max(stats["interior_pixels"], 1)
        ),
        "boundary_region_residual_l1": (
            stats["boundary_region_residual_sum"]
            / max(stats["boundary_pixels"], 1)
        ),
        "interior_boundary_residual_l1": (
            stats["interior_boundary_residual_sum"]
            / max(stats["interior_pixels"], 1)
        ),
        "boundary_boundary_residual_l1": (
            stats["boundary_boundary_residual_sum"]
            / max(stats["boundary_pixels"], 1)
        ),
        "region_scale": float(model.region_scale.item()),
        "boundary_scale": float(model.boundary_scale.item()),
        "propagation_strength": float(
            model.region_branch.propagation_strength.item()
        ),
    })
    return result


def main() -> None:
    args = parse_args()
    configure_cuda()
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = get_task_spec("ade20k6")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_ds = ADE20KDataset(
        args.data_root, "training", "ade20k6",
        SegTransform(args.img_size, train=True), args.max_train,
    )
    val_ds = ADE20KDataset(
        args.data_root, "validation", "ade20k6",
        SegTransform(args.img_size, train=False), args.max_val,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size // 2), shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = SceneSegRABNet(
        num_classes=spec.num_classes,
        pretrained_backbone=False,
        propagation_steps=args.propagation_steps,
        max_region_scale=args.max_region_scale,
        max_boundary_scale=args.max_boundary_scale,
        initial_boundary_scale=args.initial_boundary_scale,
    )
    baseline_metadata = model.load_semantic_checkpoint(
        args.baseline_checkpoint
    )
    model.set_semantic_frozen(not args.train_semantic)
    model.to(device)

    region_parameters = list(model.region_branch.parameters()) + [
        model.region_scale_raw
    ]
    boundary_parameters = list(model.boundary_branch.parameters()) + [
        model.boundary_scale_raw
    ]
    parameter_groups = [
        {
            "params": region_parameters,
            "lr": args.region_lr,
            "initial_lr": args.region_lr,
            "name": "region",
        },
        {
            "params": boundary_parameters,
            "lr": args.boundary_lr,
            "initial_lr": args.boundary_lr,
            "name": "boundary",
        },
    ]
    if args.train_semantic:
        semantic_parameters = list(model.backbone.parameters()) + list(
            model.semantic_head.parameters()
        )
        parameter_groups.append({
            "params": semantic_parameters,
            "lr": args.region_lr * 0.1,
            "initial_lr": args.region_lr * 0.1,
            "name": "semantic",
        })
    optimizer = AdamW(
        parameter_groups, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and args.precision == "fp16"
    )

    start_epoch = 1
    best_metric = -math.inf
    best_interior = math.inf
    best_boundary = math.inf
    bad_epochs = 0
    if args.resume:
        try:
            checkpoint = torch.load(
                args.resume, map_location="cpu", weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", -math.inf))
        best_interior = float(checkpoint.get("best_interior", math.inf))
        best_boundary = float(checkpoint.get("best_boundary", math.inf))

    config = vars(args) | {
        "model": "SceneSeg-RABNet",
        "device": str(device),
        "semantic_frozen": model.semantic_frozen,
        "effective_batch": args.batch_size * args.accum_steps,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "baseline_checkpoint_metadata": baseline_metadata,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    }
    save_json(out_dir / "config.json", config)

    fieldnames = [
        "epoch", "train_loss", "train_final_ce", "train_region_interior",
        "train_seed", "train_affinity", "train_anchor_kl",
        "train_boundary", "train_directional_boundary",
        "train_boundary_ce", "train_boundary_leak",
        "train_interior_boundary_residual", "val_loss", "pixel_acc",
        "miou", "miou_fg", "mean_acc", "interior_error",
        "boundary_error", "baseline_miou_fg", "baseline_interior_error",
        "baseline_boundary_error", "region_miou_fg",
        "region_interior_error", "region_boundary_error",
        "region_interior_gain_vs_baseline", "boundary_gain_vs_region",
        "interior_change_vs_region", "mean_seed_probability",
        "mean_seed_anchor", "mean_boundary_probability",
        "interior_region_residual_l1", "boundary_region_residual_l1",
        "interior_boundary_residual_l1", "boundary_boundary_residual_l1",
        "region_scale", "boundary_scale", "propagation_strength",
        "region_lr", "boundary_lr", "seconds",
    ] + [f"iou_{name}" for name in spec.class_names]
    log_path = out_dir / "log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    if start_epoch == 1:
        initial = evaluate(
            model, val_loader, device, spec, args.precision,
            args.eval_boundary_width,
        )
        print(
            "[INITIAL BASELINE CHECK] "
            f"pixel_acc={initial['pixel_acc']:.4f} "
            f"miou={initial['miou']:.4f} "
            f"miou_fg={initial['miou_fg']:.4f} "
            f"interior_error={initial['interior_error']:.4f} "
            f"boundary_error={initial['boundary_error']:.4f}"
        )
        save_json(out_dir / "initial_baseline_check.json", initial)

    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_updates = args.epochs * updates_per_epoch
    global_update = (start_epoch - 1) * updates_per_epoch

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {key: 0.0 for key in (
            "loss", "final_ce", "region_interior", "seed", "affinity",
            "anchor_kl", "boundary", "directional_boundary", "boundary_ce",
            "boundary_leak", "interior_boundary_residual",
        )}
        totals["count"] = 0
        progress = tqdm(
            train_loader, desc=f"RABNet epoch {epoch}/{args.epochs}"
        )
        for step, (images, masks, _) in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with amp_context(device, args.precision):
                outputs = model(images, return_aux=True)
                final_logits = outputs["logits"]
                region_logits = outputs["region_logits"]
                baseline_logits = outputs["baseline_logits"]
                _, far_interior, _ = region_masks(
                    masks, args.interior_protect_width, spec.ignore_index
                )
                _, _, narrow_boundary = region_masks(
                    masks, args.train_boundary_width, spec.ignore_index
                )

                final_ce = F.cross_entropy(
                    final_logits, masks, ignore_index=spec.ignore_index
                )
                region_interior = hard_interior_cross_entropy(
                    region_logits, masks, far_interior,
                    args.hard_interior_ratio, spec.ignore_index,
                )

                seed_target, seed_valid = soft_seed_target(
                    masks, outputs["baseline_logits_low"], spec.ignore_index
                )
                seed_loss_value = soft_seed_loss(
                    outputs["seed_logits"], seed_target, seed_valid
                )

                affinity_target, _, affinity_pair_valid = (
                    directional_pair_targets(
                        masks, outputs["affinity_logits"].shape[-2:],
                        spec.ignore_index,
                    )
                )
                affinity_loss_value = balanced_binary_loss(
                    outputs["affinity_logits"],
                    affinity_target,
                    affinity_pair_valid,
                )
                anchor_kl = anchor_preservation_kl(
                    region_logits, baseline_logits, masks,
                    far_interior, spec.ignore_index,
                )

                scalar_target, scalar_valid = scalar_boundary_target_at(
                    masks, outputs["scalar_boundary_logits"].shape[-2:],
                    args.train_boundary_width, spec.ignore_index,
                )
                boundary_loss_value = scalar_boundary_loss(
                    outputs["scalar_boundary_logits"],
                    scalar_target, scalar_valid,
                )
                _, directional_boundary_target, boundary_pair_valid = (
                    directional_pair_targets(
                        masks,
                        outputs["directional_barrier_logits"].shape[-2:],
                        spec.ignore_index,
                    )
                )
                directional_boundary_loss = balanced_binary_loss(
                    outputs["directional_barrier_logits"],
                    directional_boundary_target,
                    boundary_pair_valid,
                )
                boundary_ce = masked_cross_entropy(
                    final_logits, masks, narrow_boundary, spec.ignore_index
                )
                non_boundary_low = scalar_valid & (scalar_target < 0.5)
                boundary_leak = (
                    outputs["scalar_boundary_probability"][non_boundary_low].mean()
                    if non_boundary_low.any()
                    else final_logits.new_zeros(())
                )
                boundary_residual_magnitude = class_changing_residual_magnitude(
                    outputs["boundary_residual_full"]
                )
                interior_boundary_residual = (
                    boundary_residual_magnitude[far_interior].mean()
                    if far_interior.any()
                    else final_logits.new_zeros(())
                )

                loss = (
                    final_ce
                    + args.lambda_region_interior * region_interior
                    + args.lambda_seed * seed_loss_value
                    + args.lambda_affinity * affinity_loss_value
                    + args.lambda_anchor_kl * anchor_kl
                    + args.lambda_boundary * boundary_loss_value
                    + args.lambda_directional_boundary * directional_boundary_loss
                    + args.lambda_boundary_ce * boundary_ce
                    + args.lambda_boundary_leak * boundary_leak
                    + args.lambda_interior_boundary_residual
                    * interior_boundary_residual
                )
                scaled_loss = loss / args.accum_steps

            scaler.scale(scaled_loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1
                factor = poly_factor(global_update, total_updates)
                for group in optimizer.param_groups:
                    group["lr"] = group["initial_lr"] * factor

            batch_count = images.size(0)
            values = {
                "loss": loss, "final_ce": final_ce,
                "region_interior": region_interior, "seed": seed_loss_value,
                "affinity": affinity_loss_value, "anchor_kl": anchor_kl,
                "boundary": boundary_loss_value,
                "directional_boundary": directional_boundary_loss,
                "boundary_ce": boundary_ce, "boundary_leak": boundary_leak,
                "interior_boundary_residual": interior_boundary_residual,
            }
            for key, value in values.items():
                totals[key] += float(value.item()) * batch_count
            totals["count"] += batch_count
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                reg=f"{region_interior.item():.3f}",
                aff=f"{affinity_loss_value.item():.3f}",
                bnd=f"{boundary_ce.item():.3f}",
                rs=f"{model.region_scale.item():.3f}",
                bs=f"{model.boundary_scale.item():.3f}",
            )

        validation = evaluate(
            model, val_loader, device, spec, args.precision,
            args.eval_boundary_width,
        )
        primary = validation["miou_fg"]
        sample_count = max(totals["count"], 1)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / sample_count,
            "train_final_ce": totals["final_ce"] / sample_count,
            "train_region_interior": totals["region_interior"] / sample_count,
            "train_seed": totals["seed"] / sample_count,
            "train_affinity": totals["affinity"] / sample_count,
            "train_anchor_kl": totals["anchor_kl"] / sample_count,
            "train_boundary": totals["boundary"] / sample_count,
            "train_directional_boundary": (
                totals["directional_boundary"] / sample_count
            ),
            "train_boundary_ce": totals["boundary_ce"] / sample_count,
            "train_boundary_leak": totals["boundary_leak"] / sample_count,
            "train_interior_boundary_residual": (
                totals["interior_boundary_residual"] / sample_count
            ),
            "val_loss": validation["loss"],
            "pixel_acc": validation["pixel_acc"],
            "miou": validation["miou"],
            "miou_fg": validation["miou_fg"],
            "mean_acc": validation["mean_acc"],
            "interior_error": validation["interior_error"],
            "boundary_error": validation["boundary_error"],
            "baseline_miou_fg": validation["baseline_miou_fg"],
            "baseline_interior_error": validation["baseline_interior_error"],
            "baseline_boundary_error": validation["baseline_boundary_error"],
            "region_miou_fg": validation["region_miou_fg"],
            "region_interior_error": validation["region_interior_error"],
            "region_boundary_error": validation["region_boundary_error"],
            "region_interior_gain_vs_baseline": validation[
                "region_interior_gain_vs_baseline"
            ],
            "boundary_gain_vs_region": validation["boundary_gain_vs_region"],
            "interior_change_vs_region": validation[
                "interior_change_vs_region"
            ],
            "mean_seed_probability": validation["mean_seed_probability"],
            "mean_seed_anchor": validation["mean_seed_anchor"],
            "mean_boundary_probability": validation[
                "mean_boundary_probability"
            ],
            "interior_region_residual_l1": validation[
                "interior_region_residual_l1"
            ],
            "boundary_region_residual_l1": validation[
                "boundary_region_residual_l1"
            ],
            "interior_boundary_residual_l1": validation[
                "interior_boundary_residual_l1"
            ],
            "boundary_boundary_residual_l1": validation[
                "boundary_boundary_residual_l1"
            ],
            "region_scale": validation["region_scale"],
            "boundary_scale": validation["boundary_scale"],
            "propagation_strength": validation["propagation_strength"],
            "region_lr": optimizer.param_groups[0]["lr"],
            "boundary_lr": optimizer.param_groups[1]["lr"],
            "seconds": time.time() - started,
        }
        row.update({
            f"iou_{name}": value
            for name, value in zip(
                spec.class_names, validation["iou_per_class"]
            )
        })
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(
            f"[VAL] epoch={epoch} "
            f"pixel_acc={validation['pixel_acc']:.4f} "
            f"miou={validation['miou']:.4f} "
            f"miou_fg={validation['miou_fg']:.4f} "
            f"interior={validation['interior_error']:.4f} "
            f"boundary={validation['boundary_error']:.4f} | "
            f"region_interior={validation['region_interior_error']:.4f} "
            f"region_gain={validation['region_interior_gain_vs_baseline']:+.4f} "
            f"boundary_gain={validation['boundary_gain_vs_region']:+.4f} "
            f"interior_leak={validation['interior_change_vs_region']:+.4f} "
            f"rs={validation['region_scale']:.3f} "
            f"bs={validation['boundary_scale']:.3f}"
        )

        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "best_metric": max(best_metric, primary),
            "best_interior": min(best_interior, validation["interior_error"]),
            "best_boundary": min(best_boundary, validation["boundary_error"]),
            "args": vars(args), "class_names": spec.class_names,
            "baseline_checkpoint_metadata": baseline_metadata,
        }
        atomic_torch_save(checkpoint, out_dir / "last.pt")

        if primary > best_metric:
            best_metric = primary
            bad_epochs = 0
            atomic_torch_save(checkpoint, out_dir / "best.pt")
            save_json(out_dir / "best_metrics.json", row | {
                "model": "SceneSeg-RABNet",
                "checkpoint": str(out_dir / "best.pt"),
            })
            print(f"[BEST] {primary:.4f} -> {out_dir / 'best.pt'}")
        else:
            bad_epochs += 1

        if validation["interior_error"] < best_interior:
            best_interior = validation["interior_error"]
            atomic_torch_save(checkpoint, out_dir / "best_interior.pt")
            save_json(out_dir / "best_interior_metrics.json", row)
        if validation["boundary_error"] < best_boundary:
            best_boundary = validation["boundary_error"]
            atomic_torch_save(checkpoint, out_dir / "best_boundary.pt")
            save_json(out_dir / "best_boundary_metrics.json", row)

        if args.early_stop > 0 and bad_epochs >= args.early_stop:
            print(f"[EARLY STOP] no mIoU-fg improvement for {bad_epochs} epochs")
            break


if __name__ == "__main__":
    main()
