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
from src.sceneseg_rbdnet import SceneSegRBDNet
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
            "Train SceneSeg-RBDNet: asymmetric region branch + boundary branch."
        )
    )
    p.add_argument("--data_root", required=True)
    p.add_argument("--baseline_checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum_steps", type=int, default=6)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--region_lr", type=float, default=2e-4)
    p.add_argument("--boundary_lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--early_stop", type=int, default=20)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
    )

    p.add_argument("--train_boundary_width", type=int, default=4)
    p.add_argument("--eval_boundary_width", type=int, default=5)
    p.add_argument("--interior_protect_width", type=int, default=8)
    p.add_argument("--hard_interior_ratio", type=float, default=0.30)

    p.add_argument("--lambda_region_interior", type=float, default=0.35)
    p.add_argument("--lambda_region_consistency", type=float, default=0.05)
    p.add_argument("--lambda_boundary", type=float, default=0.30)
    p.add_argument("--lambda_boundary_ce", type=float, default=0.40)
    p.add_argument("--lambda_boundary_leak", type=float, default=0.05)
    p.add_argument("--lambda_interior_residual", type=float, default=0.05)

    p.add_argument("--initial_region_scale", type=float, default=0.05)
    p.add_argument("--initial_boundary_scale", type=float, default=0.10)
    p.add_argument(
        "--train_semantic",
        action="store_true",
        help=(
            "Fine-tune the DeepLabV3 baseline. Omit for the clean final "
            "experiment; only the two new branches are trained."
        ),
    )
    p.add_argument("--resume", default="")
    return p.parse_args()


def amp_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type=device.type,
        enabled=enabled,
        dtype=dtype,
    )


def poly_factor(step: int, total_steps: int, power: float = 0.9) -> float:
    return max(0.0, 1.0 - step / max(total_steps, 1)) ** power


def one_pixel_boundary(
    mask: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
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
        ).squeeze(1)
        > 0
    )


def region_masks(
    masks: torch.Tensor,
    boundary_width: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = masks != ignore_index
    boundary = (
        dilate_boundary(
            one_pixel_boundary(masks, ignore_index),
            boundary_width,
        )
        & valid
    )
    interior = valid & (~boundary)
    return valid, interior, boundary


def boundary_target_at(
    masks: torch.Tensor,
    output_size: tuple[int, int],
    width: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid, _, boundary = region_masks(masks, width, ignore_index)
    target = F.interpolate(
        boundary.float().unsqueeze(1),
        size=output_size,
        mode="nearest",
    )
    valid_low = (
        F.interpolate(
            valid.float().unsqueeze(1),
            size=output_size,
            mode="nearest",
        )
        > 0.5
    )
    return target, valid_low


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == values.ndim - 1:
        mask = mask.unsqueeze(1)
    if not mask.any():
        return values.new_zeros(())
    return values[mask.expand_as(values)].mean()


def masked_cross_entropy(
    logits: torch.Tensor,
    masks: torch.Tensor,
    selected: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    loss_map = F.cross_entropy(
        logits,
        masks,
        ignore_index=ignore_index,
        reduction="none",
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
        logits,
        masks,
        ignore_index=ignore_index,
        reduction="none",
    )
    values = loss_map[interior]
    if values.numel() == 0:
        return loss_map.new_zeros(())

    ratio = float(min(max(ratio, 0.01), 1.0))
    k = max(1, int(math.ceil(values.numel() * ratio)))
    hard_values = torch.topk(values, k=k, sorted=False).values
    return 0.5 * values.mean() + 0.5 * hard_values.mean()


def same_class_region_consistency(
    logits: torch.Tensor,
    masks: torch.Tensor,
    interior: torch.Tensor,
) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), dim=1)
    losses: list[torch.Tensor] = []

    horizontal = (
        interior[:, :, 1:]
        & interior[:, :, :-1]
        & (masks[:, :, 1:] == masks[:, :, :-1])
    )
    if horizontal.any():
        difference = (
            probabilities[:, :, :, 1:]
            - probabilities[:, :, :, :-1]
        ).abs().mean(dim=1)
        losses.append(difference[horizontal].mean())

    vertical = (
        interior[:, 1:, :]
        & interior[:, :-1, :]
        & (masks[:, 1:, :] == masks[:, :-1, :])
    )
    if vertical.any():
        difference = (
            probabilities[:, :, 1:, :]
            - probabilities[:, :, :-1, :]
        ).abs().mean(dim=1)
        losses.append(difference[vertical].mean())

    if not losses:
        return logits.new_zeros(())
    return torch.stack(losses).mean()


def boundary_supervision_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid_float = valid.float()
    positives = (target * valid_float).sum()
    negatives = ((1.0 - target) * valid_float).sum()
    pos_weight = (
        negatives / positives.clamp_min(1.0)
    ).clamp(1.0, 20.0)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
        pos_weight=pos_weight,
    )
    bce = (
        (bce * valid_float).sum()
        / valid_float.sum().clamp_min(1.0)
    )

    probability = torch.sigmoid(logits) * valid_float
    target_valid = target * valid_float
    intersection = (probability * target_valid).sum()
    dice = 1.0 - (
        (2.0 * intersection + 1.0)
        / (probability.sum() + target_valid.sum() + 1.0)
    )
    return 0.5 * bce + 0.5 * dice


def boundary_leakage_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    non_boundary = valid & (target < 0.5)
    if not non_boundary.any():
        return probability.new_zeros(())
    return probability[non_boundary].mean()


def class_changing_residual_magnitude(
    residual: torch.Tensor,
) -> torch.Tensor:
    centered = residual - residual.mean(dim=1, keepdim=True)
    return centered.abs().mean(dim=1, keepdim=True)


def interior_residual_loss(
    residual_full: torch.Tensor,
    interior: torch.Tensor,
) -> torch.Tensor:
    magnitude = class_changing_residual_magnitude(residual_full).squeeze(1)
    if not interior.any():
        return magnitude.new_zeros(())
    return magnitude[interior].mean()


@torch.inference_mode()
def evaluate(
    model: SceneSegRBDNet,
    loader: DataLoader,
    device: torch.device,
    spec,
    precision: str,
    eval_boundary_width: int,
) -> dict:
    model.eval()
    final_cm = ConfusionMatrix(spec.num_classes, spec.ignore_index)
    region_cm = ConfusionMatrix(spec.num_classes, spec.ignore_index)

    loss_sum = 0.0
    count = 0

    stats = {
        "final_interior_pixels": 0,
        "final_interior_wrong": 0,
        "final_boundary_pixels": 0,
        "final_boundary_wrong": 0,
        "region_interior_wrong": 0,
        "region_boundary_wrong": 0,
        "boundary_probability_sum": 0.0,
        "boundary_probability_count": 0,
        "interior_boundary_residual_sum": 0.0,
        "boundary_boundary_residual_sum": 0.0,
        "interior_region_delta_sum": 0.0,
        "boundary_region_delta_sum": 0.0,
    }

    for images, masks, _ in tqdm(loader, desc="validate", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with amp_context(device, precision):
            outputs = model(images, return_aux=True)
            final_logits = outputs["logits"]
            region_logits = outputs["region_logits"]
            loss = F.cross_entropy(
                final_logits,
                masks,
                ignore_index=spec.ignore_index,
            )

        final_cm.update(final_logits, masks)
        region_cm.update(region_logits, masks)
        loss_sum += float(loss.item()) * images.size(0)
        count += images.size(0)

        valid, interior, boundary = region_masks(
            masks,
            eval_boundary_width,
            spec.ignore_index,
        )
        final_prediction = final_logits.argmax(dim=1)
        region_prediction = region_logits.argmax(dim=1)

        stats["final_interior_pixels"] += int(interior.sum().item())
        stats["final_boundary_pixels"] += int(boundary.sum().item())
        stats["final_interior_wrong"] += int(
            ((final_prediction != masks) & interior).sum().item()
        )
        stats["final_boundary_wrong"] += int(
            ((final_prediction != masks) & boundary).sum().item()
        )
        stats["region_interior_wrong"] += int(
            ((region_prediction != masks) & interior).sum().item()
        )
        stats["region_boundary_wrong"] += int(
            ((region_prediction != masks) & boundary).sum().item()
        )

        probability = outputs["boundary_probability"]
        stats["boundary_probability_sum"] += float(probability.sum().item())
        stats["boundary_probability_count"] += probability.numel()

        boundary_magnitude = class_changing_residual_magnitude(
            outputs["boundary_residual_full"]
        ).squeeze(1)
        region_delta_full = F.interpolate(
            outputs["region_scale"] * outputs["region_delta"],
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        region_magnitude = class_changing_residual_magnitude(
            region_delta_full
        ).squeeze(1)

        stats["interior_boundary_residual_sum"] += float(
            boundary_magnitude[interior].sum().item()
        )
        stats["boundary_boundary_residual_sum"] += float(
            boundary_magnitude[boundary].sum().item()
        )
        stats["interior_region_delta_sum"] += float(
            region_magnitude[interior].sum().item()
        )
        stats["boundary_region_delta_sum"] += float(
            region_magnitude[boundary].sum().item()
        )

    final_metrics = final_cm.compute(foreground_from=1)
    region_metrics = region_cm.compute(foreground_from=1)
    interior_pixels = max(stats["final_interior_pixels"], 1)
    boundary_pixels = max(stats["final_boundary_pixels"], 1)

    final_metrics.update(
        {
            "loss": loss_sum / max(count, 1),
            "interior_error": stats["final_interior_wrong"] / interior_pixels,
            "boundary_error": stats["final_boundary_wrong"] / boundary_pixels,
            "region_pixel_acc": region_metrics["pixel_acc"],
            "region_miou": region_metrics["miou"],
            "region_miou_fg": region_metrics["miou_fg"],
            "region_mean_acc": region_metrics["mean_acc"],
            "region_iou_per_class": region_metrics["iou_per_class"],
            "region_interior_error": (
                stats["region_interior_wrong"] / interior_pixels
            ),
            "region_boundary_error": (
                stats["region_boundary_wrong"] / boundary_pixels
            ),
            "boundary_gain_vs_region": (
                stats["region_boundary_wrong"]
                - stats["final_boundary_wrong"]
            )
            / boundary_pixels,
            "interior_change_vs_region": (
                stats["final_interior_wrong"]
                - stats["region_interior_wrong"]
            )
            / interior_pixels,
            "mean_boundary_probability": (
                stats["boundary_probability_sum"]
                / max(stats["boundary_probability_count"], 1)
            ),
            "interior_boundary_residual_l1": (
                stats["interior_boundary_residual_sum"] / interior_pixels
            ),
            "boundary_boundary_residual_l1": (
                stats["boundary_boundary_residual_sum"] / boundary_pixels
            ),
            "interior_region_delta_l1": (
                stats["interior_region_delta_sum"] / interior_pixels
            ),
            "boundary_region_delta_l1": (
                stats["boundary_region_delta_sum"] / boundary_pixels
            ),
            "region_scale": float(model.region_scale.item()),
            "boundary_scale": float(model.boundary_scale.item()),
            "interior_pixels": stats["final_interior_pixels"],
            "boundary_pixels": stats["final_boundary_pixels"],
        }
    )
    return final_metrics


def main() -> None:
    args = parse_args()
    configure_cuda()
    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_task_spec("ade20k6")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("Visible CUDA device count:", torch.cuda.device_count())
        print("Using logical device:", device)
        print("GPU name:", torch.cuda.get_device_name(device))

    train_ds = ADE20KDataset(
        args.data_root,
        "training",
        "ade20k6",
        SegTransform(args.img_size, train=True),
        args.max_train,
    )
    val_ds = ADE20KDataset(
        args.data_root,
        "validation",
        "ade20k6",
        SegTransform(args.img_size, train=False),
        args.max_val,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size // 2),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = SceneSegRBDNet(
        num_classes=spec.num_classes,
        pretrained_backbone=False,
        initial_region_scale=args.initial_region_scale,
        initial_boundary_scale=args.initial_boundary_scale,
    )
    baseline_metadata = model.load_semantic_checkpoint(
        args.baseline_checkpoint
    )
    model.set_semantic_frozen(not args.train_semantic)
    model.to(device)

    region_parameters = list(model.region_adapter.parameters())
    region_parameters += list(model.region_delta_head.parameters())
    region_parameters += [model.region_scale_logit]

    boundary_parameters = list(model.boundary_stream.parameters())
    boundary_parameters += [model.boundary_scale_logit]

    parameter_groups = [
        {
            "params": region_parameters,
            "lr": args.region_lr,
            "initial_lr": args.region_lr,
            "name": "region_branch",
        },
        {
            "params": boundary_parameters,
            "lr": args.boundary_lr,
            "initial_lr": args.boundary_lr,
            "name": "boundary_branch",
        },
    ]
    if args.train_semantic:
        semantic_parameters = [
            p
            for module in (model.backbone, model.semantic_head)
            for p in module.parameters()
            if p.requires_grad
        ]
        parameter_groups.append(
            {
                "params": semantic_parameters,
                "lr": args.region_lr * 0.1,
                "initial_lr": args.region_lr * 0.1,
                "name": "semantic_baseline",
            }
        )

    optimizer = AdamW(
        parameter_groups,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and args.precision == "fp16"),
    )

    start_epoch = 1
    best_metric = -math.inf
    best_interior = math.inf
    best_boundary = math.inf
    bad_epochs = 0

    if args.resume:
        try:
            checkpoint = torch.load(
                args.resume,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", -math.inf))
        best_interior = float(checkpoint.get("best_interior", math.inf))
        best_boundary = float(checkpoint.get("best_boundary", math.inf))
        bad_epochs = int(checkpoint.get("bad_epochs", 0))

    config = vars(args) | {
        "model": "SceneSeg-RBDNet",
        "architecture": (
            "asymmetric region-context branch + shallow boundary-detail branch"
        ),
        "fusion": (
            "final = region_logits + boundary_scale * p_boundary * residual"
        ),
        "device": str(device),
        "effective_batch": args.batch_size * args.accum_steps,
        "semantic_frozen": model.semantic_frozen,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "baseline_checkpoint_metadata": baseline_metadata,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    save_json(out_dir / "config.json", config)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_final_ce",
        "train_region_interior",
        "train_region_consistency",
        "train_boundary_loss",
        "train_boundary_ce",
        "train_boundary_leak",
        "train_interior_residual",
        "val_loss",
        "pixel_acc",
        "miou",
        "miou_fg",
        "mean_acc",
        "interior_error",
        "boundary_error",
        "region_pixel_acc",
        "region_miou",
        "region_miou_fg",
        "region_interior_error",
        "region_boundary_error",
        "boundary_gain_vs_region",
        "interior_change_vs_region",
        "mean_boundary_probability",
        "interior_boundary_residual_l1",
        "boundary_boundary_residual_l1",
        "interior_region_delta_l1",
        "boundary_region_delta_l1",
        "region_scale",
        "boundary_scale",
        "region_lr",
        "boundary_lr",
        "seconds",
    ] + [f"iou_{name}" for name in spec.class_names]

    log_path = out_dir / "log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    if start_epoch == 1:
        initial_val = evaluate(
            model,
            val_loader,
            device,
            spec,
            args.precision,
            args.eval_boundary_width,
        )
        print(
            "[INITIAL BASELINE CHECK] "
            f"pixel_acc={initial_val['pixel_acc']:.4f} "
            f"miou={initial_val['miou']:.4f} "
            f"miou_fg={initial_val['miou_fg']:.4f} "
            f"interior_error={initial_val['interior_error']:.4f} "
            f"boundary_error={initial_val['boundary_error']:.4f}"
        )
        save_json(out_dir / "initial_baseline_check.json", initial_val)

    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_updates = args.epochs * updates_per_epoch
    global_update = (start_epoch - 1) * updates_per_epoch

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        totals = {
            "loss": 0.0,
            "final_ce": 0.0,
            "region_interior": 0.0,
            "region_consistency": 0.0,
            "boundary": 0.0,
            "boundary_ce": 0.0,
            "boundary_leak": 0.0,
            "interior_residual": 0.0,
            "count": 0,
        }

        progress = tqdm(
            train_loader,
            desc=f"SceneSeg-RBDNet epoch {epoch}/{args.epochs}",
        )

        for step, (images, masks, _) in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with amp_context(device, args.precision):
                outputs = model(images, return_aux=True)
                final_logits = outputs["logits"]
                region_logits = outputs["region_logits"]

                valid, far_interior, train_boundary = region_masks(
                    masks,
                    args.interior_protect_width,
                    spec.ignore_index,
                )
                _, _, narrow_boundary = region_masks(
                    masks,
                    args.train_boundary_width,
                    spec.ignore_index,
                )

                final_ce = F.cross_entropy(
                    final_logits,
                    masks,
                    ignore_index=spec.ignore_index,
                )
                region_interior = hard_interior_cross_entropy(
                    region_logits,
                    masks,
                    far_interior,
                    args.hard_interior_ratio,
                    spec.ignore_index,
                )
                region_consistency = same_class_region_consistency(
                    region_logits,
                    masks,
                    far_interior,
                )

                boundary_target, valid_low = boundary_target_at(
                    masks,
                    outputs["boundary_logits"].shape[-2:],
                    args.train_boundary_width,
                    spec.ignore_index,
                )
                boundary_loss_value = boundary_supervision_loss(
                    outputs["boundary_logits"],
                    boundary_target,
                    valid_low,
                )
                boundary_ce = masked_cross_entropy(
                    final_logits,
                    masks,
                    narrow_boundary,
                    spec.ignore_index,
                )
                boundary_leak = boundary_leakage_loss(
                    outputs["boundary_probability"],
                    boundary_target,
                    valid_low,
                )
                interior_residual = interior_residual_loss(
                    outputs["boundary_residual_full"],
                    far_interior,
                )

                loss = (
                    final_ce
                    + args.lambda_region_interior * region_interior
                    + args.lambda_region_consistency * region_consistency
                    + args.lambda_boundary * boundary_loss_value
                    + args.lambda_boundary_ce * boundary_ce
                    + args.lambda_boundary_leak * boundary_leak
                    + args.lambda_interior_residual * interior_residual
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
            totals["loss"] += float(loss.item()) * batch_count
            totals["final_ce"] += float(final_ce.item()) * batch_count
            totals["region_interior"] += float(region_interior.item()) * batch_count
            totals["region_consistency"] += (
                float(region_consistency.item()) * batch_count
            )
            totals["boundary"] += float(boundary_loss_value.item()) * batch_count
            totals["boundary_ce"] += float(boundary_ce.item()) * batch_count
            totals["boundary_leak"] += float(boundary_leak.item()) * batch_count
            totals["interior_residual"] += (
                float(interior_residual.item()) * batch_count
            )
            totals["count"] += batch_count

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                reg=f"{region_interior.item():.4f}",
                bnd=f"{boundary_ce.item():.4f}",
                rs=f"{model.region_scale.item():.3f}",
                bs=f"{model.boundary_scale.item():.3f}",
            )

        validation = evaluate(
            model,
            val_loader,
            device,
            spec,
            args.precision,
            args.eval_boundary_width,
        )
        primary = validation["miou_fg"]
        sample_count = max(totals["count"], 1)

        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / sample_count,
            "train_final_ce": totals["final_ce"] / sample_count,
            "train_region_interior": totals["region_interior"] / sample_count,
            "train_region_consistency": (
                totals["region_consistency"] / sample_count
            ),
            "train_boundary_loss": totals["boundary"] / sample_count,
            "train_boundary_ce": totals["boundary_ce"] / sample_count,
            "train_boundary_leak": totals["boundary_leak"] / sample_count,
            "train_interior_residual": (
                totals["interior_residual"] / sample_count
            ),
            "val_loss": validation["loss"],
            "pixel_acc": validation["pixel_acc"],
            "miou": validation["miou"],
            "miou_fg": validation["miou_fg"],
            "mean_acc": validation["mean_acc"],
            "interior_error": validation["interior_error"],
            "boundary_error": validation["boundary_error"],
            "region_pixel_acc": validation["region_pixel_acc"],
            "region_miou": validation["region_miou"],
            "region_miou_fg": validation["region_miou_fg"],
            "region_interior_error": validation["region_interior_error"],
            "region_boundary_error": validation["region_boundary_error"],
            "boundary_gain_vs_region": validation["boundary_gain_vs_region"],
            "interior_change_vs_region": validation[
                "interior_change_vs_region"
            ],
            "mean_boundary_probability": validation[
                "mean_boundary_probability"
            ],
            "interior_boundary_residual_l1": validation[
                "interior_boundary_residual_l1"
            ],
            "boundary_boundary_residual_l1": validation[
                "boundary_boundary_residual_l1"
            ],
            "interior_region_delta_l1": validation[
                "interior_region_delta_l1"
            ],
            "boundary_region_delta_l1": validation[
                "boundary_region_delta_l1"
            ],
            "region_scale": validation["region_scale"],
            "boundary_scale": validation["boundary_scale"],
            "region_lr": optimizer.param_groups[0]["lr"],
            "boundary_lr": optimizer.param_groups[1]["lr"],
            "seconds": time.time() - started,
        }
        row.update(
            {
                f"iou_{name}": value
                for name, value in zip(
                    spec.class_names,
                    validation["iou_per_class"],
                )
            }
        )

        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(
            f"[VAL] epoch={epoch} "
            f"pixel_acc={validation['pixel_acc']:.4f} "
            f"miou={validation['miou']:.4f} "
            f"miou_fg={validation['miou_fg']:.4f} "
            f"interior_error={validation['interior_error']:.4f} "
            f"boundary_error={validation['boundary_error']:.4f} | "
            f"region_miou_fg={validation['region_miou_fg']:.4f} "
            f"region_interior={validation['region_interior_error']:.4f} "
            f"region_boundary={validation['region_boundary_error']:.4f} | "
            f"boundary_gain={validation['boundary_gain_vs_region']:+.4f} "
            f"interior_change={validation['interior_change_vs_region']:+.4f} "
            f"region_scale={validation['region_scale']:.3f} "
            f"boundary_scale={validation['boundary_scale']:.3f}"
        )

        is_best_miou = primary > best_metric
        is_best_interior = validation["interior_error"] < best_interior
        is_best_boundary = validation["boundary_error"] < best_boundary

        if is_best_miou:
            best_metric = primary
            bad_epochs = 0
        else:
            bad_epochs += 1
        if is_best_interior:
            best_interior = validation["interior_error"]
        if is_best_boundary:
            best_boundary = validation["boundary_error"]

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "best_interior": best_interior,
            "best_boundary": best_boundary,
            "bad_epochs": bad_epochs,
            "args": vars(args),
            "class_names": spec.class_names,
            "baseline_checkpoint_metadata": baseline_metadata,
        }
        atomic_torch_save(checkpoint, out_dir / "last.pt")

        if is_best_interior:
            atomic_torch_save(checkpoint, out_dir / "best_interior.pt")
            save_json(out_dir / "best_interior_metrics.json", row)

        if is_best_boundary:
            atomic_torch_save(checkpoint, out_dir / "best_boundary.pt")
            save_json(out_dir / "best_boundary_metrics.json", row)

        if is_best_miou:
            atomic_torch_save(checkpoint, out_dir / "best.pt")
            save_json(
                out_dir / "best_metrics.json",
                row
                | {
                    "model": "SceneSeg-RBDNet",
                    "checkpoint": str(out_dir / "best.pt"),
                    "semantic_frozen": model.semantic_frozen,
                },
            )
            print(f"[BEST] {primary:.4f} -> {out_dir / 'best.pt'}")

        if (
            not is_best_miou
            and args.early_stop > 0
            and bad_epochs >= args.early_stop
        ):
            print(
                "[EARLY STOP] no mIoU-fg improvement for "
                f"{bad_epochs} epochs"
            )
            break


if __name__ == "__main__":
    main()
