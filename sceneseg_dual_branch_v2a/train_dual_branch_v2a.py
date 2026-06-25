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
from src.scenesegnet_dual_v2a import DualBranchSceneSegNetV2A
from src.transforms import SegTransform
from src.utils import atomic_torch_save, configure_cuda, save_json, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--baseline_checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum_steps", type=int, default=6)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--early_stop", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--train_boundary_width", type=int, default=4)
    p.add_argument("--eval_boundary_width", type=int, default=5)
    p.add_argument("--lambda_boundary", type=float, default=0.30)
    p.add_argument("--lambda_leak", type=float, default=0.05)
    p.add_argument("--lambda_coarse", type=float, default=0.20)
    p.add_argument("--initial_residual_scale", type=float, default=0.10)
    p.add_argument(
        "--gate_power",
        type=float,
        default=2.0,
        help="Exponent applied to boundary probability before residual fusion.",
    )
    p.add_argument(
        "--train_semantic",
        action="store_true",
        help="Fine-tune the semantic branch. The first experiment should omit this flag.",
    )
    p.add_argument("--resume", default="")
    return p.parse_args()


def poly_lr(base_lr: float, step: int, total_steps: int, power: float = 0.9) -> float:
    return base_lr * max(0.0, 1.0 - step / max(total_steps, 1)) ** power


def amp_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, enabled=enabled, dtype=dtype)


def one_pixel_boundary(mask: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Return a one-pixel multiclass boundary map, shape [B,H,W]."""
    valid = mask != ignore_index
    boundary = torch.zeros_like(mask, dtype=torch.bool)

    different = (mask[:, 1:, :] != mask[:, :-1, :])
    pair_valid = valid[:, 1:, :] & valid[:, :-1, :]
    different &= pair_valid
    boundary[:, 1:, :] |= different
    boundary[:, :-1, :] |= different

    different = (mask[:, :, 1:] != mask[:, :, :-1])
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


def boundary_target_at(
    masks: torch.Tensor,
    output_size: tuple[int, int],
    width: int,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    boundary = dilate_boundary(one_pixel_boundary(masks, ignore_index), width)
    valid = masks != ignore_index
    target = F.interpolate(
        boundary.float().unsqueeze(1),
        size=output_size,
        mode="nearest",
    )
    valid_low = F.interpolate(
        valid.float().unsqueeze(1),
        size=output_size,
        mode="nearest",
    ) > 0.5
    return target, valid_low


def boundary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid_float = valid.float()
    positives = (target * valid_float).sum()
    negatives = ((1.0 - target) * valid_float).sum()
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
        pos_weight=pos_weight,
    )
    bce = (bce * valid_float).sum() / valid_float.sum().clamp_min(1.0)

    probability = torch.sigmoid(logits) * valid_float
    target_valid = target * valid_float
    intersection = (probability * target_valid).sum()
    dice = 1.0 - (
        2.0 * intersection + 1.0
    ) / (
        probability.sum() + target_valid.sum() + 1.0
    )
    return 0.5 * bce + 0.5 * dice


def leakage_loss(
    boundary_probability: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    interior = valid & (target < 0.5)
    if not interior.any():
        return boundary_probability.new_zeros(())
    return boundary_probability[interior].mean()


@torch.inference_mode()
def evaluate(model, loader, device, spec, precision, eval_boundary_width: int):
    model.eval()
    cm = ConfusionMatrix(spec.num_classes, spec.ignore_index)
    loss_sum = 0.0
    count = 0
    interior_pixels = 0
    interior_wrong = 0
    boundary_pixels = 0
    boundary_wrong = 0
    boundary_probability_sum = 0.0
    boundary_probability_count = 0
    effective_gate_sum = 0.0
    effective_gate_count = 0

    for images, masks, _ in tqdm(loader, desc="validate", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with amp_context(device, precision):
            outputs = model(images, return_aux=True)
            logits = outputs["logits"]
            loss = F.cross_entropy(
                logits, masks, ignore_index=spec.ignore_index
            )

        cm.update(logits, masks)
        loss_sum += float(loss.item()) * images.size(0)
        count += images.size(0)

        prediction = logits.argmax(dim=1)
        valid = masks != spec.ignore_index
        boundary = dilate_boundary(
            one_pixel_boundary(masks, spec.ignore_index),
            eval_boundary_width,
        ) & valid
        interior = valid & (~boundary)
        wrong = prediction != masks

        interior_pixels += int(interior.sum().item())
        interior_wrong += int((wrong & interior).sum().item())
        boundary_pixels += int(boundary.sum().item())
        boundary_wrong += int((wrong & boundary).sum().item())

        probability = outputs["boundary_probability"]
        boundary_probability_sum += float(probability.sum().item())
        boundary_probability_count += probability.numel()
        effective_gate = outputs["effective_gate"]
        effective_gate_sum += float(effective_gate.sum().item())
        effective_gate_count += effective_gate.numel()

    metrics = cm.compute(foreground_from=1)
    metrics.update(
        {
            "loss": loss_sum / max(count, 1),
            "interior_error": interior_wrong / max(interior_pixels, 1),
            "boundary_error": boundary_wrong / max(boundary_pixels, 1),
            "interior_pixels": interior_pixels,
            "boundary_pixels": boundary_pixels,
            "mean_boundary_probability": (
                boundary_probability_sum / max(boundary_probability_count, 1)
            ),
            "mean_effective_gate": (
                effective_gate_sum / max(effective_gate_count, 1)
            ),
            "residual_scale": float(model.residual_scale.item()),
        }
    )
    return metrics


def main():
    args = parse_args()
    configure_cuda()
    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = get_task_spec("ade20k6")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

    model = DualBranchSceneSegNetV2A(
        num_classes=spec.num_classes,
        pretrained_backbone=False,
        initial_residual_scale=args.initial_residual_scale,
        gate_power=args.gate_power,
    )
    baseline_metadata = model.load_semantic_checkpoint(
        args.baseline_checkpoint
    )
    model.set_semantic_frozen(not args.train_semantic)
    model.to(device)

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and args.precision == "fp16",
    )

    start_epoch = 1
    best_metric = -math.inf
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

    config = vars(args) | {
        "model": "dual_branch_scenesegnet_v2a_square_gate",
        "device": str(device),
        "effective_batch": args.batch_size * args.accum_steps,
        "semantic_frozen": model.semantic_frozen,
        "trainable_parameters": sum(p.numel() for p in trainable_parameters),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "baseline_checkpoint_metadata": baseline_metadata,
    }
    save_json(out_dir / "config.json", config)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_final_ce",
        "train_boundary_loss",
        "train_leak_loss",
        "train_coarse_ce",
        "val_loss",
        "pixel_acc",
        "miou",
        "miou_fg",
        "mean_acc",
        "interior_error",
        "boundary_error",
        "mean_boundary_probability",
        "mean_effective_gate",
        "residual_scale",
        "lr",
        "seconds",
    ] + [f"iou_{name}" for name in spec.class_names]
    log_path = out_dir / "log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    # Epoch-0 check: the zero-initialized residual must reproduce the loaded
    # DeepLabV3 baseline before any optimization.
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
            "boundary": 0.0,
            "leak": 0.0,
            "coarse_ce": 0.0,
            "count": 0,
        }

        progress = tqdm(
            train_loader,
            desc=f"dual-branch epoch {epoch}/{args.epochs}",
        )
        for step, (images, masks, _) in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with amp_context(device, args.precision):
                outputs = model(images, return_aux=True)
                final_ce = F.cross_entropy(
                    outputs["logits"],
                    masks,
                    ignore_index=spec.ignore_index,
                )
                coarse_ce = F.cross_entropy(
                    outputs["coarse_logits"],
                    masks,
                    ignore_index=spec.ignore_index,
                )

                target, valid_low = boundary_target_at(
                    masks,
                    outputs["boundary_logits"].shape[-2:],
                    args.train_boundary_width,
                    spec.ignore_index,
                )
                b_loss = boundary_loss(
                    outputs["boundary_logits"], target, valid_low
                )
                leak = leakage_loss(
                    outputs["boundary_probability"], target, valid_low
                )

                coarse_weight = (
                    args.lambda_coarse if args.train_semantic else 0.0
                )
                loss = (
                    final_ce
                    + args.lambda_boundary * b_loss
                    + args.lambda_leak * leak
                    + coarse_weight * coarse_ce
                )
                scaled_loss = loss / args.accum_steps

            scaler.scale(scaled_loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1
                learning_rate = poly_lr(
                    args.lr, global_update, total_updates
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

            batch_size = images.size(0)
            totals["loss"] += float(loss.item()) * batch_size
            totals["final_ce"] += float(final_ce.item()) * batch_size
            totals["boundary"] += float(b_loss.item()) * batch_size
            totals["leak"] += float(leak.item()) * batch_size
            totals["coarse_ce"] += float(coarse_ce.item()) * batch_size
            totals["count"] += batch_size
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                scale=f"{model.residual_scale.item():.3f}",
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
        count = max(totals["count"], 1)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / count,
            "train_final_ce": totals["final_ce"] / count,
            "train_boundary_loss": totals["boundary"] / count,
            "train_leak_loss": totals["leak"] / count,
            "train_coarse_ce": totals["coarse_ce"] / count,
            "val_loss": validation["loss"],
            "pixel_acc": validation["pixel_acc"],
            "miou": validation["miou"],
            "miou_fg": validation["miou_fg"],
            "mean_acc": validation["mean_acc"],
            "interior_error": validation["interior_error"],
            "boundary_error": validation["boundary_error"],
            "mean_boundary_probability": validation[
                "mean_boundary_probability"
            ],
            "mean_effective_gate": validation["mean_effective_gate"],
            "residual_scale": validation["residual_scale"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        row.update(
            {
                f"iou_{name}": value
                for name, value in zip(
                    spec.class_names, validation["iou_per_class"]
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
            f"boundary_error={validation['boundary_error']:.4f} "
            f"residual_scale={validation['residual_scale']:.3f}"
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": max(best_metric, primary),
            "args": vars(args),
            "class_names": spec.class_names,
            "baseline_checkpoint_metadata": baseline_metadata,
        }
        atomic_torch_save(checkpoint, out_dir / "last.pt")

        if primary > best_metric:
            best_metric = primary
            bad_epochs = 0
            atomic_torch_save(checkpoint, out_dir / "best.pt")
            save_json(
                out_dir / "best_metrics.json",
                row
                | {
                    "model": "dual_branch_scenesegnet_v2a_square_gate",
                    "checkpoint": str(out_dir / "best.pt"),
                    "semantic_frozen": model.semantic_frozen,
                },
            )
            print(f"[BEST] {primary:.4f} -> {out_dir / 'best.pt'}")
        else:
            bad_epochs += 1
            if args.early_stop > 0 and bad_epochs >= args.early_stop:
                print(
                    f"[EARLY STOP] no improvement for {bad_epochs} epochs"
                )
                break


if __name__ == "__main__":
    main()
