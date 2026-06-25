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
from src.sceneseg_rabnet_arc import FrozenRABNetWithArc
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
            "Train only the boundary-arc refinement head on top of a frozen "
            "trained SceneSeg-RABNet. The original RABNet is not retrained."
        )
    )
    p.add_argument("--data_root", required=True)
    p.add_argument("--rabnet_checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--early_stop", type=int, default=18)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum_steps", type=int, default=6)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--arc_lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument(
        "--precision", choices=["fp32", "fp16", "bf16"], default="fp16"
    )
    p.add_argument("--eval_boundary_width", type=int, default=5)
    p.add_argument("--interior_protect_width", type=int, default=8)
    p.add_argument("--hard_interior_ratio", type=float, default=0.30)
    p.add_argument("--arc_steps", type=int, default=6)
    p.add_argument("--max_arc_scale", type=float, default=0.35)
    p.add_argument("--initial_arc_scale", type=float, default=0.0)
    p.add_argument("--barrier_power", type=float, default=2.0)

    p.add_argument("--lambda_interior_ce", type=float, default=0.50)
    p.add_argument("--lambda_anchor_kl", type=float, default=0.10)
    p.add_argument("--lambda_boundary_preserve", type=float, default=0.20)
    p.add_argument("--lambda_gate_sparse", type=float, default=0.01)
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


def one_pixel_boundary(mask: torch.Tensor, ignore_index: int = 255):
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


def dilate_boundary(boundary: torch.Tensor, width: int):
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


def region_masks(masks: torch.Tensor, width: int, ignore_index: int):
    valid = masks != ignore_index
    boundary = dilate_boundary(
        one_pixel_boundary(masks, ignore_index), width
    ) & valid
    interior = valid & (~boundary)
    return valid, interior, boundary


def hard_interior_ce(
    logits: torch.Tensor,
    masks: torch.Tensor,
    interior: torch.Tensor,
    ratio: float,
    ignore_index: int,
):
    loss_map = F.cross_entropy(
        logits, masks, ignore_index=ignore_index, reduction="none"
    )
    values = loss_map[interior]
    if values.numel() == 0:
        return loss_map.new_zeros(())
    ratio = min(max(float(ratio), 0.01), 1.0)
    k = max(1, int(math.ceil(values.numel() * ratio)))
    hard = torch.topk(values, k=k, sorted=False).values
    return 0.5 * values.mean() + 0.5 * hard.mean()


def class_changing_magnitude(residual: torch.Tensor):
    centered = residual - residual.mean(dim=1, keepdim=True)
    return centered.abs().mean(dim=1)


def correct_anchor_kl(
    final_logits: torch.Tensor,
    base_logits: torch.Tensor,
    masks: torch.Tensor,
    far_interior: torch.Tensor,
    ignore_index: int,
):
    base_prob = torch.softmax(base_logits.detach().float(), dim=1)
    base_conf, base_pred = base_prob.max(dim=1)
    selected = (
        far_interior
        & (base_pred == masks)
        & (base_conf >= 0.75)
        & (masks != ignore_index)
    )
    if not selected.any():
        return final_logits.new_zeros(())
    final_log = torch.log_softmax(final_logits.float(), dim=1)
    kl_map = F.kl_div(final_log, base_prob, reduction="none").sum(dim=1)
    return kl_map[selected].mean()


@torch.inference_mode()
def evaluate(model, loader, device, spec, precision, boundary_width):
    model.eval()
    cm_base = ConfusionMatrix(spec.num_classes, spec.ignore_index)
    cm_final = ConfusionMatrix(spec.num_classes, spec.ignore_index)
    loss_sum = 0.0
    count = 0
    stats = {
        "interior_pixels": 0,
        "boundary_pixels": 0,
        "base_interior_wrong": 0,
        "base_boundary_wrong": 0,
        "final_interior_wrong": 0,
        "final_boundary_wrong": 0,
        "gate_sum": 0.0,
        "gate_count": 0,
        "interior_residual_sum": 0.0,
        "boundary_residual_sum": 0.0,
    }
    for images, masks, _ in tqdm(loader, desc="validate", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with amp_context(device, precision):
            out = model(images, return_aux=True)
            loss = F.cross_entropy(
                out["logits"], masks, ignore_index=spec.ignore_index
            )
        cm_base.update(out["rabnet_logits"], masks)
        cm_final.update(out["logits"], masks)
        loss_sum += float(loss.item()) * images.size(0)
        count += images.size(0)

        _, interior, boundary = region_masks(
            masks, boundary_width, spec.ignore_index
        )
        base_pred = out["rabnet_logits"].argmax(dim=1)
        final_pred = out["logits"].argmax(dim=1)
        stats["interior_pixels"] += int(interior.sum().item())
        stats["boundary_pixels"] += int(boundary.sum().item())
        stats["base_interior_wrong"] += int(
            ((base_pred != masks) & interior).sum().item()
        )
        stats["base_boundary_wrong"] += int(
            ((base_pred != masks) & boundary).sum().item()
        )
        stats["final_interior_wrong"] += int(
            ((final_pred != masks) & interior).sum().item()
        )
        stats["final_boundary_wrong"] += int(
            ((final_pred != masks) & boundary).sum().item()
        )
        stats["gate_sum"] += float(out["arc_gate"].sum().item())
        stats["gate_count"] += out["arc_gate"].numel()
        magnitude = class_changing_magnitude(out["arc_residual_full"])
        stats["interior_residual_sum"] += float(
            magnitude[interior].sum().item()
        )
        stats["boundary_residual_sum"] += float(
            magnitude[boundary].sum().item()
        )

    base = cm_base.compute(foreground_from=1)
    final = cm_final.compute(foreground_from=1)
    base_int = stats["base_interior_wrong"] / max(stats["interior_pixels"], 1)
    base_bnd = stats["base_boundary_wrong"] / max(stats["boundary_pixels"], 1)
    final_int = stats["final_interior_wrong"] / max(stats["interior_pixels"], 1)
    final_bnd = stats["final_boundary_wrong"] / max(stats["boundary_pixels"], 1)
    return {
        "loss": loss_sum / max(count, 1),
        "pixel_acc": final["pixel_acc"],
        "miou": final["miou"],
        "miou_fg": final["miou_fg"],
        "mean_acc": final["mean_acc"],
        "iou_per_class": final["iou_per_class"],
        "interior_error": final_int,
        "boundary_error": final_bnd,
        "rabnet_pixel_acc": base["pixel_acc"],
        "rabnet_miou": base["miou"],
        "rabnet_miou_fg": base["miou_fg"],
        "rabnet_interior_error": base_int,
        "rabnet_boundary_error": base_bnd,
        "arc_interior_gain_vs_rabnet": base_int - final_int,
        "arc_boundary_change_vs_rabnet": final_bnd - base_bnd,
        "mean_arc_gate": stats["gate_sum"] / max(stats["gate_count"], 1),
        "interior_arc_residual_l1": (
            stats["interior_residual_sum"] / max(stats["interior_pixels"], 1)
        ),
        "boundary_arc_residual_l1": (
            stats["boundary_residual_sum"] / max(stats["boundary_pixels"], 1)
        ),
        "arc_scale": float(model.arc_scale.item()),
    }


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

    model, rabnet_meta = FrozenRABNetWithArc.from_checkpoint(
        args.rabnet_checkpoint,
        num_classes=spec.num_classes,
        arc_steps=args.arc_steps,
        max_arc_scale=args.max_arc_scale,
        initial_arc_scale=args.initial_arc_scale,
        barrier_power=args.barrier_power,
    )
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable, lr=args.arc_lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and args.precision == "fp16"
    )

    start = 1
    best = -math.inf
    best_interior = math.inf
    bad = 0
    if args.resume:
        try:
            ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start = int(ck["epoch"]) + 1
        best = float(ck.get("best_metric", -math.inf))
        best_interior = float(ck.get("best_interior", math.inf))

    save_json(
        out_dir / "config.json",
        vars(args)
        | {
            "model": "frozen_rabnet_plus_boundary_arc",
            "device": str(device),
            "effective_batch": args.batch_size * args.accum_steps,
            "trainable_parameters": sum(p.numel() for p in trainable),
            "rabnet_checkpoint_metadata": rabnet_meta,
        },
    )

    fields = [
        "epoch",
        "train_loss",
        "train_final_ce",
        "train_interior_ce",
        "train_anchor_kl",
        "train_boundary_preserve",
        "train_gate_sparse",
        "val_loss",
        "pixel_acc",
        "miou",
        "miou_fg",
        "interior_error",
        "boundary_error",
        "rabnet_miou_fg",
        "rabnet_interior_error",
        "rabnet_boundary_error",
        "arc_interior_gain_vs_rabnet",
        "arc_boundary_change_vs_rabnet",
        "mean_arc_gate",
        "interior_arc_residual_l1",
        "boundary_arc_residual_l1",
        "arc_scale",
        "seconds",
    ] + [f"iou_{name}" for name in spec.class_names]
    log_path = out_dir / "log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    if start == 1:
        initial = evaluate(
            model,
            val_loader,
            device,
            spec,
            args.precision,
            args.eval_boundary_width,
        )
        save_json(out_dir / "initial_rabnet_check.json", initial)
        print(
            "[INITIAL RABNET CHECK] "
            f"miou_fg={initial['miou_fg']:.4f} "
            f"interior={initial['interior_error']:.4f} "
            f"boundary={initial['boundary_error']:.4f}"
        )

    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_updates = args.epochs * updates_per_epoch
    global_update = (start - 1) * updates_per_epoch

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "final_ce": 0.0,
            "interior_ce": 0.0,
            "anchor_kl": 0.0,
            "boundary_preserve": 0.0,
            "gate_sparse": 0.0,
            "count": 0,
        }
        bar = tqdm(train_loader, desc=f"rabnet+arc epoch {epoch}/{args.epochs}")
        for step, (images, masks, _) in enumerate(bar, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with amp_context(device, args.precision):
                out = model(images, return_aux=True)
                final_ce = F.cross_entropy(
                    out["logits"], masks, ignore_index=spec.ignore_index
                )
                _, far_interior, _ = region_masks(
                    masks, args.interior_protect_width, spec.ignore_index
                )
                _, _, narrow_boundary = region_masks(
                    masks, args.eval_boundary_width, spec.ignore_index
                )
                interior_ce = hard_interior_ce(
                    out["logits"],
                    masks,
                    far_interior,
                    args.hard_interior_ratio,
                    spec.ignore_index,
                )
                anchor_kl = correct_anchor_kl(
                    out["logits"],
                    out["rabnet_logits"],
                    masks,
                    far_interior,
                    spec.ignore_index,
                )
                arc_mag = class_changing_magnitude(out["arc_residual_full"])
                boundary_preserve = (
                    arc_mag[narrow_boundary].mean()
                    if narrow_boundary.any()
                    else final_ce.new_zeros(())
                )
                gate_sparse = out["arc_gate"].mean()
                loss = (
                    final_ce
                    + args.lambda_interior_ce * interior_ce
                    + args.lambda_anchor_kl * anchor_kl
                    + args.lambda_boundary_preserve * boundary_preserve
                    + args.lambda_gate_sparse * gate_sparse
                )
                scaled = loss / args.accum_steps
            scaler.scale(scaled).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1
                factor = poly_factor(global_update, total_updates)
                for group in optimizer.param_groups:
                    group["lr"] = args.arc_lr * factor

            n = images.size(0)
            values = {
                "loss": loss,
                "final_ce": final_ce,
                "interior_ce": interior_ce,
                "anchor_kl": anchor_kl,
                "boundary_preserve": boundary_preserve,
                "gate_sparse": gate_sparse,
            }
            for key, value in values.items():
                totals[key] += float(value.item()) * n
            totals["count"] += n
            bar.set_postfix(
                loss=f"{loss.item():.4f}",
                gate=f"{gate_sparse.item():.3f}",
                scale=f"{model.arc_scale.item():.3f}",
            )

        val = evaluate(
            model,
            val_loader,
            device,
            spec,
            args.precision,
            args.eval_boundary_width,
        )
        primary = val["miou_fg"]
        n = max(totals["count"], 1)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / n,
            "train_final_ce": totals["final_ce"] / n,
            "train_interior_ce": totals["interior_ce"] / n,
            "train_anchor_kl": totals["anchor_kl"] / n,
            "train_boundary_preserve": totals["boundary_preserve"] / n,
            "train_gate_sparse": totals["gate_sparse"] / n,
            "val_loss": val["loss"],
            "pixel_acc": val["pixel_acc"],
            "miou": val["miou"],
            "miou_fg": val["miou_fg"],
            "interior_error": val["interior_error"],
            "boundary_error": val["boundary_error"],
            "rabnet_miou_fg": val["rabnet_miou_fg"],
            "rabnet_interior_error": val["rabnet_interior_error"],
            "rabnet_boundary_error": val["rabnet_boundary_error"],
            "arc_interior_gain_vs_rabnet": val["arc_interior_gain_vs_rabnet"],
            "arc_boundary_change_vs_rabnet": val["arc_boundary_change_vs_rabnet"],
            "mean_arc_gate": val["mean_arc_gate"],
            "interior_arc_residual_l1": val["interior_arc_residual_l1"],
            "boundary_arc_residual_l1": val["boundary_arc_residual_l1"],
            "arc_scale": val["arc_scale"],
            "seconds": time.time() - t0,
        }
        row.update(
            {
                f"iou_{name}": value
                for name, value in zip(spec.class_names, val["iou_per_class"])
            }
        )
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        print(
            f"[VAL] epoch={epoch} miou_fg={val['miou_fg']:.4f} "
            f"interior={val['interior_error']:.4f} "
            f"boundary={val['boundary_error']:.4f} | "
            f"arc_int_gain={val['arc_interior_gain_vs_rabnet']:+.4f} "
            f"arc_bnd_change={val['arc_boundary_change_vs_rabnet']:+.4f} "
            f"scale={val['arc_scale']:.3f}"
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": max(best, primary),
            "best_interior": min(best_interior, val["interior_error"]),
            "args": vars(args),
            "class_names": spec.class_names,
            "rabnet_checkpoint_metadata": rabnet_meta,
        }
        atomic_torch_save(checkpoint, out_dir / "last.pt")

        if primary > best:
            best = primary
            bad = 0
            atomic_torch_save(checkpoint, out_dir / "best.pt")
            save_json(
                out_dir / "best_metrics.json",
                row
                | {
                    "model": "frozen_rabnet_plus_boundary_arc",
                    "checkpoint": str(out_dir / "best.pt"),
                },
            )
            print(f"[BEST] {primary:.4f} -> {out_dir / 'best.pt'}")
        else:
            bad += 1

        if val["interior_error"] < best_interior:
            best_interior = val["interior_error"]
            atomic_torch_save(checkpoint, out_dir / "best_interior.pt")
            save_json(out_dir / "best_interior_metrics.json", row)

        if args.early_stop > 0 and bad >= args.early_stop:
            print(f"[EARLY STOP] no improvement for {bad} epochs")
            break


if __name__ == "__main__":
    main()
