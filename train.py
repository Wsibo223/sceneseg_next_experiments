from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.ade20k import ADE20KDataset, get_task_spec
from src.metrics import ConfusionMatrix
from src.models import MODEL_INFO, build_model
from src.transforms import SegTransform
from src.utils import atomic_torch_save, configure_cuda, save_json, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--task", choices=["ade20k6", "ade20k150"], required=True)
    p.add_argument("--model", choices=list(MODEL_INFO), required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch_size", type=int, default=12)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--early_stop", type=int, default=18)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--resume", default="")
    return p.parse_args()


def poly_lr(base_lr: float, step: int, total_steps: int, power: float = 0.9) -> float:
    return base_lr * max(0.0, 1.0 - step / max(total_steps, 1)) ** power


def amp_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, enabled=enabled, dtype=dtype)


def evaluate(model, loader, device, spec, precision):
    model.eval()
    cm = ConfusionMatrix(spec.num_classes, spec.ignore_index)
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for images, masks, _ in tqdm(loader, desc="validate", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with amp_context(device, precision):
                logits = model(images)
                loss = F.cross_entropy(logits, masks, ignore_index=spec.ignore_index)
            cm.update(logits, masks)
            loss_sum += float(loss.item()) * images.size(0)
            count += images.size(0)
    metrics = cm.compute(foreground_from=1 if spec.name == "ade20k6" else None)
    metrics["loss"] = loss_sum / max(count, 1)
    return metrics


def main():
    args = parse_args()
    configure_cuda()
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = get_task_spec(args.task)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_ds = ADE20KDataset(
        args.data_root, "training", args.task, SegTransform(args.img_size, train=True), args.max_train
    )
    val_ds = ADE20KDataset(
        args.data_root, "validation", args.task, SegTransform(args.img_size, train=False), args.max_val
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size // 2), shuffle=False, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )

    model = build_model(args.model, spec.num_classes, pretrained=not args.no_pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.precision == "fp16")

    start_epoch = 1
    best_metric = -math.inf
    bad_epochs = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", -math.inf))

    config = vars(args) | {
        "num_classes": spec.num_classes,
        "class_names": spec.class_names,
        "model_info": MODEL_INFO[args.model].__dict__,
        "device": str(device),
        "effective_batch": args.batch_size * args.accum_steps,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    }
    save_json(out_dir / "config.json", config)

    log_path = out_dir / "log.csv"
    fieldnames = [
        "epoch", "train_loss", "val_loss", "pixel_acc", "miou", "miou_fg", "mean_acc", "lr", "seconds"
    ] + [f"iou_{name}" for name in spec.class_names]
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_updates = args.epochs * updates_per_epoch
    global_update = (start_epoch - 1) * updates_per_epoch

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_count = 0
        progress = tqdm(train_loader, desc=f"{args.model} epoch {epoch}/{args.epochs}")
        for step, (images, masks, _) in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with amp_context(device, args.precision):
                logits = model(images)
                loss = F.cross_entropy(logits, masks, ignore_index=spec.ignore_index)
                scaled_loss = loss / args.accum_steps
            scaler.scale(scaled_loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1
                lr = poly_lr(args.lr, global_update, total_updates)
                for group in optimizer.param_groups:
                    group["lr"] = lr
            train_loss_sum += float(loss.item()) * images.size(0)
            train_count += images.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        val = evaluate(model, val_loader, device, spec, args.precision)
        primary = val["miou_fg"] if args.task == "ade20k6" else val["miou"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_count, 1),
            "val_loss": val["loss"],
            "pixel_acc": val["pixel_acc"],
            "miou": val["miou"],
            "miou_fg": val.get("miou_fg", ""),
            "mean_acc": val["mean_acc"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        row.update({f"iou_{n}": v for n, v in zip(spec.class_names, val["iou_per_class"])})
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(
            f"[VAL] epoch={epoch} pixel_acc={val['pixel_acc']:.4f} miou={val['miou']:.4f} "
            f"miou_fg={val.get('miou_fg', float('nan')):.4f} mean_acc={val['mean_acc']:.4f}"
        )
        ckpt = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
            "best_metric": max(best_metric, primary), "args": vars(args), "class_names": spec.class_names,
        }
        atomic_torch_save(ckpt, out_dir / "last.pt")
        if primary > best_metric:
            best_metric = primary
            bad_epochs = 0
            atomic_torch_save(ckpt, out_dir / "best.pt")
            best_summary = row | {
                "model": args.model,
                "display_name": MODEL_INFO[args.model].display_name,
                "architecture_year": MODEL_INFO[args.model].architecture_year,
                "architecture_source": MODEL_INFO[args.model].architecture_source,
                "code_source": MODEL_INFO[args.model].code_source,
                "checkpoint": str(out_dir / "best.pt"),
            }
            save_json(out_dir / "best_metrics.json", best_summary)
            print(f"[BEST] {primary:.4f} -> {out_dir / 'best.pt'}")
        else:
            bad_epochs += 1
            if args.early_stop > 0 and bad_epochs >= args.early_stop:
                print(f"[EARLY STOP] no improvement for {bad_epochs} epochs")
                break


if __name__ == "__main__":
    main()
