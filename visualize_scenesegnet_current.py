#!/usr/bin/env python3
"""
Diagnose the CURRENT trained SceneSeg-Net by visualizing its real intermediate activations.

The script:
1) Loads the project's SceneSeg-Net checkpoint directly.
2) Scans validation images and separates:
   - large interior semantic errors
   - boundary-localized errors
3) Automatically selects representative images.
4) Visualizes the actual forward path:
   input -> low-level -> high-level -> ASPP -> decoder -> CBAM -> logits/prediction
5) Saves numerical diagnostics and images.

Important GPU rule:
    CUDA_VISIBLE_DEVICES=3 makes physical GPU 3 become logical cuda:0.
    Therefore pass --device cuda:0, not cuda:3.

Example:
    CUDA_VISIBLE_DEVICES=3 python visualize_scenesegnet_current.py \
      --data_root data/ADEChallengeData2016 \
      --checkpoint analysis_ckpts/scenesegnet_best_epoch43.pt \
      --out_dir outputs/scenesegnet_current_epoch43 \
      --device cuda:0 \
      --scan_limit 300 \
      --batch_size 12
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ade20k import ADE20KDataset, ADE6_NAMES  # noqa: E402
from src.scenesegnet import SceneSegNet  # noqa: E402
from src.transforms import IMAGENET_MEAN, IMAGENET_STD, SegTransform  # noqa: E402


COLORS = np.array(
    [
        [25, 25, 25],       # other
        [80, 155, 255],     # sky
        [155, 155, 155],    # building
        [25, 115, 50],      # tree_plant
        [130, 215, 85],     # grass
        [160, 95, 195],     # road_path
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", default="outputs/scenesegnet_current")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--scan_limit", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=12)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--boundary_width", type=int, default=5)
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--image_name", default="")
    return p.parse_args()


def load_model(checkpoint_path: Path, device: torch.device):
    # No ImageNet download is needed because the complete trained state is loaded.
    model = SceneSegNet(num_classes=6, pretrained_backbone=False)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    meta = {
        "checkpoint": str(checkpoint_path),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "best_metric": ckpt.get("best_metric") if isinstance(ckpt, dict) else None,
        "args": ckpt.get("args") if isinstance(ckpt, dict) else None,
    }
    return model, meta


def colorize(mask: np.ndarray) -> np.ndarray:
    return COLORS[np.clip(mask, 0, len(COLORS) - 1)]


def denormalize(x: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    x = (x * std + mean).clamp(0, 1)
    return (x.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)


def semantic_boundary(mask: torch.Tensor) -> torch.Tensor:
    """mask: [B,H,W] -> one-pixel semantic boundary [B,H,W]."""
    b = torch.zeros_like(mask, dtype=torch.bool)
    b[:, 1:, :] |= mask[:, 1:, :] != mask[:, :-1, :]
    b[:, :-1, :] |= mask[:, :-1, :] != mask[:, 1:, :]
    b[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    b[:, :, :-1] |= mask[:, :, :-1] != mask[:, :, 1:]
    return b


def dilate_bool(mask: torch.Tensor, width: int) -> torch.Tensor:
    if width <= 0:
        return mask
    k = 2 * width + 1
    return F.max_pool2d(mask.float()[:, None], k, stride=1, padding=width)[:, 0] > 0


def confusion_matrix(gt: np.ndarray, pred: np.ndarray, valid: np.ndarray, n: int = 6):
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)
    idx = n * g + p
    return np.bincount(idx, minlength=n * n).reshape(n, n)


def normalized_confusion(cm: np.ndarray) -> np.ndarray:
    return cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)


def pca_rgb(feature: torch.Tensor) -> np.ndarray:
    """Convert [1,C,H,W] activation into an RGB PCA image."""
    f = feature[0].detach().float()
    c, h, w = f.shape
    x = f.permute(1, 2, 0).reshape(-1, c)
    x = x - x.mean(0, keepdim=True)

    # Subsample for PCA basis if the map is large, then project all points.
    if x.shape[0] > 5000:
        ids = torch.linspace(0, x.shape[0] - 1, 5000, device=x.device).long()
        x_fit = x[ids]
    else:
        x_fit = x

    q = min(3, x_fit.shape[0] - 1, x_fit.shape[1])
    if q <= 0:
        return np.zeros((h, w, 3), np.float32)

    _, _, v = torch.pca_lowrank(x_fit, q=q, center=False, niter=3)
    z = x @ v[:, :q]
    if q < 3:
        z = F.pad(z, (0, 3 - q))
    z = z.reshape(h, w, 3).cpu().numpy()

    out = np.zeros_like(z, dtype=np.float32)
    for i in range(3):
        lo, hi = np.percentile(z[..., i], [1, 99])
        out[..., i] = np.clip((z[..., i] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def entropy_map(logits: torch.Tensor) -> np.ndarray:
    prob = logits.softmax(1)
    ent = -(prob * prob.clamp_min(1e-8).log()).sum(1) / math.log(prob.shape[1])
    return ent[0].detach().cpu().numpy()


@torch.inference_mode()
def forward_intermediates(model: SceneSegNet, x: torch.Tensor):
    input_size = x.shape[-2:]

    stem = model.encoder.stem(x)
    low = model.encoder.layer1(stem)
    layer2 = model.encoder.layer2(low)
    layer3 = model.encoder.layer3(layer2)
    high = model.encoder.layer4(layer3)

    aspp_branches = [branch(high) for branch in model.aspp.branches]
    pooled = F.interpolate(
        model.aspp.pool(high), size=high.shape[-2:],
        mode="bilinear", align_corners=False
    )
    aspp_cat = torch.cat(aspp_branches + [pooled], dim=1)
    aspp = model.aspp.project(aspp_cat)

    high_up = F.interpolate(aspp, size=low.shape[-2:], mode="bilinear", align_corners=False)
    low_proj = model.low_project(low)
    concat = torch.cat([low_proj, high_up], dim=1)
    decoder = model.decoder(concat)

    # Reproduce CBAM explicitly so that the real attention maps can be visualized.
    ca_avg = model.cbam.channel.mlp(F.adaptive_avg_pool2d(decoder, 1))
    ca_max = model.cbam.channel.mlp(F.adaptive_max_pool2d(decoder, 1))
    channel_weight = torch.sigmoid(ca_avg + ca_max)
    channel_out = decoder * channel_weight

    sa_avg = channel_out.mean(1, keepdim=True)
    sa_max = channel_out.max(1, keepdim=True).values
    spatial_weight = torch.sigmoid(
        model.cbam.spatial.conv(torch.cat([sa_avg, sa_max], dim=1))
    )
    cbam = channel_out * spatial_weight

    logits_1_4 = model.classifier(cbam)
    logits = F.interpolate(
        logits_1_4, size=input_size, mode="bilinear", align_corners=False
    )

    return {
        "stem": stem,
        "low": low,
        "layer2": layer2,
        "layer3": layer3,
        "high": high,
        "aspp": aspp,
        "low_proj": low_proj,
        "high_up": high_up,
        "concat": concat,
        "decoder": decoder,
        "channel_weight": channel_weight,
        "channel_out": channel_out,
        "spatial_weight": spatial_weight,
        "cbam": cbam,
        "logits_1_4": logits_1_4,
        "logits": logits,
    }


def scan_validation(model, loader, device, width, out_dir):
    rows = []
    cm_all = np.zeros((6, 6), dtype=np.int64)
    cm_interior = np.zeros((6, 6), dtype=np.int64)
    cm_boundary = np.zeros((6, 6), dtype=np.int64)

    for images, masks, names in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        pred = logits.argmax(1)
        bd = dilate_bool(semantic_boundary(masks), width)
        valid = masks != 255
        interior = valid & (~bd)
        boundary = valid & bd
        wrong = pred != masks

        for i, name in enumerate(names):
            g = masks[i].cpu().numpy()
            p = pred[i].cpu().numpy()
            v = valid[i].cpu().numpy()
            iv = interior[i].cpu().numpy()
            bv = boundary[i].cpu().numpy()

            interior_error = float((wrong[i] & interior[i]).sum().item() / max(interior[i].sum().item(), 1))
            boundary_error = float((wrong[i] & boundary[i]).sum().item() / max(boundary[i].sum().item(), 1))
            total_error = float((wrong[i] & valid[i]).sum().item() / max(valid[i].sum().item(), 1))
            error_interior_share = float(
                (wrong[i] & interior[i]).sum().item() / max((wrong[i] & valid[i]).sum().item(), 1)
            )

            rows.append({
                "image": name,
                "total_error": total_error,
                "interior_error": interior_error,
                "boundary_error": boundary_error,
                "error_interior_share": error_interior_share,
            })

            cm_all += confusion_matrix(g, p, v)
            cm_interior += confusion_matrix(g, p, iv)
            cm_boundary += confusion_matrix(g, p, bv)

    rows.sort(key=lambda r: r["image"])
    with (out_dir / "per_image_error.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    np.save(out_dir / "confusion_all.npy", cm_all)
    np.save(out_dir / "confusion_interior.npy", cm_interior)
    np.save(out_dir / "confusion_boundary.npy", cm_boundary)

    return rows, cm_all, cm_interior, cm_boundary


def plot_confusions(cm_all, cm_interior, cm_boundary, out_path):
    mats = [
        ("Whole image", normalized_confusion(cm_all)),
        ("Region interior", normalized_confusion(cm_interior)),
        ("Boundary band", normalized_confusion(cm_boundary)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    for ax, (title, cm) in zip(axes, mats):
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(6), ADE6_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(6), ADE6_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        for y in range(6):
            for x in range(6):
                val = cm[y, x]
                ax.text(
                    x, y, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if val > 0.55 else "black"
                )
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle("SceneSeg-Net confusion: semantic interiors vs boundary band")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_one(data_root, image_name, img_size):
    ds = ADE20KDataset(
        root=data_root, split="validation", task="ade20k6",
        transform=SegTransform(img_size, train=False)
    )
    by_name = {p.name: i for i, p in enumerate(ds.images)}
    if image_name not in by_name:
        raise FileNotFoundError(f"{image_name} not found in validation images")
    return ds[by_name[image_name]]


def plot_example(model, data_root, image_name, img_size, width, device, out_dir, tag):
    image_t, mask_t, _ = load_one(data_root, image_name, img_size)
    x = image_t[None].to(device)
    y = mask_t.numpy()

    feats = forward_intermediates(model, x)
    logits = feats["logits"]
    pred = logits.argmax(1)[0].cpu().numpy()
    confidence = logits.softmax(1).max(1).values[0].cpu().numpy()
    entropy = entropy_map(logits)

    gt_t = mask_t[None].to(device)
    bd = dilate_bool(semantic_boundary(gt_t), width)[0].cpu().numpy()
    wrong = pred != y
    interior_wrong = wrong & (~bd)
    boundary_wrong = wrong & bd

    rgb = denormalize(image_t)
    error_overlay = rgb.astype(np.float32) / 255.0
    overlay = np.zeros((*wrong.shape, 4), dtype=np.float32)
    overlay[interior_wrong] = [1.0, 0.0, 0.0, 0.72]      # red: interior semantic error
    overlay[boundary_wrong] = [1.0, 0.85, 0.0, 0.82]     # yellow: boundary error

    # Figure A: actual model path.
    fig, axes = plt.subplots(3, 4, figsize=(18, 13))
    panels = [
        (rgb, "Input image", None),
        (colorize(y), "Ground truth", None),
        (pca_rgb(feats["low"]), f"Low-level feature PCA\n{tuple(feats['low'].shape[-2:])}", None),
        (pca_rgb(feats["high"]), f"High-level feature PCA\n{tuple(feats['high'].shape[-2:])}", None),

        (pca_rgb(feats["aspp"]), f"ASPP semantic feature PCA\n{tuple(feats['aspp'].shape[-2:])}", None),
        (pca_rgb(feats["low_proj"]), "Projected low-level detail", None),
        (pca_rgb(feats["decoder"]), "Decoder output before CBAM", None),
        (feats["spatial_weight"][0, 0].cpu().numpy(), "CBAM spatial attention", "magma"),

        (pca_rgb(feats["cbam"]), "Feature after CBAM", None),
        (colorize(pred), "Final prediction", None),
        (confidence, "Prediction confidence", "viridis"),
        (entropy, "Normalized prediction entropy", "magma"),
    ]

    for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
        ax.imshow(arr, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Actual SceneSeg-Net intermediate activations — {image_name}",
        fontsize=16
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_{Path(image_name).stem}_intermediates.png",
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure B: where the errors occur.
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes[0, 0].imshow(rgb); axes[0, 0].set_title("Input")
    axes[0, 1].imshow(colorize(y)); axes[0, 1].set_title("Ground truth")
    axes[0, 2].imshow(colorize(pred)); axes[0, 2].set_title("Prediction")
    axes[0, 3].imshow(rgb); axes[0, 3].imshow(overlay); axes[0, 3].set_title("Red: interior error\nYellow: boundary error")

    axes[1, 0].imshow(bd, cmap="gray", vmin=0, vmax=1); axes[1, 0].set_title(f"GT boundary band ±{width}px")
    axes[1, 1].imshow(interior_wrong, cmap="Reds", vmin=0, vmax=1); axes[1, 1].set_title("Interior semantic errors")
    axes[1, 2].imshow(boundary_wrong, cmap="YlOrBr", vmin=0, vmax=1); axes[1, 2].set_title("Boundary-localized errors")
    axes[1, 3].imshow(entropy, cmap="magma", vmin=0, vmax=1); axes[1, 3].set_title("Uncertainty")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Error decomposition — {image_name}", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_{Path(image_name).stem}_error_decomposition.png",
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure C: pixel/detail downsampling on an automatically selected high-error crop.
    ys, xs = np.where(interior_wrong if interior_wrong.any() else wrong)
    if len(xs):
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = img_size // 2, img_size // 2
    crop_size = min(160, img_size)
    half = crop_size // 2
    x0 = int(np.clip(cx - half, 0, img_size - crop_size))
    y0 = int(np.clip(cy - half, 0, img_size - crop_size))
    crop = rgb[y0:y0+crop_size, x0:x0+crop_size]

    pil = Image.fromarray(crop)
    down4 = pil.resize((crop_size // 4, crop_size // 4), Image.Resampling.BILINEAR)
    up4 = down4.resize((crop_size, crop_size), Image.Resampling.BILINEAR)
    down8 = pil.resize((crop_size // 8, crop_size // 8), Image.Resampling.BILINEAR)
    up8 = down8.resize((crop_size, crop_size), Image.Resampling.BILINEAR)
    loss8 = np.abs(crop.astype(np.float32) - np.asarray(up8).astype(np.float32)).mean(2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(crop); axes[0].set_title("Original local pixels")
    axes[1].imshow(up4); axes[1].set_title("Downsample ×4 → upsample")
    axes[2].imshow(up8); axes[2].set_title("Downsample ×8 → upsample")
    axes[3].imshow(loss8, cmap="magma"); axes[3].set_title("Lost local detail")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Local detail loss around a model error — {image_name}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_{Path(image_name).stem}_downsampling.png",
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    result = {
        "image": image_name,
        "interior_error_rate": float(interior_wrong.sum() / max((~bd).sum(), 1)),
        "boundary_error_rate": float(boundary_wrong.sum() / max(bd.sum(), 1)),
        "mean_confidence": float(confidence.mean()),
        "mean_entropy": float(entropy.mean()),
    }
    (out_dir / f"{tag}_{Path(image_name).stem}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this process.")
    device = torch.device(args.device)

    print("Visible CUDA device count:", torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if device.type == "cuda":
        print("Using logical device:", device)
        print("GPU name:", torch.cuda.get_device_name(device))

    model, meta = load_model(Path(args.checkpoint), device)
    print("Checkpoint metadata:", json.dumps(meta, ensure_ascii=False, indent=2))
    (out_dir / "checkpoint_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ds = ADE20KDataset(
        root=args.data_root,
        split="validation",
        task="ade20k6",
        transform=SegTransform(args.img_size, train=False),
        max_samples=args.scan_limit,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0
    )

    rows, cm_all, cm_interior, cm_boundary = scan_validation(
        model, loader, device, args.boundary_width, out_dir
    )
    plot_confusions(
        cm_all, cm_interior, cm_boundary,
        out_dir / "confusion_interior_vs_boundary.png"
    )

    # Automatically select representative samples.
    top_interior = sorted(rows, key=lambda r: r["interior_error"], reverse=True)[:args.top_k]
    top_boundary = sorted(rows, key=lambda r: r["boundary_error"], reverse=True)[:args.top_k]

    selected = []
    if args.image_name:
        selected.append(("manual", args.image_name))
    else:
        selected.extend((f"interior_rank{i+1}", r["image"]) for i, r in enumerate(top_interior))
        selected.extend((f"boundary_rank{i+1}", r["image"]) for i, r in enumerate(top_boundary))

    # Avoid duplicate visualization of the same image.
    seen = set()
    final_results = []
    for tag, image_name in selected:
        if image_name in seen:
            continue
        seen.add(image_name)
        print(f"[visualize] {tag}: {image_name}")
        final_results.append(
            plot_example(
                model, args.data_root, image_name, args.img_size,
                args.boundary_width, device, out_dir, tag
            )
        )

    summary = {
        "checkpoint": meta,
        "scan_count": len(rows),
        "boundary_width": args.boundary_width,
        "top_interior": top_interior,
        "top_boundary": top_boundary,
        "visualized": final_results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nDone. Main outputs:")
    print(out_dir / "confusion_interior_vs_boundary.png")
    print(out_dir / "per_image_error.csv")
    print(out_dir / "summary.json")
    print("and per-image *_intermediates.png / *_error_decomposition.png")


if __name__ == "__main__":
    main()
