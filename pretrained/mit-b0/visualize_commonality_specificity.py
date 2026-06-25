#!/usr/bin/env python3
"""
Visualize "local specificity vs semantic commonality" on one ADE20K-6 image.

Outputs:
  1) pixel_downsampling.png
     Shows how downsampling removes local texture and quantizes boundaries.
  2) pixel_matrices.png
     Shows numeric 9x9 luminance matrices for two same-class sky patches
     and one building patch.
  3) feature_maps.png
     Shows PCA visualizations of low-level, high-level, and ASPP features.
  4) similarity_report.txt
     Compares same-class and cross-class similarity at pixel/feature levels.

Run from the project root:
  CUDA_VISIBLE_DEVICES=0 python visualize_commonality_specificity.py \
    --data_root data/ADEChallengeData2016 \
    --checkpoint runs/ade20k6_public_benchmark_gpu0/scenesegnet/best.pt \
    --out_dir outputs/commonality_specificity

Optional:
  --image_name ADE_val_00000001.jpg
  --scan_limit 500
  --img_size 384
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

# The script is intended to live in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ade20k import ADE6_LUT, ADE6_NAMES  # noqa: E402
from src.scenesegnet import SceneSegNet  # noqa: E402
from src.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


CLASS_COLORS = np.array(
    [
        [20, 20, 20],       # other
        [70, 150, 255],     # sky
        [150, 150, 150],    # building
        [20, 110, 45],      # tree_plant
        [120, 210, 80],     # grass
        [155, 90, 190],     # road_path
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--out_dir", default="outputs/commonality_specificity")
    p.add_argument("--image_name", default="")
    p.add_argument("--split", choices=["training", "validation"], default="validation")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--scan_limit", type=int, default=500)
    p.add_argument("--crop_size", type=int, default=192)
    p.add_argument("--patch_size", type=int, default=9)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_rgb_and_mask(data_root: Path, split: str, image_name: str, size: int):
    image_path = data_root / "images" / split / image_name
    mask_path = data_root / "annotations" / split / f"{Path(image_name).stem}.png"
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image = Image.open(image_path).convert("RGB")
    raw_mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
    mask6 = ADE6_LUT[raw_mask]

    image_r = TF.resize(
        image, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True
    )
    mask_r = Image.fromarray(mask6).resize((size, size), resample=Image.Resampling.NEAREST)
    return np.asarray(image_r), np.asarray(mask_r, dtype=np.uint8), image_path, mask_path


def pair_boundary(mask: np.ndarray, a: int, b: int) -> np.ndarray:
    ma = mask == a
    mb = mask == b
    out = np.zeros_like(ma, dtype=bool)
    out[:-1] |= (ma[:-1] & mb[1:]) | (mb[:-1] & ma[1:])
    out[1:] |= (ma[1:] & mb[:-1]) | (mb[1:] & ma[:-1])
    out[:, :-1] |= (ma[:, :-1] & mb[:, 1:]) | (mb[:, :-1] & ma[:, 1:])
    out[:, 1:] |= (ma[:, 1:] & mb[:, :-1]) | (mb[:, 1:] & ma[:, :-1])
    return out


def any_boundary(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    out[:-1] |= mask[:-1] != mask[1:]
    out[1:] |= mask[1:] != mask[:-1]
    out[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    out[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    return out


def auto_select_image(data_root: Path, split: str, size: int, scan_limit: int) -> str:
    image_dir = data_root / "images" / split
    names = sorted(p.name for p in image_dir.glob("*.jpg"))[:scan_limit]
    if not names:
        raise RuntimeError(f"No jpg images found in {image_dir}")

    best_name = names[0]
    best_score = -1.0
    for name in names:
        try:
            _, mask, _, _ = load_rgb_and_mask(data_root, split, name, size)
        except Exception:
            continue
        sky = mask == 1
        building = mask == 2
        sky_ratio = float(sky.mean())
        building_ratio = float(building.mean())
        bd = pair_boundary(mask, 1, 2)
        # Prefer images with both large sky/building regions and a long shared boundary.
        score = 5.0 * min(sky_ratio, building_ratio) + 2.0 * float(bd.mean())
        if sky_ratio > 0.03 and building_ratio > 0.03 and score > best_score:
            best_score = score
            best_name = name
    return best_name


def choose_crop(mask: np.ndarray, crop_size: int):
    h, w = mask.shape
    bd = pair_boundary(mask, 1, 2)
    if not bd.any():
        bd = any_boundary(mask)
    ys, xs = np.where(bd)
    if len(xs) == 0:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = int(np.median(ys)), int(np.median(xs))
    half = crop_size // 2
    x0 = int(np.clip(cx - half, 0, max(0, w - crop_size)))
    y0 = int(np.clip(cy - half, 0, max(0, h - crop_size)))
    return x0, y0, min(crop_size, w), min(crop_size, h)


def resize_down_up_rgb(crop: np.ndarray, factor: int) -> np.ndarray:
    pil = Image.fromarray(crop)
    dw = max(1, crop.shape[1] // factor)
    dh = max(1, crop.shape[0] // factor)
    small = pil.resize((dw, dh), resample=Image.Resampling.BILINEAR)
    return np.asarray(small.resize((crop.shape[1], crop.shape[0]), resample=Image.Resampling.BILINEAR))


def resize_down_up_mask(crop: np.ndarray, factor: int) -> np.ndarray:
    pil = Image.fromarray(crop)
    dw = max(1, crop.shape[1] // factor)
    dh = max(1, crop.shape[0] // factor)
    small = pil.resize((dw, dh), resample=Image.Resampling.NEAREST)
    return np.asarray(small.resize((crop.shape[1], crop.shape[0]), resample=Image.Resampling.NEAREST))


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def valid_patch_centers(mask: np.ndarray, class_id: int, patch_size: int) -> np.ndarray:
    if patch_size % 2 == 0:
        raise ValueError("patch_size must be odd")
    t = torch.from_numpy((mask == class_id).astype(np.float32))[None, None]
    kernel = torch.ones((1, 1, patch_size, patch_size), dtype=torch.float32)
    counts = F.conv2d(t, kernel, padding=patch_size // 2)[0, 0].numpy()
    valid = counts >= patch_size * patch_size - 1e-5
    margin = patch_size // 2
    valid[:margin] = False
    valid[-margin:] = False
    valid[:, :margin] = False
    valid[:, -margin:] = False
    return np.argwhere(valid)  # y, x


def patch_mean_map(image: np.ndarray, patch_size: int) -> np.ndarray:
    x = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    means = F.avg_pool2d(x, kernel_size=patch_size, stride=1, padding=patch_size // 2)
    return means[0].permute(1, 2, 0).numpy()


def select_patches(image: np.ndarray, mask: np.ndarray, patch_size: int):
    means = patch_mean_map(image, patch_size)
    sky_pts = valid_patch_centers(mask, 1, patch_size)
    bld_pts = valid_patch_centers(mask, 2, patch_size)
    if len(sky_pts) < 2:
        raise RuntimeError("Selected image does not contain enough interior sky pixels.")

    # Limit pairwise search for speed and determinism.
    sky_pts = sky_pts[:: max(1, len(sky_pts) // 250)][:250]
    sky_rgb = means[sky_pts[:, 0], sky_pts[:, 1]]
    d = ((sky_rgb[:, None, :] - sky_rgb[None, :, :]) ** 2).sum(axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    a = tuple(map(int, sky_pts[i]))
    b = tuple(map(int, sky_pts[j]))

    if len(bld_pts) > 0:
        bld_pts = bld_pts[:: max(1, len(bld_pts) // 500)][:500]
        bld_rgb = means[bld_pts[:, 0], bld_pts[:, 1]]
        dist_to_a = ((bld_rgb - means[a[0], a[1]]) ** 2).sum(axis=1)
        c = tuple(map(int, bld_pts[int(np.argmin(dist_to_a))]))
        c_class = 2
    else:
        # Fallback: choose another non-sky class.
        candidates = np.argwhere(mask != 1)
        if len(candidates) == 0:
            c = b
            c_class = 1
        else:
            c = tuple(map(int, candidates[len(candidates) // 2]))
            c_class = int(mask[c[0], c[1]])
    return a, b, c, c_class


def extract_patch(arr: np.ndarray, center, patch_size: int) -> np.ndarray:
    y, x = center
    r = patch_size // 2
    return arr[y - r : y + r + 1, x - r : x + r + 1]


def luminance_matrix(patch: np.ndarray) -> np.ndarray:
    rgb = patch.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def plot_matrix(ax, matrix: np.ndarray, title: str):
    ax.imshow(matrix, cmap="gray", vmin=0, vmax=255)
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            v = int(round(float(matrix[y, x])))
            ax.text(
                x, y, str(v), ha="center", va="center",
                fontsize=6, color="white" if v < 120 else "black"
            )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def normalize_pca_map(feature: torch.Tensor) -> np.ndarray:
    # feature: [1, C, H, W]
    f = feature[0].detach().float()
    c, h, w = f.shape
    x = f.permute(1, 2, 0).reshape(-1, c)
    x = x - x.mean(dim=0, keepdim=True)
    q = min(3, x.shape[0] - 1, x.shape[1])
    if q < 1:
        return np.zeros((h, w, 3), dtype=np.float32)
    # PCA on the available device.
    _, _, v = torch.pca_lowrank(x, q=q, center=False, niter=4)
    z = x @ v[:, :q]
    if q < 3:
        z = F.pad(z, (0, 3 - q))
    z = z.reshape(h, w, 3).cpu().numpy()

    out = np.zeros_like(z, dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(z[..., k], [1, 99])
        out[..., k] = np.clip((z[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def sample_feature(feature: torch.Tensor, center, image_size: int) -> np.ndarray:
    # Average a 3x3 neighborhood around the corresponding feature location.
    y, x = center
    _, c, h, w = feature.shape
    fy = int(np.clip(round((y + 0.5) * h / image_size - 0.5), 0, h - 1))
    fx = int(np.clip(round((x + 0.5) * w / image_size - 0.5), 0, w - 1))
    y0, y1 = max(0, fy - 1), min(h, fy + 2)
    x0, x1 = max(0, fx - 1), min(w, fx + 2)
    return feature[0, :, y0:y1, x0:x1].mean(dim=(1, 2)).detach().float().cpu().numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, 1e-12))


def load_model(checkpoint: str, device: torch.device) -> SceneSegNet:
    model = SceneSegNet(num_classes=6, pretrained_backbone=True)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[checkpoint] missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device).eval()
    return model


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_name = args.image_name or auto_select_image(
        data_root, args.split, args.img_size, args.scan_limit
    )
    image, mask, image_path, mask_path = load_rgb_and_mask(
        data_root, args.split, image_name, args.img_size
    )
    print(f"[image] {image_path}")
    print(f"[mask]  {mask_path}")

    x0, y0, cw, ch = choose_crop(mask, args.crop_size)
    crop = image[y0 : y0 + ch, x0 : x0 + cw]
    crop_mask = mask[y0 : y0 + ch, x0 : x0 + cw]

    # ------------------------------------------------------------------
    # Figure 1: pixel-space downsampling and boundary quantization
    # ------------------------------------------------------------------
    down4 = resize_down_up_rgb(crop, 4)
    down8 = resize_down_up_rgb(crop, 8)
    diff8 = np.abs(crop.astype(np.float32) - down8.astype(np.float32)).mean(axis=2)
    mask8 = resize_down_up_mask(crop_mask, 8)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(image)
    axes[0, 0].add_patch(Rectangle((x0, y0), cw, ch, fill=False, linewidth=2))
    axes[0, 0].set_title(f"Selected image\n{image_name}")
    axes[0, 1].imshow(crop)
    axes[0, 1].set_title("Original high-resolution crop")
    axes[0, 2].imshow(down4)
    axes[0, 2].set_title("Downsample x4 -> upsample")
    axes[0, 3].imshow(down8)
    axes[0, 3].set_title("Downsample x8 -> upsample")

    axes[1, 0].imshow(diff8, cmap="magma")
    axes[1, 0].set_title("Mean absolute RGB loss (x8)")
    axes[1, 1].imshow(colorize_mask(crop_mask))
    axes[1, 1].set_title("Original 6-class label")
    axes[1, 2].imshow(colorize_mask(mask8))
    axes[1, 2].set_title("Label downsample x8 -> upsample")
    axes[1, 3].imshow(crop)
    bd = any_boundary(crop_mask)
    overlay = np.zeros((*bd.shape, 4), dtype=np.float32)
    overlay[bd] = [1, 0, 0, 0.9]
    axes[1, 3].imshow(overlay)
    axes[1, 3].set_title("Ground-truth semantic boundary")

    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "pixel_downsampling.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Select two same-class sky patches and one building patch.
    # ------------------------------------------------------------------
    a, b, c, c_class = select_patches(image, mask, args.patch_size)
    patches = {
        "A: sky": extract_patch(image, a, args.patch_size),
        "B: sky": extract_patch(image, b, args.patch_size),
        f"C: {ADE6_NAMES[c_class]}": extract_patch(image, c, args.patch_size),
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (name, p) in enumerate(patches.items()):
        axes[0, col].imshow(p)
        mean_rgb = p.reshape(-1, 3).mean(axis=0)
        axes[0, col].set_title(
            f"{name}\nmean RGB=({mean_rgb[0]:.0f}, {mean_rgb[1]:.0f}, {mean_rgb[2]:.0f})"
        )
        axes[0, col].axis("off")
        plot_matrix(axes[1, col], luminance_matrix(p), f"{name}: 9x9 luminance matrix")
    fig.suptitle(
        "Two regions can share the same semantic class while having different local pixels",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pixel_matrices.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Save full RGB matrices, not just luminance.
    matrices = {}
    for name, p in patches.items():
        matrices[name] = {
            "R": p[..., 0].tolist(),
            "G": p[..., 1].tolist(),
            "B": p[..., 2].tolist(),
        }
    (out_dir / "pixel_matrices_rgb.json").write_text(
        json.dumps(matrices, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Feature-space visualization
    # ------------------------------------------------------------------
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    model = load_model(args.checkpoint, device)

    x = TF.to_tensor(Image.fromarray(image))
    x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)[None].to(device)

    with torch.no_grad():
        low, high = model.encoder(x)
        aspp = model.aspp(high)

    low_pca = normalize_pca_map(low)
    high_pca = normalize_pca_map(high)
    aspp_pca = normalize_pca_map(aspp)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(f"Input: {image.shape[1]}x{image.shape[0]}")
    axes[0, 1].imshow(colorize_mask(mask))
    axes[0, 1].set_title("ADE20K-6 ground truth")
    axes[0, 2].imshow(image)
    for point, label, color in [(a, "A", "yellow"), (b, "B", "cyan"), (c, "C", "red")]:
        axes[0, 2].scatter(point[1], point[0], s=55, c=color, edgecolors="black")
        axes[0, 2].text(point[1] + 5, point[0] - 5, label, color=color, weight="bold")
    axes[0, 2].set_title("Sample locations")

    axes[1, 0].imshow(low_pca)
    axes[1, 0].set_title(f"Low-level feature PCA: {low.shape[-1]}x{low.shape[-2]}")
    axes[1, 1].imshow(high_pca)
    axes[1, 1].set_title(f"High-level feature PCA: {high.shape[-1]}x{high.shape[-2]}")
    axes[1, 2].imshow(aspp_pca)
    axes[1, 2].set_title(f"ASPP feature PCA: {aspp.shape[-1]}x{aspp.shape[-2]}")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(
        "Low-level maps preserve local variation; high-level maps emphasize semantic regions",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "feature_maps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Quantitative similarity report
    # ------------------------------------------------------------------
    patch_vecs = {
        "A": patches["A: sky"].astype(np.float32).reshape(-1) / 255.0,
        "B": patches["B: sky"].astype(np.float32).reshape(-1) / 255.0,
        "C": list(patches.values())[2].astype(np.float32).reshape(-1) / 255.0,
    }
    layers = {"low": low, "high": high, "aspp": aspp}
    report = []
    report.append(f"image={image_name}")
    report.append(f"A={a}, class=sky")
    report.append(f"B={b}, class=sky")
    report.append(f"C={c}, class={ADE6_NAMES[c_class]}")
    report.append("")
    report.append("Interpretation: A-B is same-class; A-C is cross-class.")
    report.append("A useful semantic representation should usually make A-B more similar than A-C.")
    report.append("")
    report.append(
        f"raw_pixel_cosine  A-B={cosine(patch_vecs['A'], patch_vecs['B']):.4f}  "
        f"A-C={cosine(patch_vecs['A'], patch_vecs['C']):.4f}"
    )
    report.append(
        f"mean_RGB_distance A-B={np.linalg.norm(patches['A: sky'].mean((0,1)) - patches['B: sky'].mean((0,1))):.2f}  "
        f"A-C={np.linalg.norm(patches['A: sky'].mean((0,1)) - list(patches.values())[2].mean((0,1))):.2f}"
    )
    report.append("")
    for layer_name, feat in layers.items():
        va = sample_feature(feat, a, args.img_size)
        vb = sample_feature(feat, b, args.img_size)
        vc = sample_feature(feat, c, args.img_size)
        ab = cosine(va, vb)
        ac = cosine(va, vc)
        report.append(
            f"{layer_name:5s}_feature_cosine A-B={ab:.4f}  A-C={ac:.4f}  "
            f"semantic_margin(A-B minus A-C)={ab-ac:+.4f}"
        )

    report.append("")
    report.append(
        "Important: one image is only an illustration. For a scientific conclusion, "
        "repeat this over many images and compare the average same-class/cross-class margins."
    )
    report_text = "\n".join(report)
    (out_dir / "similarity_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\nSaved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
