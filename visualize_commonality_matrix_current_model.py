#!/usr/bin/env python3
"""
Visualize "class commonality vs local specificity" using the CURRENT trained SceneSeg-Net.

The script deliberately uses:
1) Two interior patches A/B from the SAME semantic class (default: sky);
2) One control patch C from a DIFFERENT class;
3) Raw pixel matrices at multiple resolutions;
4) Real intermediate features from the loaded SceneSeg-Net checkpoint.

Main outputs:
- selected_regions.png
- pixel_numeric_matrices.png
- pixel_similarity_by_resolution.csv
- pixel_similarity_by_resolution.png
- model_feature_similarity.csv
- model_feature_similarity.png
- matrices/*.csv
- report.txt

Interpretation:
- High resolution preserves local texture, illumination and cloud details, so A/B may differ.
- Average pooling removes high-frequency details, so A/B can become more similar.
- A good semantic representation should further increase A/B similarity relative to A/C.

Example:
CUDA_VISIBLE_DEVICES=1 python visualize_commonality_matrix_current_model.py \
  --data_root data/ADEChallengeData2016 \
  --checkpoint analysis_ckpts/scenesegnet_best_epoch43.pt \
  --out_dir outputs/commonality_matrix_epoch43 \
  --device cuda:0 \
  --scan_limit 300 \
  --class_name sky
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
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ade20k import ADE6_LUT, ADE6_NAMES  # noqa: E402
from src.scenesegnet import SceneSegNet  # noqa: E402
from src.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", default="outputs/commonality_matrix_current")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--scan_limit", type=int, default=300)
    p.add_argument("--class_name", choices=ADE6_NAMES[1:], default="sky")
    p.add_argument("--patch_size", type=int, default=12)
    p.add_argument("--candidate_limit", type=int, default=180)
    p.add_argument("--image_name", default="")
    return p.parse_args()


def load_resized_image_and_mask(data_root: Path, image_name: str, size: int):
    image_path = data_root / "images" / "validation" / image_name
    mask_path = data_root / "annotations" / "validation" / f"{Path(image_name).stem}.png"

    image = Image.open(image_path).convert("RGB")
    raw = np.asarray(Image.open(mask_path), dtype=np.uint8)
    mapped = ADE6_LUT[raw]

    image = image.resize((size, size), Image.Resampling.BILINEAR)
    mask = Image.fromarray(mapped).resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(image), np.asarray(mask, dtype=np.uint8), image_path, mask_path


def luminance(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def valid_centers(mask: np.ndarray, class_id: int, patch_size: int) -> np.ndarray:
    """
    Centers whose full patch belongs to the chosen class.
    """
    binary = torch.from_numpy((mask == class_id).astype(np.float32))[None, None]
    kernel = torch.ones((1, 1, patch_size, patch_size), dtype=torch.float32)
    counts = F.conv2d(binary, kernel, padding=patch_size // 2)[0, 0].numpy()
    valid = counts >= patch_size * patch_size - 1e-5

    r = patch_size // 2
    valid[:r] = False
    valid[-r:] = False
    valid[:, :r] = False
    valid[:, -r:] = False
    return np.argwhere(valid)  # y, x


def extract_patch(arr: np.ndarray, center, size: int) -> np.ndarray:
    y, x = map(int, center)
    r = size // 2
    if size % 2 == 0:
        return arr[y-r:y+r, x-r:x+r]
    return arr[y-r:y+r+1, x-r:x+r+1]


def avg_pool_matrix(matrix: np.ndarray, out_size: int) -> np.ndarray:
    x = torch.from_numpy(matrix.astype(np.float32))[None, None]
    y = F.adaptive_avg_pool2d(x, (out_size, out_size))
    return y[0, 0].numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, 1e-12))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def normalized_mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean() / 255.0)


def sample_candidates(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    ids = np.linspace(0, len(points) - 1, limit).astype(int)
    return points[ids]


def choose_same_class_pair(image: np.ndarray, mask: np.ndarray, class_id: int,
                           patch_size: int, candidate_limit: int):
    """
    Choose a representative A/B pair:
    - both are fully inside the same class;
    - high-resolution pixel matrices differ;
    - coarse 3x3 pooled matrices are relatively similar;
    - patches are spatially separated.

    This is an illustrative pair selected by an explicit rule, not an average result.
    """
    pts = valid_centers(mask, class_id, patch_size)
    pts = sample_candidates(pts, candidate_limit)
    if len(pts) < 2:
        return None

    matrices = []
    coarse = []
    for p in pts:
        patch = extract_patch(image, p, patch_size)
        lum = luminance(patch)
        matrices.append(lum)
        coarse.append(avg_pool_matrix(lum, 3))
    matrices = np.stack(matrices)
    coarse = np.stack(coarse)

    best = None
    h, w = mask.shape
    min_sep = min(h, w) * 0.25

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            spatial_sep = float(np.linalg.norm(pts[i] - pts[j]))
            if spatial_sep < min_sep:
                continue

            high_mae = normalized_mae(matrices[i], matrices[j])
            low_mae = normalized_mae(coarse[i], coarse[j])
            high_cos = cosine(matrices[i], matrices[j])
            low_cos = cosine(coarse[i], coarse[j])

            # Favor a visible high-resolution difference that collapses after pooling.
            score = (high_mae - low_mae) + 0.5 * (low_cos - high_cos)
            if best is None or score > best["score"]:
                best = {
                    "a": tuple(map(int, pts[i])),
                    "b": tuple(map(int, pts[j])),
                    "score": score,
                    "high_mae": high_mae,
                    "low_mae": low_mae,
                    "high_cos": high_cos,
                    "low_cos": low_cos,
                }
    return best


def choose_control_patch(image: np.ndarray, mask: np.ndarray, a_center,
                         target_class_id: int, patch_size: int, candidate_limit: int):
    """
    Choose C from a different class whose coarse appearance differs from A.
    """
    a_lum = luminance(extract_patch(image, a_center, patch_size))
    a_coarse = avg_pool_matrix(a_lum, 3)

    best = None
    for class_id in range(1, len(ADE6_NAMES)):
        if class_id == target_class_id:
            continue
        pts = valid_centers(mask, class_id, patch_size)
        pts = sample_candidates(pts, candidate_limit)
        for p in pts:
            lum = luminance(extract_patch(image, p, patch_size))
            c = avg_pool_matrix(lum, 3)
            d = normalized_mae(a_coarse, c)
            if best is None or d > best["distance"]:
                best = {
                    "center": tuple(map(int, p)),
                    "class_id": class_id,
                    "distance": d,
                }

    # If no foreground control exists, use "other".
    if best is None:
        pts = valid_centers(mask, 0, patch_size)
        pts = sample_candidates(pts, candidate_limit)
        if len(pts):
            best = {"center": tuple(map(int, pts[0])), "class_id": 0, "distance": 0.0}
    return best


def auto_select_image(data_root: Path, img_size: int, scan_limit: int,
                      class_id: int, patch_size: int, candidate_limit: int):
    image_dir = data_root / "images" / "validation"
    names = sorted(p.name for p in image_dir.glob("*.jpg"))[:scan_limit]

    best = None
    for index, name in enumerate(names, 1):
        try:
            image, mask, _, _ = load_resized_image_and_mask(data_root, name, img_size)
            pair = choose_same_class_pair(
                image, mask, class_id, patch_size, candidate_limit
            )
            if pair is None:
                continue
            coverage = float((mask == class_id).mean())
            # Prefer a strong commonality/specificity contrast and enough target area.
            total_score = pair["score"] + 0.1 * coverage
            if best is None or total_score > best["total_score"]:
                best = {
                    "image_name": name,
                    "pair": pair,
                    "total_score": total_score,
                }
        except Exception:
            continue

        if index % 50 == 0:
            print(f"[scan] {index}/{len(names)}")

    if best is None:
        raise RuntimeError(
            f"No suitable image found for class '{ADE6_NAMES[class_id]}'. "
            f"Try a larger --scan_limit or a smaller --patch_size."
        )
    return best


def load_model(checkpoint: Path, device: torch.device):
    model = SceneSegNet(num_classes=6, pretrained_backbone=False)
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, ckpt


@torch.inference_mode()
def extract_model_features(model: SceneSegNet, image: np.ndarray, device: torch.device):
    x = TF.to_tensor(Image.fromarray(image))
    x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)[None].to(device)

    low, high = model.encoder(x)
    aspp = model.aspp(high)
    high_up = F.interpolate(aspp, size=low.shape[-2:], mode="bilinear", align_corners=False)
    low_proj = model.low_project(low)
    decoder = model.decoder(torch.cat([low_proj, high_up], dim=1))
    cbam = model.cbam(decoder)

    return {
        "low": low,
        "high": high,
        "aspp": aspp,
        "low_project": low_proj,
        "decoder": decoder,
        "cbam": cbam,
    }


def pooled_feature_vector(feature: torch.Tensor, center, image_size: int,
                          patch_size_in_image: int) -> np.ndarray:
    """
    Average the feature cells corresponding to the image patch.
    """
    y, x = center
    _, c, h, w = feature.shape

    fy0 = int(np.floor((y - patch_size_in_image / 2) * h / image_size))
    fy1 = int(np.ceil((y + patch_size_in_image / 2) * h / image_size))
    fx0 = int(np.floor((x - patch_size_in_image / 2) * w / image_size))
    fx1 = int(np.ceil((x + patch_size_in_image / 2) * w / image_size))

    fy0, fy1 = max(0, fy0), min(h, max(fy0 + 1, fy1))
    fx0, fx1 = max(0, fx0), min(w, max(fx0 + 1, fx1))

    vec = feature[0, :, fy0:fy1, fx0:fx1].mean(dim=(1, 2))
    return vec.detach().float().cpu().numpy()


def draw_numeric_matrix(ax, matrix: np.ndarray, title: str, fontsize: int = 6):
    ax.imshow(matrix, cmap="gray", vmin=0, vmax=255)
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            value = int(round(float(matrix[y, x])))
            ax.text(
                x, y, str(value),
                ha="center", va="center",
                fontsize=fontsize,
                color="white" if value < 120 else "black",
            )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def save_matrix_csv(matrix: np.ndarray, path: Path):
    np.savetxt(path, np.round(matrix).astype(int), fmt="%d", delimiter=",")


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    matrix_dir = out_dir / "matrices"
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_dir.mkdir(parents=True, exist_ok=True)

    class_id = ADE6_NAMES.index(args.class_name)

    if args.image_name:
        image_name = args.image_name
        image, mask, image_path, mask_path = load_resized_image_and_mask(
            data_root, image_name, args.img_size
        )
        pair = choose_same_class_pair(
            image, mask, class_id, args.patch_size, args.candidate_limit
        )
        if pair is None:
            raise RuntimeError("The selected image does not contain two valid interior patches.")
    else:
        selected = auto_select_image(
            data_root, args.img_size, args.scan_limit,
            class_id, args.patch_size, args.candidate_limit
        )
        image_name = selected["image_name"]
        pair = selected["pair"]
        image, mask, image_path, mask_path = load_resized_image_and_mask(
            data_root, image_name, args.img_size
        )

    control = choose_control_patch(
        image, mask, pair["a"], class_id,
        args.patch_size, args.candidate_limit
    )
    if control is None:
        raise RuntimeError("Could not find a valid cross-class control patch.")

    centers = {
        "A": pair["a"],
        "B": pair["b"],
        "C": control["center"],
    }
    class_ids = {
        "A": class_id,
        "B": class_id,
        "C": control["class_id"],
    }

    print(f"[image] {image_name}")
    print(f"[A] {centers['A']} class={ADE6_NAMES[class_ids['A']]}")
    print(f"[B] {centers['B']} class={ADE6_NAMES[class_ids['B']]}")
    print(f"[C] {centers['C']} class={ADE6_NAMES[class_ids['C']]}")

    # ------------------------------------------------------------------
    # Selected regions overview
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image)
    marker_specs = {"A": ("o", "A"), "B": ("s", "B"), "C": ("^", "C")}
    for key, center in centers.items():
        y, x = center
        axes[0].scatter(x, y, s=100, marker=marker_specs[key][0], edgecolors="black")
        axes[0].text(x + 6, y - 6, key, fontsize=14, weight="bold")
    axes[0].set_title(f"Selected regions — {image_name}")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="tab10", vmin=0, vmax=5)
    for key, center in centers.items():
        y, x = center
        axes[1].scatter(x, y, s=100, marker=marker_specs[key][0], edgecolors="black")
        axes[1].text(x + 6, y - 6, key, fontsize=14, weight="bold")
    axes[1].set_title(
        f"A/B: {args.class_name}; C: {ADE6_NAMES[class_ids['C']]}"
    )
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "selected_regions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Pixel matrices at multiple resolutions
    # ------------------------------------------------------------------
    base = args.patch_size
    scales = [base]
    for s in [base // 2, base // 4, 1]:
        if s >= 1 and s not in scales:
            scales.append(s)

    lum_mats = {}
    for key, center in centers.items():
        patch = extract_patch(image, center, base)
        lum_mats[key] = luminance(patch)

    # A, B, |A-B| numeric matrices across resolutions.
    fig, axes = plt.subplots(3, len(scales), figsize=(4.2 * len(scales), 11))
    if len(scales) == 1:
        axes = np.asarray(axes)[:, None]

    for col, size in enumerate(scales):
        a = avg_pool_matrix(lum_mats["A"], size)
        b = avg_pool_matrix(lum_mats["B"], size)
        d = np.abs(a - b)

        font = 6 if size >= 10 else 8 if size >= 5 else 12
        draw_numeric_matrix(
            axes[0, col], a,
            f"A: {args.class_name}, {size}×{size}", font
        )
        draw_numeric_matrix(
            axes[1, col], b,
            f"B: {args.class_name}, {size}×{size}", font
        )
        draw_numeric_matrix(
            axes[2, col], d,
            f"|A−B|, {size}×{size}", font
        )

        save_matrix_csv(a, matrix_dir / f"A_{size}x{size}.csv")
        save_matrix_csv(b, matrix_dir / f"B_{size}x{size}.csv")
        save_matrix_csv(d, matrix_dir / f"absdiff_AB_{size}x{size}.csv")

    fig.suptitle(
        "Same-class sky patches: local differences shrink after average pooling",
        fontsize=15
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pixel_numeric_matrices.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # A/B/C patch thumbnails.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, key in zip(axes, ["A", "B", "C"]):
        patch = extract_patch(image, centers[key], base)
        ax.imshow(patch)
        ax.set_title(f"{key}: {ADE6_NAMES[class_ids[key]]}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "patch_thumbnails.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Similarity across resolutions
    # ------------------------------------------------------------------
    pixel_rows = []
    for size in scales:
        a = avg_pool_matrix(lum_mats["A"], size)
        b = avg_pool_matrix(lum_mats["B"], size)
        c = avg_pool_matrix(lum_mats["C"], size)

        for pair_name, x, y in [
            ("A-B same class", a, b),
            ("A-C different class", a, c),
        ]:
            pixel_rows.append({
                "resolution": f"{size}x{size}",
                "cells_per_side": size,
                "pair": pair_name,
                "cosine_similarity": cosine(x, y),
                "pearson_correlation": pearson(x, y),
                "normalized_mae": normalized_mae(x, y),
            })

    with (out_dir / "pixel_similarity_by_resolution.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(pixel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pixel_rows)

    # Plot same-class and cross-class cosine similarity.
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for pair_name in ["A-B same class", "A-C different class"]:
        rows = [r for r in pixel_rows if r["pair"] == pair_name]
        ax.plot(
            [r["cells_per_side"] for r in rows],
            [r["cosine_similarity"] for r in rows],
            marker="o",
            label=pair_name,
        )
    ax.set_xscale("log", base=2)
    ax.invert_xaxis()
    ax.set_xticks(scales, [f"{s}×{s}" for s in scales])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Matrix resolution after average pooling")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Pixel similarity as local details are progressively removed")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pixel_similarity_by_resolution.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Real current-model feature similarities
    # ------------------------------------------------------------------
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)

    model, ckpt = load_model(Path(args.checkpoint), device)
    features = extract_model_features(model, image, device)

    feature_rows = []
    for layer_name, feat in features.items():
        vecs = {
            key: pooled_feature_vector(
                feat, centers[key], args.img_size, args.patch_size
            )
            for key in centers
        }
        feature_rows.append({
            "layer": layer_name,
            "spatial_size": f"{feat.shape[-2]}x{feat.shape[-1]}",
            "AB_same_class_cosine": cosine(vecs["A"], vecs["B"]),
            "AC_cross_class_cosine": cosine(vecs["A"], vecs["C"]),
            "semantic_margin": cosine(vecs["A"], vecs["B"]) - cosine(vecs["A"], vecs["C"]),
        })

    with (out_dir / "model_feature_similarity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(feature_rows[0].keys()))
        writer.writeheader()
        writer.writerows(feature_rows)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(feature_rows))
    width = 0.36
    ax.bar(
        x - width / 2,
        [r["AB_same_class_cosine"] for r in feature_rows],
        width,
        label="A-B same class",
    )
    ax.bar(
        x + width / 2,
        [r["AC_cross_class_cosine"] for r in feature_rows],
        width,
        label="A-C different class",
    )
    ax.set_xticks(x, [r["layer"] for r in feature_rows], rotation=25)
    ax.set_ylim(-1, 1.05)
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Similarity through the actual SceneSeg-Net forward path")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_feature_similarity.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Text report
    # ------------------------------------------------------------------
    checkpoint_epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    checkpoint_metric = ckpt.get("best_metric") if isinstance(ckpt, dict) else None

    report_lines = [
        f"image={image_name}",
        f"checkpoint={args.checkpoint}",
        f"checkpoint_epoch={checkpoint_epoch}",
        f"checkpoint_best_metric={checkpoint_metric}",
        f"A_center={centers['A']}, class={ADE6_NAMES[class_ids['A']]}",
        f"B_center={centers['B']}, class={ADE6_NAMES[class_ids['B']]}",
        f"C_center={centers['C']}, class={ADE6_NAMES[class_ids['C']]}",
        "",
        "PIXEL SIMILARITY BY RESOLUTION",
    ]
    for r in pixel_rows:
        report_lines.append(
            f"{r['resolution']:>6} | {r['pair']:<23} | "
            f"cos={r['cosine_similarity']:.4f} | "
            f"corr={r['pearson_correlation']:.4f} | "
            f"nMAE={r['normalized_mae']:.4f}"
        )

    report_lines += ["", "CURRENT MODEL FEATURE SIMILARITY"]
    for r in feature_rows:
        report_lines.append(
            f"{r['layer']:<12} {r['spatial_size']:<8} | "
            f"AB={r['AB_same_class_cosine']:.4f} | "
            f"AC={r['AC_cross_class_cosine']:.4f} | "
            f"margin={r['semantic_margin']:+.4f}"
        )

    report_lines += [
        "",
        "HOW TO READ",
        "1. A/B are the same semantic class but come from different image regions.",
        "2. At high resolution, local texture/illumination/cloud details can lower A/B similarity.",
        "3. Average pooling suppresses high-frequency details; if A/B similarity increases,",
        "   the remaining coarse signal better reflects class commonality.",
        "4. Model feature similarity shows whether the current network preserves local",
        "   specificity at shallow layers and forms stronger semantic commonality later.",
        "5. This single pair is an illustration. Use dataset-wide statistics for a formal claim.",
    ]

    (out_dir / "report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    metadata = {
        "image": str(image_path),
        "mask": str(mask_path),
        "class_name": args.class_name,
        "patch_size": args.patch_size,
        "centers": centers,
        "class_ids": class_ids,
        "pair_selection": pair,
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_best_metric": checkpoint_metric,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nDone.")
    print("Main files:")
    for name in [
        "selected_regions.png",
        "pixel_numeric_matrices.png",
        "pixel_similarity_by_resolution.csv",
        "pixel_similarity_by_resolution.png",
        "model_feature_similarity.csv",
        "model_feature_similarity.png",
        "report.txt",
    ]:
        print(out_dir / name)


if __name__ == "__main__":
    main()
