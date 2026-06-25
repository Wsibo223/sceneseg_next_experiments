#!/usr/bin/env python3
"""
Visualize SceneSeg-RABNet intermediate features on the EXACT image and regions
used by the grayscale commonality/specificity experiment.

Default image:
    ADE_val_00000002.jpg

Default region centers on the 384x384 resized image:
    A = (y=9,   x=247), class sky
    B = (y=126, x=211), class sky
    C = (y=280, x=13),  class tree_plant

The script extracts real intermediate tensors from the trained model and saves:

1. selected_regions_exact.png
2. semantic_feature_pipeline.png
3. region_branch_features.png
4. boundary_branch_features.png
5. feature_similarity_same_regions.csv
6. feature_similarity_same_regions.png
7. region_values_at_centers.csv
8. report.txt

Recommended command:
CUDA_VISIBLE_DEVICES=1 python visualize_rabnet_same_regions.py \
  --data_root data/ADEChallengeData2016 \
  --checkpoint runs/ade20k6_rabnet/final_seed2026/best.pt \
  --out_dir outputs/rabnet_same_regions \
  --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ade20k import ADE6_LUT, ADE6_NAMES  # noqa: E402
from src.sceneseg_rabnet import SceneSegRABNet  # noqa: E402
from src.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


CLASS_COLORS = np.array(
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

POINT_STYLE = {
    "A": {"color": "#1f9ed1", "marker": "o"},
    "B": {"color": "#ff7f0e", "marker": "s"},
    "C": {"color": "#2ca02c", "marker": "^"},
}


def parse_center(value: str) -> tuple[int, int]:
    try:
        y, x = value.split(",")
        return int(y), int(x)
    except Exception as exc:
        raise argparse.ArgumentTypeError(
            "Center must be written as y,x, for example 9,247."
        ) from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", default="outputs/rabnet_same_regions")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image_name", default="ADE_val_00000002.jpg")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument(
        "--coord_reference_size",
        type=int,
        default=384,
        help="The A/B/C coordinates below are defined on this reference size.",
    )
    p.add_argument("--a", type=parse_center, default=(9, 247))
    p.add_argument("--b", type=parse_center, default=(126, 211))
    p.add_argument("--c", type=parse_center, default=(280, 13))
    p.add_argument("--patch_size", type=int, default=12)
    p.add_argument("--pca_sample", type=int, default=4096)
    p.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
    )
    return p.parse_args()


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_image_and_mask(
    data_root: Path,
    image_name: str,
    size: int,
) -> tuple[np.ndarray, np.ndarray, Path, Path]:
    image_path = data_root / "images" / "validation" / image_name
    mask_path = (
        data_root
        / "annotations"
        / "validation"
        / f"{Path(image_name).stem}.png"
    )
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image = Image.open(image_path).convert("RGB")
    raw_mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
    mapped_mask = ADE6_LUT[raw_mask]

    image = image.resize((size, size), Image.Resampling.BILINEAR)
    mask = Image.fromarray(mapped_mask).resize(
        (size, size), Image.Resampling.NEAREST
    )
    return (
        np.asarray(image),
        np.asarray(mask, dtype=np.uint8),
        image_path,
        mask_path,
    )


def make_input_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = Image.fromarray(image_rgb)
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
    return tensor.unsqueeze(0)


def scale_center(
    center: tuple[int, int],
    source_size: int,
    target_size: int,
) -> tuple[int, int]:
    if source_size == target_size:
        return center
    y, x = center
    scale = target_size / float(source_size)
    return int(round(y * scale)), int(round(x * scale))


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def amp_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type=device.type,
        enabled=enabled,
        dtype=dtype,
    )


def build_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SceneSegRABNet, dict]:
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    args = checkpoint.get("args", {}) or {}
    model = SceneSegRABNet(
        num_classes=6,
        pretrained_backbone=False,
        propagation_steps=int(args.get("propagation_steps", 4)),
        max_region_scale=float(args.get("max_region_scale", 0.50)),
        max_boundary_scale=float(args.get("max_boundary_scale", 0.50)),
        initial_boundary_scale=float(
            args.get("initial_boundary_scale", 0.10)
        ),
    )

    state = checkpoint.get("model", checkpoint)
    if any(key.startswith("module.") for key in state):
        state = {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state.items()
        }

    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not exactly match SceneSeg-RABNet.\n"
            f"Missing: {incompatible.missing_keys[:12]}\n"
            f"Unexpected: {incompatible.unexpected_keys[:12]}"
        )

    model.set_semantic_frozen(True)
    model.to(device).eval()
    metadata = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "best_metric": checkpoint.get("best_metric"),
        "args": args,
    }
    return model, metadata


def register_feature_hooks(
    model: SceneSegRABNet,
    cache: dict[str, torch.Tensor],
):
    def save(name: str) -> Callable:
        def hook(_module, _inputs, output):
            cache[name] = output.detach()
        return hook

    handles = [
        model.backbone.layer1.register_forward_hook(save("shallow")),
        model.backbone.layer2.register_forward_hook(save("mid")),
        model.semantic_head[0].register_forward_hook(save("semantic")),
    ]
    return handles


def normalize_scalar_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros_like(array)
    lo, hi = np.percentile(array[finite], [1, 99])
    if hi <= lo + 1e-8:
        return np.zeros_like(array)
    return np.clip((array - lo) / (hi - lo), 0.0, 1.0)


def tensor_scalar_map(
    tensor: torch.Tensor,
    reduction: str = "mean",
) -> np.ndarray:
    x = tensor.detach().float()[0]
    if x.ndim == 3:
        if reduction == "mean":
            x = x.mean(dim=0)
        elif reduction == "max":
            x = x.max(dim=0).values
        elif reduction == "l2":
            x = torch.linalg.vector_norm(x, dim=0)
        elif reduction == "centered_l1":
            x = x - x.mean(dim=0, keepdim=True)
            x = x.abs().mean(dim=0)
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")
    return x.cpu().numpy()


def upsample_array(
    array: np.ndarray,
    size: int,
    mode: str = "bilinear",
) -> np.ndarray:
    tensor = torch.from_numpy(array.astype(np.float32))
    if tensor.ndim == 2:
        tensor = tensor[None, None]
        output = F.interpolate(
            tensor,
            size=(size, size),
            mode=mode,
            align_corners=False if mode != "nearest" else None,
        )[0, 0]
    elif tensor.ndim == 3:
        tensor = tensor.permute(2, 0, 1)[None]
        output = F.interpolate(
            tensor,
            size=(size, size),
            mode=mode,
            align_corners=False if mode != "nearest" else None,
        )[0].permute(1, 2, 0)
    else:
        raise ValueError("Array must be HxW or HxWxC.")
    return output.numpy()


def feature_to_pca_rgb(
    feature: torch.Tensor,
    sample_limit: int = 4096,
) -> np.ndarray:
    """Convert a CxHxW feature tensor to an HxWx3 PCA visualization."""
    x = feature.detach().float()[0].permute(1, 2, 0)
    h, w, c = x.shape
    flat = x.reshape(-1, c).cpu().numpy().astype(np.float64)

    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    standardized = (flat - mean) / np.maximum(std, 1e-6)

    rng = np.random.default_rng(2026)
    if len(standardized) > sample_limit:
        indices = rng.choice(
            len(standardized), size=sample_limit, replace=False
        )
        sample = standardized[indices]
    else:
        sample = standardized

    try:
        _, _, vt = np.linalg.svd(sample, full_matrices=False)
        basis = vt[: min(3, c)].T
        projected = standardized @ basis
    except np.linalg.LinAlgError:
        projected = standardized[:, : min(3, c)]

    if projected.shape[1] < 3:
        projected = np.pad(
            projected,
            ((0, 0), (0, 3 - projected.shape[1])),
            mode="constant",
        )

    projected = projected[:, :3].reshape(h, w, 3)
    result = np.zeros_like(projected, dtype=np.float32)
    for channel in range(3):
        values = projected[..., channel]
        lo, hi = np.percentile(values, [1, 99])
        if hi > lo + 1e-8:
            result[..., channel] = np.clip(
                (values - lo) / (hi - lo), 0.0, 1.0
            )
    return result


def overlay_points(
    ax,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    image_size: int,
    show_boxes: bool = True,
):
    half = patch_size / 2.0
    for name, (y, x) in centers.items():
        style = POINT_STYLE[name]
        ax.scatter(
            [x],
            [y],
            s=125,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="black",
            linewidth=1.5,
            zorder=8,
        )
        ax.text(
            x + 5,
            y - 6,
            name,
            fontsize=13,
            fontweight="bold",
            color="black",
            zorder=9,
        )
        if show_boxes:
            ax.add_patch(
                Rectangle(
                    (x - half, y - half),
                    patch_size,
                    patch_size,
                    fill=False,
                    edgecolor=style["color"],
                    linewidth=2.0,
                    zorder=7,
                )
            )
    ax.set_xlim(0, image_size - 1)
    ax.set_ylim(image_size - 1, 0)


def show_rgb(
    ax,
    image: np.ndarray,
    title: str,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
):
    ax.imshow(image)
    overlay_points(ax, centers, patch_size, image.shape[0])
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")


def show_scalar(
    ax,
    array: np.ndarray,
    title: str,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    image_size: int,
    cmap: str = "viridis",
    fixed_range: tuple[float, float] | None = None,
):
    array = upsample_array(array, image_size)
    if fixed_range is None:
        shown = normalize_scalar_map(array)
        im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=1)
    else:
        im = ax.imshow(
            array,
            cmap=cmap,
            vmin=fixed_range[0],
            vmax=fixed_range[1],
        )
    overlay_points(ax, centers, patch_size, image_size)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    return im


def feature_roi_vector(
    feature: torch.Tensor,
    center: tuple[int, int],
    patch_size: int,
    image_size: int,
) -> np.ndarray:
    """Average the exact input-space patch after mapping it to a feature map."""
    x = feature.detach().float()[0]
    _, h, w = x.shape
    y, x_center = center
    half = patch_size / 2.0

    y0 = int(math.floor((y - half) * h / image_size))
    y1 = int(math.ceil((y + half) * h / image_size))
    x0 = int(math.floor((x_center - half) * w / image_size))
    x1 = int(math.ceil((x_center + half) * w / image_size))

    y0 = min(max(y0, 0), h - 1)
    x0 = min(max(x0, 0), w - 1)
    y1 = min(max(y1, y0 + 1), h)
    x1 = min(max(x1, x0 + 1), w)

    crop = x[:, y0:y1, x0:x1]
    return crop.mean(dim=(1, 2)).cpu().numpy().astype(np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denominator)


def sample_scalar_at_center(
    scalar: torch.Tensor,
    center: tuple[int, int],
    image_size: int,
) -> float:
    x = scalar.detach().float()
    if x.ndim == 4:
        x = x[0]
    if x.ndim == 3:
        x = x.mean(dim=0)
    h, w = x.shape[-2:]
    y, x_center = center
    yy = min(max(int(round(y * h / image_size)), 0), h - 1)
    xx = min(
        max(int(round(x_center * w / image_size)), 0), w - 1
    )
    return float(x[yy, xx].item())


def save_selected_regions(
    output_path: Path,
    image: np.ndarray,
    mask: np.ndarray,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    show_rgb(
        axes[0],
        image,
        "Selected regions — original image",
        centers,
        patch_size,
    )
    show_rgb(
        axes[1],
        mask_to_rgb(mask),
        "Ground truth: A/B = sky, C = tree_plant",
        centers,
        patch_size,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_semantic_overview(
    output_path: Path,
    image: np.ndarray,
    mask: np.ndarray,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    cache: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
    image_size: int,
    pca_sample: int,
):
    baseline_pred = (
        outputs["baseline_logits"].argmax(dim=1)[0].cpu().numpy()
    )
    region_pred = (
        outputs["region_logits"].argmax(dim=1)[0].cpu().numpy()
    )
    final_pred = outputs["logits"].argmax(dim=1)[0].cpu().numpy()

    shallow_rgb = upsample_array(
        feature_to_pca_rgb(cache["shallow"], pca_sample), image_size
    )
    mid_rgb = upsample_array(
        feature_to_pca_rgb(cache["mid"], pca_sample), image_size
    )
    semantic_rgb = upsample_array(
        feature_to_pca_rgb(cache["semantic"], pca_sample), image_size
    )

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    panels = [
        (image, "Input image"),
        (mask_to_rgb(mask), "Ground truth"),
        (shallow_rgb, "Shallow appearance feature (PCA)"),
        (mid_rgb, "Mid-level structure feature (PCA)"),
        (semantic_rgb, "High-level semantic feature (PCA)"),
        (mask_to_rgb(baseline_pred), "Coarse semantic prediction"),
        (mask_to_rgb(region_pred), "After region branch"),
        (mask_to_rgb(final_pred), "Final prediction"),
    ]
    for ax, (panel, title) in zip(axes.flat, panels):
        show_rgb(ax, panel, title, centers, patch_size)
    fig.suptitle(
        "Same image and same A/B/C regions across the model pipeline",
        fontsize=17,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_region_branch_figure(
    output_path: Path,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    outputs: dict[str, torch.Tensor],
    image_size: int,
):
    coarse_sky = outputs["coarse_probability_low"][0, 1].cpu().numpy()
    propagated_sky = (
        outputs["propagated_probability"][0, 1].cpu().numpy()
    )
    region_residual = tensor_scalar_map(
        outputs["region_residual_low"], reduction="centered_l1"
    )

    maps = [
        (
            tensor_scalar_map(outputs["seed_probability"]),
            "Semantic seed probability",
            "magma",
            (0.0, 1.0),
        ),
        (
            tensor_scalar_map(outputs["seed_anchor"]),
            "Reliable seed anchor",
            "magma",
            (0.0, 1.0),
        ),
        (
            tensor_scalar_map(
                outputs["affinity_probability"], reduction="mean"
            ),
            "Mean 8-neighbor affinity",
            "viridis",
            (0.0, 1.0),
        ),
        (
            tensor_scalar_map(
                outputs["effective_affinity"], reduction="mean"
            ),
            "Boundary-gated effective affinity",
            "viridis",
            (0.0, 1.0),
        ),
        (coarse_sky, "Sky probability before propagation", "Blues", (0.0, 1.0)),
        (
            propagated_sky,
            "Sky probability after propagation",
            "Blues",
            (0.0, 1.0),
        ),
        (
            tensor_scalar_map(outputs["correction_gate"]),
            "Interior correction gate",
            "cividis",
            (0.0, 1.0),
        ),
        (
            region_residual,
            "Region residual magnitude",
            "inferno",
            None,
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, (array, title, cmap, value_range) in zip(axes.flat, maps):
        show_scalar(
            ax,
            array,
            title,
            centers,
            patch_size,
            image_size,
            cmap,
            value_range,
        )
    fig.suptitle(
        "Region branch: seeds → affinity → boundary-aware propagation",
        fontsize=17,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_boundary_branch_figure(
    output_path: Path,
    image: np.ndarray,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    outputs: dict[str, torch.Tensor],
    image_size: int,
):
    appearance = tensor_scalar_map(
        outputs["appearance_contrast"], reduction="max"
    )
    structure = tensor_scalar_map(
        outputs["structure_contrast"], reduction="max"
    )
    semantic = tensor_scalar_map(
        outputs["semantic_contrast"], reduction="max"
    )
    barrier = tensor_scalar_map(
        outputs["directional_barrier_probability"], reduction="max"
    )
    boundary = tensor_scalar_map(outputs["scalar_boundary_probability"])
    boundary_residual = tensor_scalar_map(
        outputs["boundary_residual_full"],
        reduction="centered_l1",
    )

    final_prediction = (
        outputs["logits"].argmax(dim=1)[0].cpu().numpy()
    )

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    scalar_maps = [
        (appearance, "Appearance bilateral contrast", "inferno", None),
        (structure, "Structure bilateral contrast", "inferno", None),
        (semantic, "Semantic bilateral contrast", "inferno", None),
        (barrier, "Max directional barrier", "magma", (0.0, 1.0)),
        (boundary, "Final boundary probability", "magma", (0.0, 1.0)),
        (
            boundary_residual,
            "Boundary residual magnitude",
            "inferno",
            None,
        ),
    ]
    for ax, (array, title, cmap, value_range) in zip(
        axes.flat[:6], scalar_maps
    ):
        show_scalar(
            ax,
            array,
            title,
            centers,
            patch_size,
            image_size,
            cmap,
            value_range,
        )

    show_rgb(
        axes.flat[6],
        mask_to_rgb(final_prediction),
        "Final segmentation",
        centers,
        patch_size,
    )

    boundary_full = upsample_array(boundary, image_size)
    overlay = image.astype(np.float32).copy()
    boundary_mask = boundary_full > 0.5
    overlay[boundary_mask] = (
        0.35 * overlay[boundary_mask]
        + 0.65 * np.array([255, 40, 40], dtype=np.float32)
    )
    show_rgb(
        axes.flat[7],
        overlay.astype(np.uint8),
        "Predicted boundary overlay",
        centers,
        patch_size,
    )

    fig.suptitle(
        "Boundary branch: two-sided contrast → directional barrier → local correction",
        fontsize=17,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_similarity_results(
    output_csv: Path,
    output_png: Path,
    centers: dict[str, tuple[int, int]],
    patch_size: int,
    image_size: int,
    cache: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
):
    layers = {
        "Shallow appearance": cache["shallow"],
        "Mid-level structure": cache["mid"],
        "High-level semantic": cache["semantic"],
        "Boundary feature": outputs["boundary_feature"],
        "Coarse probability": outputs["coarse_probability_low"],
        "Propagated probability": outputs["propagated_probability"],
        "Region logits": outputs["region_logits_low"],
        "Final logits": outputs["logits"],
    }

    rows = []
    for name, feature in layers.items():
        va = feature_roi_vector(
            feature, centers["A"], patch_size, image_size
        )
        vb = feature_roi_vector(
            feature, centers["B"], patch_size, image_size
        )
        vc = feature_roi_vector(
            feature, centers["C"], patch_size, image_size
        )
        ab = cosine(va, vb)
        ac = cosine(va, vc)
        rows.append(
            {
                "layer": name,
                "spatial_size": (
                    f"{feature.shape[-2]}x{feature.shape[-1]}"
                ),
                "AB_same_class_cosine": ab,
                "AC_cross_class_cosine": ac,
                "semantic_margin": ab - ac,
            }
        )

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    x = np.arange(len(rows))
    width = 0.26
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(
        x - width,
        [r["AB_same_class_cosine"] for r in rows],
        width,
        label="A–B: same class",
    )
    ax.bar(
        x,
        [r["AC_cross_class_cosine"] for r in rows],
        width,
        label="A–C: different class",
    )
    ax.bar(
        x + width,
        [r["semantic_margin"] for r in rows],
        width,
        label="Semantic margin",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [r["layer"] for r in rows], rotation=22, ha="right"
    )
    ax.set_ylabel("Cosine similarity / margin")
    ax.set_title(
        "Exact same A/B/C regions across model representations",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return rows


def save_center_values(
    output_csv: Path,
    centers: dict[str, tuple[int, int]],
    outputs: dict[str, torch.Tensor],
    image_size: int,
):
    coarse_confidence = (
        outputs["coarse_probability_low"].max(dim=1, keepdim=True).values
    )
    final_confidence = (
        torch.softmax(outputs["logits"].float(), dim=1)
        .max(dim=1, keepdim=True)
        .values
    )
    mean_affinity = outputs["affinity_probability"].mean(
        dim=1, keepdim=True
    )
    mean_effective_affinity = outputs["effective_affinity"].mean(
        dim=1, keepdim=True
    )
    max_barrier = outputs["directional_barrier_probability"].max(
        dim=1, keepdim=True
    ).values

    region_residual = outputs["region_residual_low"]
    region_residual = (
        region_residual
        - region_residual.mean(dim=1, keepdim=True)
    ).abs().mean(dim=1, keepdim=True)

    boundary_residual = outputs["boundary_residual_full"]
    boundary_residual = (
        boundary_residual
        - boundary_residual.mean(dim=1, keepdim=True)
    ).abs().mean(dim=1, keepdim=True)

    scalar_maps = {
        "coarse_confidence": coarse_confidence,
        "seed_probability": outputs["seed_probability"],
        "seed_anchor": outputs["seed_anchor"],
        "mean_affinity": mean_affinity,
        "mean_effective_affinity": mean_effective_affinity,
        "sky_probability_before": outputs["coarse_probability_low"][:, 1:2],
        "sky_probability_after": outputs["propagated_probability"][:, 1:2],
        "boundary_probability": outputs["scalar_boundary_probability"],
        "max_directional_barrier": max_barrier,
        "correction_gate": outputs["correction_gate"],
        "region_residual_magnitude": region_residual,
        "boundary_residual_magnitude": boundary_residual,
        "final_confidence": final_confidence,
    }

    rows = []
    for name, center in centers.items():
        row = {"region": name, "y": center[0], "x": center[1]}
        for metric, tensor in scalar_maps.items():
            row[metric] = sample_scalar_at_center(
                tensor, center, image_size
            )
        rows.append(row)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    args = parse_args()
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    centers = {
        "A": scale_center(
            args.a, args.coord_reference_size, args.img_size
        ),
        "B": scale_center(
            args.b, args.coord_reference_size, args.img_size
        ),
        "C": scale_center(
            args.c, args.coord_reference_size, args.img_size
        ),
    }

    image, mask, image_path, mask_path = load_image_and_mask(
        Path(args.data_root), args.image_name, args.img_size
    )
    model, metadata = build_model_from_checkpoint(
        Path(args.checkpoint), device
    )

    input_tensor = make_input_tensor(image).to(device)
    cache: dict[str, torch.Tensor] = {}
    handles = register_feature_hooks(model, cache)

    with torch.inference_mode():
        with amp_context(device, args.precision):
            outputs = model(input_tensor, return_aux=True)

    for handle in handles:
        handle.remove()

    required = {"shallow", "mid", "semantic"}
    missing = required.difference(cache)
    if missing:
        raise RuntimeError(f"Feature hooks did not capture: {missing}")

    outputs = {
        key: value.detach().float().cpu()
        if isinstance(value, torch.Tensor)
        else value
        for key, value in outputs.items()
    }
    cache = {
        key: value.detach().float().cpu()
        for key, value in cache.items()
    }

    labels = {
        name: int(mask[y, x])
        for name, (y, x) in centers.items()
    }
    print("Exact regions on resized image:")
    for name in ("A", "B", "C"):
        print(
            f"  {name}: center={centers[name]}, "
            f"class={ADE6_NAMES[labels[name]]}"
        )

    save_selected_regions(
        output_dir / "selected_regions_exact.png",
        image,
        mask,
        centers,
        args.patch_size,
    )
    save_semantic_overview(
        output_dir / "semantic_feature_pipeline.png",
        image,
        mask,
        centers,
        args.patch_size,
        cache,
        outputs,
        args.img_size,
        args.pca_sample,
    )
    save_region_branch_figure(
        output_dir / "region_branch_features.png",
        centers,
        args.patch_size,
        outputs,
        args.img_size,
    )
    save_boundary_branch_figure(
        output_dir / "boundary_branch_features.png",
        image,
        centers,
        args.patch_size,
        outputs,
        args.img_size,
    )
    similarity_rows = save_similarity_results(
        output_dir / "feature_similarity_same_regions.csv",
        output_dir / "feature_similarity_same_regions.png",
        centers,
        args.patch_size,
        args.img_size,
        cache,
        outputs,
    )
    center_rows = save_center_values(
        output_dir / "region_values_at_centers.csv",
        centers,
        outputs,
        args.img_size,
    )

    report_lines = [
        f"image={args.image_name}",
        f"image_path={image_path}",
        f"mask_path={mask_path}",
        f"checkpoint={args.checkpoint}",
        f"checkpoint_epoch={metadata.get('epoch')}",
        f"checkpoint_best_metric={metadata.get('best_metric')}",
        f"img_size={args.img_size}",
        f"patch_size={args.patch_size}",
        "",
        "EXACT REGIONS",
    ]
    for name in ("A", "B", "C"):
        report_lines.append(
            f"{name}: center={centers[name]}, "
            f"class={ADE6_NAMES[labels[name]]}"
        )

    report_lines.extend(["", "FEATURE SIMILARITY"])
    for row in similarity_rows:
        report_lines.append(
            f"{row['layer']:24s} {row['spatial_size']:8s} | "
            f"AB={row['AB_same_class_cosine']:.4f} | "
            f"AC={row['AC_cross_class_cosine']:.4f} | "
            f"margin={row['semantic_margin']:+.4f}"
        )

    report_lines.extend(["", "VALUES AT REGION CENTERS"])
    for row in center_rows:
        report_lines.append(
            f"{row['region']}: seed={row['seed_probability']:.4f}, "
            f"anchor={row['seed_anchor']:.4f}, "
            f"affinity={row['mean_affinity']:.4f}, "
            f"effective_affinity={row['mean_effective_affinity']:.4f}, "
            f"boundary={row['boundary_probability']:.4f}, "
            f"final_confidence={row['final_confidence']:.4f}"
        )

    report_lines.extend(
        [
            "",
            "INTERPRETATION",
            "1. A and B are the exact same sky regions used in the grayscale matrix experiment.",
            "2. C is the exact same tree_plant control region.",
            "3. PCA colors are visualization coordinates, not semantic class colors.",
            "4. The quantitative evidence is the A-B vs A-C similarity and semantic margin.",
            "5. Seed/affinity/propagation maps explain the region branch.",
            "6. Bilateral contrast/barrier/boundary maps explain the boundary branch.",
        ]
    )
    (output_dir / "report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "image": args.image_name,
                "checkpoint": metadata,
                "centers": centers,
                "labels": {
                    key: ADE6_NAMES[value]
                    for key, value in labels.items()
                },
                "patch_size": args.patch_size,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nAll outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
