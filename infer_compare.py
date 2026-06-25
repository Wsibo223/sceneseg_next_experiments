from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode

from src.ade20k import get_task_spec
from src.models import MODEL_INFO, build_model
from src.transforms import IMAGENET_MEAN, IMAGENET_STD

PALETTE6 = np.array([
    [0, 0, 0], [76, 140, 184], [174, 174, 174], [31, 143, 39], [112, 255, 0], [137, 68, 143]
], dtype=np.uint8)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["ade20k6", "ade20k150"], required=True)
    p.add_argument("--checkpoints", nargs="+", required=True, help="model=path pairs")
    p.add_argument("--input_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--img_size", type=int, default=384)
    return p.parse_args()


def colorize(mask: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 6:
        return PALETTE6[mask]
    rng = np.random.default_rng(2026)
    palette = rng.integers(0, 256, size=(num_classes, 3), dtype=np.uint8)
    return palette[mask]


def main():
    args = parse_args()
    spec = get_task_spec(args.task)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pairs = []
    for item in args.checkpoints:
        name, path = item.split("=", 1)
        model = build_model(name, spec.num_classes, pretrained=False).to(device)
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        pairs.append((name, model))

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
        images.extend(Path(args.input_dir).glob(ext))
    for image_path in sorted(set(images)):
        case_dir = out_root / image_path.stem
        case_dir.mkdir(parents=True, exist_ok=True)
        original = Image.open(image_path).convert("RGB")
        resized = F.resize(original, [args.img_size, args.img_size], InterpolationMode.BILINEAR, antialias=True)
        tensor = F.normalize(F.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
        original.save(case_dir / "00_original.png")
        panels = [("Original", np.asarray(resized))]
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            for idx, (name, model) in enumerate(pairs, start=1):
                logits = model(tensor)
                mask = logits.argmax(1)[0].cpu().numpy()
                rgb = colorize(mask, spec.num_classes)
                Image.fromarray(rgb).save(case_dir / f"{idx:02d}_{name}_mask.png")
                overlay = (0.55 * np.asarray(resized) + 0.45 * rgb).clip(0, 255).astype(np.uint8)
                Image.fromarray(overlay).save(case_dir / f"{idx:02d}_{name}_overlay.png")
                panels.append((MODEL_INFO[name].display_name, overlay))
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), dpi=160)
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, image) in zip(axes, panels):
            ax.imshow(image)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(case_dir / "comparison_overlay.png", bbox_inches="tight")
        plt.close(fig)
        (case_dir / "models.json").write_text(
            json.dumps([{"key": n, **MODEL_INFO[n].__dict__} for n, _ in pairs], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved {case_dir}")


if __name__ == "__main__":
    main()
