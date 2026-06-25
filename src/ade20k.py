from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

TaskName = Literal["ade20k6", "ade20k150"]

# Official ADE20K 150 semantic classes in train-id order (raw mask ids 1..150).
ADE150_NAMES = [
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed",
    "windowpane", "grass", "cabinet", "sidewalk", "person", "earth", "door",
    "table", "mountain", "plant", "curtain", "chair", "car", "water", "painting",
    "sofa", "shelf", "house", "sea", "mirror", "rug", "field", "armchair",
    "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub", "railing",
    "cushion", "base", "box", "column", "signboard", "chest of drawers", "counter",
    "sand", "sink", "skyscraper", "fireplace", "refrigerator", "grandstand", "path",
    "stairs", "runway", "case", "pool table", "pillow", "screen door", "stairway",
    "river", "bridge", "bookcase", "blind", "coffee table", "toilet", "flower",
    "book", "hill", "bench", "countertop", "stove", "palm", "kitchen island",
    "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel", "bus",
    "towel", "light", "truck", "tower", "chandelier", "awning", "streetlight",
    "booth", "television receiver", "airplane", "dirt track", "apparel", "pole",
    "land", "bannister", "escalator", "ottoman", "bottle", "buffet", "poster",
    "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer",
    "plaything", "swimming pool", "stool", "barrel", "basket", "waterfall", "tent",
    "bag", "minibike", "cradle", "oven", "ball", "food", "step", "tank",
    "trade name", "microwave", "pot", "animal", "bicycle", "lake", "dishwasher",
    "screen", "blanket", "sculpture", "hood", "sconce", "vase", "traffic light",
    "tray", "ashcan", "fan", "pier", "crt screen", "plate", "monitor",
    "bulletin board", "shower", "radiator", "glass", "clock", "flag",
]
assert len(ADE150_NAMES) == 150

ADE6_NAMES = ["other", "sky", "building", "tree_plant", "grass", "road_path"]

# Mapping designed for this project. Unlisted ADE20K categories become "other".
ADE6_GROUPS = {
    "sky": {"sky"},
    "building": {
        "wall", "building", "windowpane", "door", "house", "skyscraper", "tower",
        "hovel", "booth", "awning", "canopy", "column", "railing", "fence",
    },
    "tree_plant": {"tree", "plant", "flower", "palm"},
    "grass": {"grass", "field"},
    "road_path": {
        "road", "sidewalk", "path", "stairs", "stairway", "runway", "dirt track",
        "step", "land",
    },
}


def build_ade6_lut() -> np.ndarray:
    """Create a raw ADE mask-id (0..150) -> project class-id (0..5) LUT."""
    lut = np.zeros(256, dtype=np.uint8)
    target_id = {name: i for i, name in enumerate(ADE6_NAMES)}
    for raw_id, name in enumerate(ADE150_NAMES, start=1):
        mapped = 0
        for group, members in ADE6_GROUPS.items():
            if name in members:
                mapped = target_id[group]
                break
        lut[raw_id] = mapped
    return lut


ADE6_LUT = build_ade6_lut()


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    num_classes: int
    class_names: list[str]
    ignore_index: int


def get_task_spec(task: TaskName) -> TaskSpec:
    if task == "ade20k6":
        return TaskSpec(task, 6, ADE6_NAMES, 255)
    if task == "ade20k150":
        return TaskSpec(task, 150, ADE150_NAMES, 255)
    raise ValueError(f"Unsupported task: {task}")


class ADE20KDataset(Dataset):
    """ADEChallengeData2016 reader supporting both project-6 and official-150 tasks."""

    def __init__(
        self,
        root: str | Path,
        split: Literal["training", "validation"],
        task: TaskName,
        transform: Callable | None = None,
        max_samples: int = 0,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.task = task
        self.transform = transform
        self.image_dir = self.root / "images" / split
        self.mask_dir = self.root / "annotations" / split
        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"ADE20K layout not found under {self.root}. Expected images/{split} and annotations/{split}."
            )
        self.images = sorted(self.image_dir.glob("*.jpg"))
        if max_samples > 0:
            self.images = self.images[:max_samples]
        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.images)

    def _convert_mask(self, raw_mask: np.ndarray) -> np.ndarray:
        if self.task == "ade20k6":
            # Raw 0/unselected classes are intentionally grouped into class 0: other.
            return ADE6_LUT[raw_mask]
        # Official 150-class protocol: raw 0 is ignored, raw ids 1..150 become train ids 0..149.
        out = raw_mask.astype(np.int16) - 1
        out[raw_mask == 0] = 255
        return out.astype(np.uint8)

    def __getitem__(self, index: int):
        image_path = self.images[index]
        mask_path = self.mask_dir / f"{image_path.stem}.png"
        image = Image.open(image_path).convert("RGB")
        raw_mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
        mask = Image.fromarray(self._convert_mask(raw_mask), mode="L")
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            image = torch.from_numpy(np.asarray(image).transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        return image, mask, image_path.name
