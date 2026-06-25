from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SegTransform:
    def __init__(self, size: int, train: bool) -> None:
        self.size = int(size)
        self.train = train

    def __call__(self, image: Image.Image, mask: Image.Image):
        image = F.resize(image, [self.size, self.size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask = F.resize(mask, [self.size, self.size], interpolation=InterpolationMode.NEAREST)

        if self.train:
            if random.random() < 0.5:
                image = F.hflip(image)
                mask = F.hflip(mask)
            if random.random() < 0.7:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))

        image_t = F.to_tensor(image)
        image_t = F.normalize(image_t, IMAGENET_MEAN, IMAGENET_STD)
        mask_t = torch.from_numpy(np.array(mask, dtype=np.int64, copy=True))
        return image_t, mask_t
