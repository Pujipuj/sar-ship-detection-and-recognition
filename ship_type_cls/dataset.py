from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


def build_ship_type_transform(image_size: int, train: bool, augment_profile: str = "baseline") -> transforms.Compose:
    ops: list = []
    if train and augment_profile == "plus":
        ops.extend(
            [
                transforms.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=(0.88, 1.0),
                    ratio=(0.9, 1.1),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=10,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.04, 0.04),
                    scale=(0.96, 1.04),
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                ),
            ]
        )
    else:
        ops.append(
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
        )
        if train:
            ops.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(
                        degrees=15,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=0,
                    ),
                ]
            )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    return transforms.Compose(ops)


class SarShipTypeDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        image_size: int = 224,
        train: bool = False,
        use_clahe: bool = False,
        augment_profile: str = "baseline",
    ):
        self.root = Path(root)
        self.base = datasets.ImageFolder(root=str(self.root))
        self.samples = self.base.samples
        self.classes = self.base.classes
        self.class_to_idx = self.base.class_to_idx
        self.transform = build_ship_type_transform(
            image_size=image_size,
            train=train,
            augment_profile=augment_profile,
        )
        self.use_clahe = use_clahe
        self.augment_profile = augment_profile

    def __len__(self) -> int:
        return len(self.samples)

    def _load_gray(self, path: str | Path) -> Image.Image:
        with Image.open(path) as img:
            gray = np.array(img.convert("L"), dtype=np.uint8)
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        return Image.fromarray(gray)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = self._load_gray(image_path)
        image_tensor = self.transform(image)
        label_tensor = torch.tensor(label, dtype=torch.long)
        return image_tensor, label_tensor
