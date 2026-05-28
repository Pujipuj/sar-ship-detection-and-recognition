from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from ship_type_cls.dataset import build_ship_type_transform
from ship_type_cls.model import SarShipTypeClassifier


@dataclass(frozen=True)
class ShipTypePredictorConfig:
    checkpoint_path: str
    pretrained_weights_path: str
    device: str = "cuda:0"
    fallback_device: str = "cpu"
    crop_ratio: float = 1.0
    tta_modes: tuple[str, ...] = ()


class ShipTypePredictor:
    def __init__(
        self,
        checkpoint_path: str | Path,
        pretrained_weights_path: str | Path,
        device: str = "cuda:0",
        fallback_device: str = "cpu",
        crop_ratio: float = 1.0,
        tta_modes: tuple[str, ...] = (),
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.pretrained_weights_path = Path(pretrained_weights_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Ship-type checkpoint not found: {self.checkpoint_path}")
        if not self.pretrained_weights_path.exists():
            raise FileNotFoundError(f"ResNet18 pretrained weights not found: {self.pretrained_weights_path}")

        requested_device = device
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = fallback_device
        self.device = torch.device(requested_device)
        self.crop_ratio = float(crop_ratio)
        self.tta_modes = tuple(tta_modes)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.class_names = list(ckpt["class_names"])
        self.image_size = int(ckpt.get("image_size", 224))
        self.use_clahe = bool(ckpt.get("use_clahe", False))
        self.dropout = float(ckpt.get("dropout", 0.35))
        self.transform = build_ship_type_transform(image_size=self.image_size, train=False)

        self.model = SarShipTypeClassifier(
            num_classes=len(self.class_names),
            pretrained_weights_path=self.pretrained_weights_path,
            dropout=self.dropout,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def describe(self) -> dict:
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "pretrained_weights_path": str(self.pretrained_weights_path),
            "device": str(self.device),
            "class_names": self.class_names,
            "image_size": self.image_size,
            "use_clahe": self.use_clahe,
            "dropout": self.dropout,
            "crop_ratio": self.crop_ratio,
            "tta_modes": list(self.tta_modes),
        }

    def _center_crop(self, gray_patch: np.ndarray) -> np.ndarray:
        if gray_patch.size == 0 or self.crop_ratio >= 0.999:
            return gray_patch

        h, w = gray_patch.shape[:2]
        new_h = max(8, int(round(h * self.crop_ratio)))
        new_w = max(8, int(round(w * self.crop_ratio)))
        y1 = max(0, (h - new_h) // 2)
        x1 = max(0, (w - new_w) // 2)
        y2 = min(h, y1 + new_h)
        x2 = min(w, x1 + new_w)
        cropped = gray_patch[y1:y2, x1:x2]
        return cropped if cropped.size else gray_patch

    def _apply_mode(self, image: Image.Image, mode: str) -> Image.Image:
        if mode == "none":
            return image
        if mode == "hflip":
            return ImageOps.mirror(image)
        if mode == "vflip":
            return ImageOps.flip(image)
        if mode == "rot180":
            return image.rotate(180, resample=Image.BILINEAR, fillcolor=0)
        if mode == "rot_p10":
            return image.rotate(10, resample=Image.BILINEAR, fillcolor=0)
        if mode == "rot_m10":
            return image.rotate(-10, resample=Image.BILINEAR, fillcolor=0)
        raise ValueError(f"Unsupported TTA mode: {mode}")

    @torch.no_grad()
    def predict_gray_patch(self, gray_patch: np.ndarray) -> dict:
        if gray_patch.size == 0:
            return {
                "label": "other",
                "score": 0.0,
                "probabilities": {},
            }

        gray_patch = self._center_crop(gray_patch.astype(np.uint8))
        image = Image.fromarray(gray_patch, mode="L")

        modes = ("none",) + tuple(mode for mode in self.tta_modes if mode != "none")
        logits_list = []
        for mode in modes:
            aug_image = self._apply_mode(image, mode)
            tensor = self.transform(aug_image).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            logits_list.append(logits)

        mean_logits = torch.stack(logits_list, dim=0).mean(dim=0)
        probs = torch.softmax(mean_logits, dim=1)[0].detach().cpu().numpy()
        best_idx = int(np.argmax(probs))

        return {
            "label": self.class_names[best_idx],
            "score": float(probs[best_idx]),
            "probabilities": {
                class_name: float(probs[idx]) for idx, class_name in enumerate(self.class_names)
            },
            "tta_count": len(modes),
        }
