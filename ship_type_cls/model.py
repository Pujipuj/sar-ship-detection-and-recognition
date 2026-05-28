from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet18


class SarShipTypeClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained_weights_path: str | Path,
        dropout: float = 0.35,
    ):
        super().__init__()

        weights_path = Path(pretrained_weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"ResNet18 pretrained weights not found: {weights_path}")

        print(f"Ship-type backbone: loading local pretrained weights from {weights_path}")
        backbone = resnet18(weights=None)
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state_dict)

        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)
