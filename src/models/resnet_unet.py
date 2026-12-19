"""Phase 3 model: U-Net with an ImageNet-pretrained ResNet-34 encoder (transfer learning).

Why this model (see reports/phase3_report.md):
  * The Phase 2 baseline (491k parameters, 128x192 input) was limited by capacity and resolution,
    not by overfitting. A ResNet-34 encoder adds capacity, and ImageNet pre-training gives it
    generic edge/texture/shape filters, which matters because HC18 has only 693 training images.
  * The encoder is the standard torchvision-style ResNet-34 implemented here (no extra package
    needed). Pretrained weights are loaded from the official timm/Hugging Face GitHub release.
  * Grayscale ultrasound has 1 channel, ImageNet models expect 3: the first convolution's
    RGB filters are summed into one channel (the usual way to reuse colour weights on gray input).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet-pretrained ResNet-34 (timm "resnet34" v0.1 weights, official GitHub release asset).
RESNET34_IMAGENET_URL = (
    "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/resnet34-43635321.pth"
)
# Grayscale equivalents of the ImageNet normalization statistics.
IMAGENET_GRAY_MEAN = 0.449
IMAGENET_GRAY_STD = 0.226


class BasicBlock(nn.Module):
    """ResNet basic residual block: two 3x3 convs + identity (or 1x1 projection) shortcut."""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample: Optional[nn.Module] = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
    layers = [BasicBlock(in_ch, out_ch, stride)]
    layers += [BasicBlock(out_ch, out_ch, 1) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class ResNet34Encoder(nn.Module):
    """ResNet-34 feature extractor returning 5 feature maps at strides 2, 4, 8, 16, 32.

    Parameter names match torchvision/timm ResNet-34 so pretrained weights load directly.
    """

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = _make_layer(64, 64, 3, 1)
        self.layer2 = _make_layer(64, 128, 4, 2)
        self.layer3 = _make_layer(128, 256, 6, 2)
        self.layer4 = _make_layer(256, 512, 3, 2)
        self.out_channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.relu(self.bn1(self.conv1(x)))  # stride 2,  64 ch
        f2 = self.layer1(self.maxpool(f1))  # stride 4,  64 ch
        f3 = self.layer2(f2)  # stride 8,  128 ch
        f4 = self.layer3(f3)  # stride 16, 256 ch
        f5 = self.layer4(f4)  # stride 32, 512 ch
        return [f1, f2, f3, f4, f5]

    def load_imagenet_weights(self, url: str = RESNET34_IMAGENET_URL) -> None:
        """Load ImageNet weights; sum the RGB filters of conv1 into one grayscale filter."""
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        w = state["conv1.weight"]  # (64, 3, 7, 7)
        if self.conv1.in_channels == 1 and w.shape[1] == 3:
            state["conv1.weight"] = w.sum(dim=1, keepdim=True)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Pretrained weight mismatch. missing={missing}, unexpected={unexpected}")


class DecoderBlock(nn.Module):
    """Upsample x2 (bilinear) -> concatenate skip -> two (3x3 conv -> BN -> ReLU)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        size = skip.shape[2:] if skip is not None else (x.shape[2] * 2, x.shape[3] * 2)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net decoder on a ResNet-34 encoder for binary fetal head segmentation (outputs logits).

    Input: (B, 1, H, W) grayscale in [0, 1], H and W divisible by 32 (e.g. 256 x 384).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        decoder_channels: tuple = (256, 128, 64, 32, 16),
        pretrained: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = ResNet34Encoder(in_channels=in_channels)
        if pretrained:
            self.encoder.load_imagenet_weights()
        enc = self.encoder.out_channels  # [64, 64, 128, 256, 512]
        d = decoder_channels
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.dec4 = DecoderBlock(enc[4], enc[3], d[0])  # stride 32 -> 16
        self.dec3 = DecoderBlock(d[0], enc[2], d[1])  # 16 -> 8
        self.dec2 = DecoderBlock(d[1], enc[1], d[2])  # 8 -> 4
        self.dec1 = DecoderBlock(d[2], enc[0], d[3])  # 4 -> 2
        self.dec0 = DecoderBlock(d[3], 0, d[4])  # 2 -> 1 (full resolution, no skip)
        self.head = nn.Conv2d(d[4], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - IMAGENET_GRAY_MEAN) / IMAGENET_GRAY_STD
        f1, f2, f3, f4, f5 = self.encoder(x)
        y = self.dec4(self.dropout(f5), f4)
        y = self.dec3(y, f3)
        y = self.dec2(y, f2)
        y = self.dec1(y, f1)
        y = self.dec0(y)
        return self.head(y)
