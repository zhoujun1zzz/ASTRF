"""Task-adapted EDSR, extracted unchanged from the archived baseline runner."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    """EDSR ResBlock: Conv3x3, ReLU, Conv3x3, no batch norm."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x), inplace=True))


class WidthUpsampler(nn.Module):
    """Task adaptation of EDSR PixelShuffle(2): double RIS width only."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        batch, doubled, antennas, width = x.shape
        channels = doubled // 2
        return x.reshape(batch, channels, 2, antennas, width).permute(
            0, 1, 3, 4, 2
        ).reshape(batch, channels, antennas, width * 2)


class EDSRBaselineRIS(nn.Module):
    """Authors' 16x64 EDSR baseline body, adapted to 4x64x32 -> 12x64x256.

    No RGB mean-shift or RGB pretrained weights: complex channel values are
    used in their stored scale, and only the RIS width is expanded by x8.
    """

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Conv2d(4, 64, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(64) for _ in range(16)))
        self.body_tail = nn.Conv2d(64, 64, 3, padding=1)
        self.upsample = nn.Sequential(*(WidthUpsampler(64) for _ in range(3)))
        self.tail = nn.Conv2d(64, 12, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (4, 64, 32):
            raise ValueError(f"EDSR input must be [B,4,64,32], got {tuple(x.shape)}")
        features = self.head(x)
        return self.tail(self.upsample(self.body_tail(self.blocks(features)) + features))


def channel_layout(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Official grouped complex ordering: real times, then imaginary times."""
    observed = batch["obs_h"].to(device, non_blocking=True)
    target = batch["target_h"].to(device, non_blocking=True)
    if observed.shape[1:] != (2, 32, 64, 2) or target.shape[1:] != (6, 256, 64, 2):
        raise ValueError(f"Unexpected mobility tensors: {observed.shape}, {target.shape}")
    b = observed.shape[0]
    x = observed.permute(0, 4, 1, 3, 2).reshape(b, 4, 64, 32)
    y = target.permute(0, 4, 1, 3, 2).reshape(b, 12, 64, 256)
    return x, y


def back_to_contract(y: torch.Tensor) -> torch.Tensor:
    if y.ndim != 4 or y.shape[1:] != (12, 64, 256):
        raise ValueError(f"Unexpected reconstructed channel shape: {tuple(y.shape)}")
    return y.reshape(y.shape[0], 2, 6, 64, 256).permute(0, 2, 4, 3, 1).contiguous()
