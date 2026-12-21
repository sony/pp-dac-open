"""DAC-style downsampling encoder block."""

from __future__ import annotations

import math

import torch
from torch import nn

from .activations import Snake1d
from .conv import WNConv1d
from .residual_unit import DACResidualUnit


class DACEncoderBlock(nn.Module):
    """Downsampling encoder block matching local DAC architecture."""

    def __init__(self, dim: int, stride: int):
        super().__init__()
        in_dim = dim // 2
        self.block = nn.Sequential(
            DACResidualUnit(in_dim, dilation=1),
            DACResidualUnit(in_dim, dilation=3),
            DACResidualUnit(in_dim, dilation=9),
            Snake1d(in_dim),
            WNConv1d(
                in_dim,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
