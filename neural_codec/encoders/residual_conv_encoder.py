"""Top-level residual convolutional encoder."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_encoder
from neural_codec.modules.dac import DACEncoderBlock, Snake1d, WNConv1d

from .base import BaseEncoder


@register_encoder("dac_style_residual_conv")
class ResidualConvEncoder(BaseEncoder):
    """General residual convolutional encoder.

    This encoder uses a DAC-style residual/downsampling recipe while keeping
    a general public class name.
    """

    def __init__(
        self,
        input_channels: int = 1,
        channels: int = 64,
        latent_dim: int = 1024,
        rates: list[int] | tuple[int, ...] = (2, 4, 8, 8),
    ) -> None:
        super().__init__()

        if not rates:
            raise ValueError("rates must contain at least one stride.")

        self.input_channels = input_channels
        self.channels = channels
        self.latent_dim = latent_dim
        self.rates = list(rates)
        self.hop_size = math.prod(self.rates)

        layers: list[nn.Module] = [
            WNConv1d(input_channels, channels, kernel_size=7, padding=3)
        ]

        current_channels = channels
        for stride in self.rates:
            current_channels *= 2
            layers.append(DACEncoderBlock(current_channels, stride=stride))

        layers.extend(
            [
                Snake1d(current_channels),
                WNConv1d(current_channels, latent_dim, kernel_size=3, padding=1),
            ]
        )

        self.block = nn.Sequential(*layers)
        self.enc_dim = current_channels

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        z = self.block(audio)
        info: dict[str, Any] = {
            "hop_size": self.hop_size,
            "rates": self.rates,
            "input_shape": tuple(audio.shape),
            "latent_shape": tuple(z.shape),
        }
        if lengths is not None:
            info["lengths"] = lengths
        return z, info
