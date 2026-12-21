"""Top-level residual convolutional decoder."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_decoder
from neural_codec.modules.dac import DACResidualUnit, Snake1d, WNConv1d, WNConvTranspose1d

from .base import BaseDecoder


class DACDecoderBlock(nn.Module):
    """DAC-style decoder block with upsampling and residual refinement."""

    def __init__(self, input_dim: int, output_dim: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            WNConvTranspose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            DACResidualUnit(output_dim, dilation=1),
            DACResidualUnit(output_dim, dilation=3),
            DACResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


@register_decoder("dac_style_residual_conv")
class ResidualConvDecoder(BaseDecoder):
    """General residual convolutional decoder.

    This decoder uses a DAC-style residual/upsampling recipe while keeping
    a general public class name.
    """

    def __init__(
        self,
        input_channels: int = 1024,
        channels: int = 1536,
        rates: list[int] | tuple[int, ...] = (8, 8, 4, 2),
        output_channels: int = 1,
        use_tanh: bool = True,
        final_conv_bias: bool = True,
    ) -> None:
        super().__init__()

        if not rates:
            raise ValueError("rates must contain at least one stride.")

        self.input_channels = input_channels
        self.channels = channels
        self.rates = list(rates)
        self.output_channels = output_channels
        self.use_tanh = use_tanh
        self.final_conv_bias = final_conv_bias
        self.hop_size = math.prod(self.rates)

        layers: list[nn.Module] = [
            WNConv1d(input_channels, channels, kernel_size=7, padding=3)
        ]

        output_dim = channels
        for i, stride in enumerate(self.rates):
            input_dim = channels // (2**i)
            output_dim = channels // (2 ** (i + 1))
            layers.append(
                DACDecoderBlock(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    stride=stride,
                )
            )

        layers.extend(
            [
                Snake1d(output_dim),
                WNConv1d(
                    output_dim,
                    output_channels,
                    kernel_size=7,
                    padding=3,
                    bias=self.final_conv_bias,
                ),
                nn.Tanh() if self.use_tanh else nn.Identity(),
            ]
        )

        self.block = nn.Sequential(*layers)

    def forward(
        self, z_q: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        audio_hat = self.block(z_q)
        info: dict[str, Any] = {
            "hop_size": self.hop_size,
            "rates": self.rates,
            "input_shape": tuple(z_q.shape),
            "audio_shape": tuple(audio_hat.shape),
        }
        if lengths is not None:
            info["lengths"] = lengths
        return audio_hat, info
