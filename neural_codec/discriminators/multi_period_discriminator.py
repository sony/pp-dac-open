"""DAC-like multi-period discriminator implementation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.utils import weight_norm

from neural_codec.models.registry import register_discriminator

from .base import BaseDiscriminator


class _WNConv2dAct(nn.Module):
    """Weight-normalized Conv2d followed by optional LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] | int = 1,
        padding: tuple[int, int] | int = 0,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.conv = weight_norm(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        )
        self.act = nn.LeakyReLU(0.1) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class _PeriodDiscriminator(nn.Module):
    """Single period branch mirroring DAC MPD topology."""

    def __init__(self, period: int, input_channels: int) -> None:
        super().__init__()
        if period <= 0:
            raise ValueError("period must be > 0")
        if input_channels <= 0:
            raise ValueError("input_channels must be > 0")
        self.period = int(period)
        self.input_channels = int(input_channels)

        self.convs = nn.ModuleList(
            [
                _WNConv2dAct(self.input_channels, 32, (5, 1), (3, 1), padding=(2, 0)),
                _WNConv2dAct(32, 128, (5, 1), (3, 1), padding=(2, 0)),
                _WNConv2dAct(128, 512, (5, 1), (3, 1), padding=(2, 0)),
                _WNConv2dAct(512, 1024, (5, 1), (3, 1), padding=(2, 0)),
                _WNConv2dAct(1024, 1024, (5, 1), 1, padding=(2, 0)),
            ]
        )
        self.conv_post = _WNConv2dAct(
            1024,
            1,
            kernel_size=(3, 1),
            padding=(1, 0),
            act=False,
        )

    def _pad_to_period(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        remainder = length % self.period
        if remainder == 0:
            return x
        pad_amount = self.period - remainder
        return F.pad(x, (0, pad_amount), mode="reflect")

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self._pad_to_period(audio)
        x = rearrange(x, "b c (l p) -> b c l p", p=self.period)

        feature_maps: list[torch.Tensor] = []
        for layer in self.convs:
            x = layer(x)
            feature_maps.append(x)

        logits = self.conv_post(x)
        return logits, feature_maps


@register_discriminator("dac_style_mpd")
class MultiPeriodDiscriminator(BaseDiscriminator):
    """DAC-like multi-period waveform discriminator.

    Input: audio [B, C, T]
    Output:
      - logits: list[Tensor], one logits map per period branch
      - feature_maps: flattened list of intermediate maps across branches
      - info: branch metadata for debugging/logging
    """

    def __init__(
        self,
        periods: list[int] | tuple[int, ...] = (2, 3, 5, 7, 11),
        input_channels: int = 1,
        remove_dc: bool = True,
        peak_normalize: bool = True,
        peak_scale: float = 0.8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not periods:
            raise ValueError("periods must contain at least one period")
        if input_channels <= 0:
            raise ValueError("input_channels must be > 0")

        self.periods = [int(p) for p in periods]
        for period in self.periods:
            if period <= 0:
                raise ValueError("All periods must be > 0")

        self.remove_dc = bool(remove_dc)
        self.peak_normalize = bool(peak_normalize)
        self.peak_scale = float(peak_scale)
        self.eps = float(eps)
        self.input_channels = int(input_channels)

        self.branches = nn.ModuleList(
            [_PeriodDiscriminator(period=p, input_channels=self.input_channels) for p in self.periods]
        )

    def _preprocess(self, audio: torch.Tensor) -> torch.Tensor:
        x = audio
        if self.remove_dc:
            x = x - x.mean(dim=-1, keepdim=True)
        if self.peak_normalize:
            peak = x.abs().amax(dim=-1, keepdim=True)
            x = self.peak_scale * x / (peak + self.eps)
        return x

    def forward(
        self,
        audio: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, object]]:
        if audio.ndim != 3:
            raise ValueError(
                f"Expected audio tensor with shape [B, C, T], got {tuple(audio.shape)}"
            )
        if audio.shape[1] != self.input_channels:
            raise ValueError(
                f"MPD expected {self.input_channels} channels, got {audio.shape[1]}."
            )

        x = self._preprocess(audio)

        logits_per_branch: list[torch.Tensor] = []
        all_feature_maps: list[torch.Tensor] = []
        branch_feature_counts: list[int] = []

        for branch in self.branches:
            logits, feature_maps = branch(x)
            logits_per_branch.append(logits)
            all_feature_maps.extend(feature_maps)
            branch_feature_counts.append(len(feature_maps))

        info = {
            "periods": list(self.periods),
            "input_channels": self.input_channels,
            "multichannel_mode": "joint_channel_conv",
            "num_branches": len(self.branches),
            "feature_maps_per_branch": branch_feature_counts,
        }
        return logits_per_branch, all_feature_maps, info
