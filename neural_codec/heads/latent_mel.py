"""Latent auxiliary head for frame-level mel spectrogram prediction."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_head

from .base import BaseHead


@register_head("latent_mel_head")
class LatentMelHead(BaseHead):
    """Project encoder latents [B, D, N] to mel frames [B, M, N]."""

    def __init__(
        self,
        input_dim: int,
        n_mels: int = 80,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if n_mels <= 0:
            raise ValueError("n_mels must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0")

        layers: list[nn.Module] = []
        in_ch = input_dim
        for _ in range(max(0, num_layers - 1)):
            layers.extend([nn.Conv1d(in_ch, hidden_dim, kernel_size=1), nn.SiLU()])
            in_ch = hidden_dim
        layers.append(nn.Conv1d(in_ch, n_mels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del lengths
        if z.ndim != 3:
            raise ValueError(f"Expected latent tensor [B, D, N], got shape {tuple(z.shape)}")

        prediction = self.net(z)
        info: dict[str, Any] = {
            "latent_shape": tuple(z.shape),
            "prediction_shape": tuple(prediction.shape),
        }
        return prediction, info


@register_head("latent_mel_ms_head")
class LatentMelMSHead(BaseHead):
    """Project encoder latents [B, D, N] to mid+side mel frames [B, 2*n_mels, N].

    The first n_mels output channels correspond to the mid mel prediction and
    the second n_mels channels to the side mel prediction.  The two branches
    are trained jointly against independently computed mid and side targets so
    that neither is collapsed away before the loss.
    """

    def __init__(
        self,
        input_dim: int,
        n_mels: int = 80,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if n_mels <= 0:
            raise ValueError("n_mels must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0")

        self.n_mels = n_mels
        layers: list[nn.Module] = []
        in_ch = input_dim
        for _ in range(max(0, num_layers - 1)):
            layers.extend([nn.Conv1d(in_ch, hidden_dim, kernel_size=1), nn.SiLU()])
            in_ch = hidden_dim
        # Output 2*n_mels: first half = mid, second half = side.
        layers.append(nn.Conv1d(in_ch, 2 * n_mels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del lengths
        if z.ndim != 3:
            raise ValueError(f"Expected latent tensor [B, D, N], got shape {tuple(z.shape)}")

        prediction = self.net(z)
        info: dict[str, Any] = {
            "latent_shape": tuple(z.shape),
            "prediction_shape": tuple(prediction.shape),
            "n_mels": self.n_mels,
        }
        return prediction, info
