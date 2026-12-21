"""Base interface for audio discriminators."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BaseDiscriminator(nn.Module):
    """Base contract for discriminators operating on waveform audio."""

    def forward(
        self,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor | list[torch.Tensor], list[torch.Tensor], dict[str, Any]]:
        """Run discriminator forward pass.

        Args:
            audio: Waveform tensor with shape [B, C, T].

        Returns:
            logits: Final discriminator output tensor (or list of logits tensors).
            feature_maps: Intermediate feature maps for feature-matching losses.
            info: Optional diagnostics.
        """
        raise NotImplementedError
