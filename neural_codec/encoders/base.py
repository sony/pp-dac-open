"""Base interface for audio encoders."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class BaseEncoder(nn.Module):
    """Common interface for encoder implementations.

    Contract:
    - Input audio shape: [B, C, T]
    - Output latent shape: [B, D, N]
    """

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode audio waveform into latent representations.

        Args:
            audio: Waveform tensor with shape [B, C, T].
            lengths: Optional valid waveform lengths per batch item.

        Returns:
            A tuple ``(z, info)`` where:
            - z: Encoded latent tensor with shape [B, D, N].
            - info: Optional diagnostics and metadata.
        """
        raise NotImplementedError
