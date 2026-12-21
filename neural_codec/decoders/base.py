"""Base interface for audio decoders."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class BaseDecoder(nn.Module):
    """Common interface for decoder implementations.

    Contract:
    - Input latent shape: [B, D, N]
    - Output audio shape: [B, C, T]
    """

    def forward(
        self, z_q: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Decode quantized latent representations into waveforms.

        Args:
            z_q: Quantized latent tensor with shape [B, D, N].
            lengths: Optional valid latent lengths per batch item.

        Returns:
            A tuple ``(audio_hat, info)`` where:
            - audio_hat: Reconstructed waveform tensor with shape [B, C, T].
            - info: Optional diagnostics and metadata.
        """
        raise NotImplementedError
