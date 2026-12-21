"""Base interface for latent quantizers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class BaseQuantizer(nn.Module):
    """Common interface for quantizer implementations.

    Contract:
    - Input latent shape: [B, D, N]
    - Output quantized latent shape: [B, D, N]
    - Output token IDs shape: [B, Q, N]
    """

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        """Quantize latent representations.

        Args:
            z: Latent tensor with shape [B, D, N].
            lengths: Optional valid latent lengths per batch item.
            compute_losses: Whether to compute quantizer loss diagnostics.

        Returns:
            A tuple ``(z_q, codes, losses, info)`` where:
            - z_q: Quantized latent tensor with shape [B, D, N].
            - codes: Discrete token IDs with shape [B, Q, N].
            - losses: Quantizer losses.
            - info: Optional diagnostics and metadata.
        """
        raise NotImplementedError

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Map latent tensor [B, D, N] to token IDs [B, Q, N]."""
        raise NotImplementedError

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Map token IDs [B, Q, N] to quantized latent [B, D, N]."""
        raise NotImplementedError
