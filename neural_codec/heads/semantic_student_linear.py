"""Linear semantic student head for matching frozen teacher features."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_head

from .base import BaseHead


@register_head("semantic_student_linear")
class SemanticStudentLinearHead(BaseHead):
    """Project student latents [B, D, N] to semantic features [B, S, N]."""

    def __init__(self, input_dim: int, semantic_dim: int, bias: bool = True) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if semantic_dim <= 0:
            raise ValueError("semantic_dim must be > 0")

        self.input_dim = int(input_dim)
        self.semantic_dim = int(semantic_dim)
        self.proj = nn.Conv1d(self.input_dim, self.semantic_dim, kernel_size=1, bias=bool(bias))

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del lengths
        if z.ndim != 3:
            raise ValueError(f"Expected latent tensor [B, D, N], got shape {tuple(z.shape)}")
        if z.shape[1] != self.input_dim:
            raise ValueError(
                f"Latent channel dim mismatch: expected {self.input_dim}, got {z.shape[1]}"
            )

        prediction = self.proj(z)
        info: dict[str, Any] = {
            "latent_shape": tuple(z.shape),
            "prediction_shape": tuple(prediction.shape),
        }
        return prediction, info
