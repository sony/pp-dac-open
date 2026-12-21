"""Single-stage vector quantizer implementations."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from neural_codec.models.registry import register_quantizer
from neural_codec.modules.dac import WNConv1d

from .base import BaseQuantizer


@register_quantizer("dac_style_vector_quantizer")
class VectorQuantizer(BaseQuantizer):
    """DAC-style single-stage vector quantizer.

    Public API tensors use shape [B, D, N]. Nearest-neighbor search is done in
    the internal codebook space [B, N, codebook_dim].
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: int = 8,
        use_cosine_sim: bool = True,
        commitment_weight: float = 1.0,
        codebook_weight: float = 1.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if codebook_size <= 1:
            raise ValueError("codebook_size must be greater than 1.")
        if codebook_dim <= 0:
            raise ValueError("codebook_dim must be positive.")

        self.dim = dim
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.use_cosine_sim = use_cosine_sim
        self.commitment_weight = commitment_weight
        self.codebook_weight = codebook_weight

        self.in_proj = (
            WNConv1d(dim, codebook_dim, kernel_size=1)
            if codebook_dim != dim
            else nn.Identity()
        )
        self.out_proj = (
            WNConv1d(codebook_dim, dim, kernel_size=1)
            if codebook_dim != dim
            else nn.Identity()
        )
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def _project_in(self, z: torch.Tensor) -> torch.Tensor:
        return self.in_proj(z)

    def _lookup_indices(self, z_low_bt: torch.Tensor) -> torch.Tensor:
        # z_low_bt: [B, N, C]
        codebook = self.codebook.weight  # [K, C]

        if self.use_cosine_sim:
            z_norm = F.normalize(z_low_bt, p=2, dim=-1, eps=1e-8)
            c_norm = F.normalize(codebook, p=2, dim=-1, eps=1e-8)
            similarity = torch.matmul(z_norm, c_norm.t())  # [B, N, K]
            return similarity.argmax(dim=-1)

        z_sq = (z_low_bt**2).sum(dim=-1, keepdim=True)
        c_sq = (codebook**2).sum(dim=-1).view(1, 1, -1)
        distances = z_sq + c_sq - 2.0 * torch.matmul(z_low_bt, codebook.t())
        return distances.argmin(dim=-1)

    def _decode_codes_low_dim(self, indices: torch.Tensor) -> torch.Tensor:
        # indices: [B, N] -> [B, N, C]
        return self.codebook(indices)

    def _codes_with_quantizer_axis(self, indices: torch.Tensor) -> torch.Tensor:
        # [B, N] -> [B, 1, N]
        return indices.unsqueeze(1)

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        z_low = self._project_in(z)  # [B, C, N]
        z_low_bt = z_low.transpose(1, 2).contiguous()  # [B, N, C]

        indices = self._lookup_indices(z_low_bt)  # [B, N]
        q_low_bt = self._decode_codes_low_dim(indices)  # [B, N, C]

        losses: dict[str, torch.Tensor] = {}
        info: dict[str, Any] = {
            "use_cosine_sim": self.use_cosine_sim,
            "codebook_size": self.codebook_size,
            "codebook_dim": self.codebook_dim,
        }
        if compute_losses:
            commitment_loss_per_sample = F.mse_loss(
                z_low_bt, q_low_bt.detach(), reduction="none"
            ).mean(dim=(1, 2))
            codebook_loss_per_sample = F.mse_loss(
                q_low_bt, z_low_bt.detach(), reduction="none"
            ).mean(dim=(1, 2))

            commitment_loss = commitment_loss_per_sample.mean()
            codebook_loss = codebook_loss_per_sample.mean()
            quantizer_loss_per_sample = (
                self.commitment_weight * commitment_loss_per_sample
                + self.codebook_weight * codebook_loss_per_sample
            )
            losses = {
                "commitment_loss": commitment_loss,
                "codebook_loss": codebook_loss,
            }
            info.update(
                {
                    "commitment_loss_per_sample": commitment_loss_per_sample,
                    "codebook_loss_per_sample": codebook_loss_per_sample,
                    "quantizer_loss_per_sample": quantizer_loss_per_sample,
                }
            )

        q_low_st = z_low_bt + (q_low_bt - z_low_bt).detach()
        q_low = q_low_st.transpose(1, 2).contiguous()  # [B, C, N]
        z_q = self.out_proj(q_low)  # [B, D, N]

        codes = self._codes_with_quantizer_axis(indices)

        usage = torch.bincount(indices.reshape(-1), minlength=self.codebook_size).float()
        probs = usage / usage.sum().clamp_min(1.0)
        perplexity = torch.exp(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
        active_ratio = (usage > 0).float().mean()

        info.update(
            {
            "perplexity": perplexity,
            "active_ratio": active_ratio,
            }
        )
        if lengths is not None:
            info["lengths"] = lengths

        return z_q, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        del lengths
        z_low = self._project_in(z)
        z_low_bt = z_low.transpose(1, 2).contiguous()
        indices = self._lookup_indices(z_low_bt)
        return self._codes_with_quantizer_axis(indices)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim == 3:
            if codes.shape[1] != 1:
                raise ValueError("Single-stage vector quantizer expects codes shape [B, 1, N].")
            indices = codes[:, 0, :]
        elif codes.ndim == 2:
            indices = codes
        else:
            raise ValueError("codes must have shape [B, N] or [B, 1, N].")

        q_low_bt = self._decode_codes_low_dim(indices)
        q_low = q_low_bt.transpose(1, 2).contiguous()
        return self.out_proj(q_low)