"""Residual vector quantizer composed of multiple single-stage quantizers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_quantizer

from .base import BaseQuantizer
from .vector_quantizer import VectorQuantizer


@register_quantizer("dac_style_residual_vq")
class ResidualVectorQuantizer(BaseQuantizer):
    """DAC-style residual vector quantizer.

    This stacks multiple single-stage quantizers and quantizes residuals
    sequentially, returning a code tensor with shape [B, Q, N].
    """

    def __init__(
        self,
        dim: int,
        num_quantizers: int,
        codebook_size: int,
        codebook_dim: int = 8,
        quantizer_dropout: float = 0.0,
        use_cosine_sim: bool = True,
        commitment_weight: float = 1.0,
        codebook_weight: float = 1.0,
    ) -> None:
        super().__init__()

        if num_quantizers <= 0:
            raise ValueError("num_quantizers must be positive.")

        self.dim = dim
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.quantizer_dropout = quantizer_dropout

        if not 0.0 <= quantizer_dropout <= 1.0:
            raise ValueError("quantizer_dropout must be in [0.0, 1.0].")

        self.quantizers = nn.ModuleList(
            [
                VectorQuantizer(
                    dim=dim,
                    codebook_size=codebook_size,
                    codebook_dim=codebook_dim,
                    use_cosine_sim=use_cosine_sim,
                    commitment_weight=commitment_weight,
                    codebook_weight=codebook_weight,
                )
                for _ in range(num_quantizers)
            ]
        )

    def _active_quantizers_per_sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        active = torch.full((batch_size,), self.num_quantizers, device=device, dtype=torch.long)

        if not self.training or self.quantizer_dropout <= 0.0:
            return active

        n_dropout = int(batch_size * self.quantizer_dropout)
        if n_dropout <= 0:
            return active

        # Match DAC behavior by reducing quantizer count for a batch subset.
        dropout_counts = torch.randint(
            low=1,
            high=self.num_quantizers + 1,
            size=(n_dropout,),
            device=device,
        )
        active[:n_dropout] = dropout_counts
        return active

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        residual = z
        z_q_total = torch.zeros_like(z)

        codes_per_stage: list[torch.Tensor] = []
        stage_infos: list[dict[str, Any]] = []

        commitment_loss = z.new_tensor(0.0)
        codebook_loss = z.new_tensor(0.0)

        active_quantizers = self._active_quantizers_per_sample(z.shape[0], z.device)

        for idx, quantizer in enumerate(self.quantizers):
            z_q_stage, codes_stage, losses_stage, info_stage = quantizer(
                residual,
                lengths=lengths,
                compute_losses=compute_losses,
            )

            stage_is_active = (
                torch.full((z.shape[0],), fill_value=idx, device=z.device)
                < active_quantizers
            )
            mask = stage_is_active.to(dtype=z_q_stage.dtype)

            z_q_total = z_q_total + z_q_stage * mask[:, None, None]
            residual = residual - z_q_stage

            codes_per_stage.append(codes_stage)
            stage_infos.append(info_stage)

            if compute_losses:
                commitment_per_sample = info_stage.get("commitment_loss_per_sample")
                codebook_per_sample = info_stage.get("codebook_loss_per_sample")

                if commitment_per_sample is not None:
                    commitment_loss = commitment_loss + (commitment_per_sample * mask).mean()
                else:
                    commitment_loss = commitment_loss + losses_stage["commitment_loss"] * mask.mean()

                if codebook_per_sample is not None:
                    codebook_loss = codebook_loss + (codebook_per_sample * mask).mean()
                else:
                    codebook_loss = codebook_loss + losses_stage["codebook_loss"] * mask.mean()

        codes = torch.cat(codes_per_stage, dim=1)

        losses = {}
        if compute_losses:
            losses = {
                "commitment_loss": commitment_loss,
                "codebook_loss": codebook_loss,
            }
        info: dict[str, Any] = {
            "num_quantizers": self.num_quantizers,
            "quantizer_dropout": self.quantizer_dropout,
            "active_quantizers_per_sample": active_quantizers,
            "per_stage": stage_infos,
        }
        if lengths is not None:
            info["lengths"] = lengths

        return z_q_total, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = z
        codes_per_stage: list[torch.Tensor] = []

        for quantizer in self.quantizers:
            codes_stage = quantizer.encode(residual, lengths=lengths)
            z_q_stage = quantizer.decode(codes_stage)
            residual = residual - z_q_stage
            codes_per_stage.append(codes_stage)

        return torch.cat(codes_per_stage, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3:
            raise ValueError("Residual vector quantizer expects codes shape [B, Q, N].")
        if codes.shape[1] != self.num_quantizers:
            raise ValueError(
                f"codes second dimension must equal num_quantizers={self.num_quantizers}."
            )

        z_q_total = None
        for idx, quantizer in enumerate(self.quantizers):
            z_q_stage = quantizer.decode(codes[:, idx : idx + 1, :])
            z_q_total = z_q_stage if z_q_total is None else z_q_total + z_q_stage

        return z_q_total