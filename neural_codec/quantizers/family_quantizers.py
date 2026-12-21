"""Additional quantizer families for explicit Milestone-A taxonomy."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from neural_codec.models.registry import register_quantizer
from neural_codec.modules.dac import WNConv1d

from .base import BaseQuantizer


def _round_ste(z: torch.Tensor) -> torch.Tensor:
    z_hat = z.round()
    return z + (z_hat - z).detach()


def _floor_ste(z: torch.Tensor) -> torch.Tensor:
    z_hat = z.floor()
    return z + (z_hat - z).detach()


@register_quantizer("finite_scalar_quantizer")
class FiniteScalarQuantizer(BaseQuantizer):
    """Finite scalar quantizer with packed per-timestep indices.

    This implementation projects to a low-dimensional latent, applies uniform
    scalar quantization per projected channel, then packs channel-wise levels
    into one integer code per timestep.
    """

    def __init__(
        self,
        dim: int,
        levels: int | list[int] | tuple[int, ...] = 8,
        codebook_dim: int | None = None,
        preserve_symmetry: bool = True,
        bound_hard_clamp: bool = False,
        projection_use_weight_norm: bool = True,
        commitment_weight: float = 0.0,
        codebook_weight: float = 0.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")

        if isinstance(levels, int):
            if levels <= 1:
                raise ValueError("levels must be greater than 1.")
            if codebook_dim is None or codebook_dim <= 0:
                raise ValueError("codebook_dim must be positive when levels is an int.")
            levels_list = [int(levels)] * int(codebook_dim)
        else:
            levels_list = [int(v) for v in levels]
            if not levels_list:
                raise ValueError("levels list must be non-empty.")
            if any(v <= 1 for v in levels_list):
                raise ValueError("all levels entries must be greater than 1.")
            if codebook_dim is None:
                codebook_dim = len(levels_list)
            elif int(codebook_dim) != len(levels_list):
                raise ValueError("codebook_dim must match len(levels) when levels is a list.")

        if int(codebook_dim) > 20:
            raise ValueError("codebook_dim must be <= 20 to keep index packing stable.")

        self.dim = dim
        self.levels = levels_list
        self.codebook_dim = int(codebook_dim)
        self.preserve_symmetry = preserve_symmetry
        self.bound_hard_clamp = bound_hard_clamp
        self.projection_use_weight_norm = bool(projection_use_weight_norm)
        self.commitment_weight = commitment_weight
        self.codebook_weight = codebook_weight

        levels_tensor = torch.tensor(self.levels, dtype=torch.long)
        self.register_buffer("_levels", levels_tensor, persistent=False)
        basis = torch.cumprod(
            torch.tensor([1] + self.levels[:-1], dtype=torch.long), dim=0
        )
        self.register_buffer("_basis", basis, persistent=False)

        self.in_proj = (
            (
                WNConv1d(dim, self.codebook_dim, kernel_size=1)
                if self.projection_use_weight_norm
                else nn.Conv1d(dim, self.codebook_dim, kernel_size=1)
            )
            if self.codebook_dim != dim
            else nn.Identity()
        )
        self.out_proj = (
            (
                WNConv1d(self.codebook_dim, dim, kernel_size=1)
                if self.projection_use_weight_norm
                else nn.Conv1d(self.codebook_dim, dim, kernel_size=1)
            )
            if self.codebook_dim != dim
            else nn.Identity()
        )

    family = "fsq"

    def _pack_levels(self, level_indices: torch.Tensor) -> torch.Tensor:
        # level_indices: [B, N, C] -> packed [B, N]
        basis = self._basis.view(1, 1, -1)
        return (level_indices.long() * basis).sum(dim=-1)

    def _unpack_levels(self, packed: torch.Tensor) -> torch.Tensor:
        # packed: [B, N] -> level_indices [B, N, C]
        levels = self._levels.view(1, 1, -1)
        basis = self._basis.view(1, 1, -1)
        return torch.div(
            packed.long().unsqueeze(-1), basis, rounding_mode="floor"
        ) % levels

    def _levels_to_values(self, level_indices: torch.Tensor) -> torch.Tensor:
        levels = self._levels.to(level_indices.device).to(torch.float32).view(1, 1, -1)
        if self.preserve_symmetry:
            return level_indices.to(torch.float32) * (2.0 / (levels - 1.0)) - 1.0

        half_width = torch.floor(levels / 2.0)
        return (level_indices.to(torch.float32) - half_width) / half_width.clamp_min(1.0)

    def _scale_and_shift(self, values: torch.Tensor) -> torch.Tensor:
        levels = self._levels.to(values.device).to(values.dtype).view(1, 1, -1)
        if self.preserve_symmetry:
            return (values + 1.0) / (2.0 / (levels - 1.0))

        half_width = torch.floor(levels / 2.0)
        return values * half_width + half_width

    def _symmetry_preserving_bound(self, z: torch.Tensor) -> torch.Tensor:
        levels = self._levels.to(z.device).to(z.dtype).view(1, 1, -1)
        levels_minus_1 = levels - 1.0
        scale = 2.0 / levels_minus_1
        mapped = z.clamp(min=-1.0, max=1.0) if self.bound_hard_clamp else torch.tanh(z)
        bracket = (levels_minus_1 * (mapped + 1.0) / 2.0) + 0.5
        bracket = _floor_ste(bracket)
        return scale * bracket - 1.0

    def _bound(self, z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        levels = self._levels.to(z.device).to(z.dtype).view(1, 1, -1)
        half_l = (levels - 1.0) * (1.0 + eps) / 2.0
        offset = torch.where((levels.long() % 2) == 0, 0.5, 0.0).to(z.dtype)
        shift = torch.atanh((offset / half_l).clamp(min=-0.999999, max=0.999999))
        bounded_z = torch.tanh(z + shift) * half_l - offset
        half_width = torch.floor(levels / 2.0)
        return _round_ste(bounded_z) / half_width.clamp_min(1.0)

    def _quantize_low(self, z_low_bt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z_low_bt: [B, N, C]
        if self.preserve_symmetry:
            q_low_bt = self._symmetry_preserving_bound(z_low_bt)
        else:
            q_low_bt = self._bound(z_low_bt)

        scaled = self._scale_and_shift(q_low_bt)
        level_indices = scaled.round().long().clamp(min=0)
        max_levels = self._levels.to(level_indices.device).view(1, 1, -1) - 1
        level_indices = torch.minimum(level_indices, max_levels)

        q_discrete = self._levels_to_values(level_indices).to(z_low_bt.dtype)
        q_low_bt = q_low_bt + (q_discrete - q_low_bt).detach()
        return q_low_bt, level_indices

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        z_low = self.in_proj(z)
        z_low_bt = z_low.transpose(1, 2).contiguous()

        q_low_bt, level_indices = self._quantize_low(z_low_bt)
        packed = self._pack_levels(level_indices)

        losses: dict[str, torch.Tensor] = {}
        info: dict[str, Any] = {
            "family": "fsq",
            "levels": self.levels,
            "codebook_dim": self.codebook_dim,
            "preserve_symmetry": self.preserve_symmetry,
            "projection_use_weight_norm": self.projection_use_weight_norm,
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

        q_low = q_low_bt.transpose(1, 2).contiguous()
        z_q = self.out_proj(q_low)

        codes = packed.unsqueeze(1)

        if lengths is not None:
            info["lengths"] = lengths
        return z_q, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        del lengths
        z_low = self.in_proj(z)
        z_low_bt = z_low.transpose(1, 2).contiguous()
        _, level_indices = self._quantize_low(z_low_bt)
        packed = self._pack_levels(level_indices)
        return packed.unsqueeze(1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim == 3:
            if codes.shape[1] != 1:
                raise ValueError("FSQ expects codes shape [B, 1, N] or [B, N].")
            packed = codes[:, 0, :]
        elif codes.ndim == 2:
            packed = codes
        else:
            raise ValueError("codes must have shape [B, N] or [B, 1, N].")

        level_indices = self._unpack_levels(packed)
        q_low_bt = self._levels_to_values(level_indices).to(dtype=torch.float32)
        q_low = q_low_bt.transpose(1, 2).contiguous()
        return self.out_proj(q_low)


@register_quantizer("lookup_free_quantizer")
class LookupFreeQuantizer(BaseQuantizer):
    """Lookup-free binary quantizer with optional spherical decode."""

    def __init__(
        self,
        dim: int,
        codebook_dim: int = 8,
        codebook_scale: float = 1.0,
        entropy_loss_weight: float = 0.1,
        commitment_loss_weight: float = 0.0,
        diversity_gamma: float = 1.0,
        inv_temperature: float = 100.0,
        spherical: bool = False,
        quantizer_type: str = "lfq",
        entropy_type: str = "full",
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if codebook_dim <= 0:
            raise ValueError("codebook_dim must be positive.")
        if codebook_dim > 16:
            raise ValueError(
                "codebook_dim must be <= 16 in this implementation to keep auxiliary entropy computation tractable."
            )

        self.dim = dim
        self.codebook_dim = codebook_dim
        self.codebook_scale = codebook_scale
        self.entropy_loss_weight = entropy_loss_weight
        self.commitment_loss_weight = commitment_loss_weight
        self.diversity_gamma = diversity_gamma
        self.inv_temperature = inv_temperature
        self.spherical = spherical
        if quantizer_type not in {"lfq", "bsq"}:
            raise ValueError("quantizer_type must be one of {'lfq', 'bsq'}.")
        if quantizer_type == "bsq" and not spherical:
            raise ValueError("BSQ mode requires spherical=True.")
        self.quantizer_type = quantizer_type
        if entropy_type not in {"full", "factorized"}:
            raise ValueError("entropy_type must be one of {'full', 'factorized'}.")
        self.entropy_type = entropy_type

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

        mask = 2 ** torch.arange(codebook_dim - 1, -1, -1, dtype=torch.long)
        self.register_buffer("_mask", mask, persistent=False)

        all_codes = torch.arange(2**codebook_dim, dtype=torch.long)
        bits = ((all_codes.unsqueeze(-1).int() & self._mask.int()) != 0).to(torch.float32)
        codebook = bits * (2.0 * codebook_scale) - codebook_scale
        if spherical:
            codebook = F.normalize(codebook, p=2, dim=-1, eps=1e-8) * codebook_scale
        self.register_buffer("_codebook", codebook, persistent=False)

    family = "lfq"

    def _prepare_quant_input(self, z_low_bt: torch.Tensor) -> torch.Tensor:
        if not self.spherical:
            return z_low_bt
        # BSQ quantizes a normalized latent on the hypersphere.
        return F.normalize(z_low_bt, p=2, dim=-1, eps=1e-8) * self.codebook_scale

    def _quantize_low(self, quant_input_bt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # quant_input_bt: [B, N, C]
        bits = (quant_input_bt > 0).long()
        q_low_bt = bits.to(quant_input_bt.dtype) * (2.0 * self.codebook_scale) - self.codebook_scale
        if self.spherical:
            q_low_bt = F.normalize(q_low_bt, p=2, dim=-1, eps=1e-8) * self.codebook_scale

        packed = (bits * self._mask.view(1, 1, -1)).sum(dim=-1)
        return q_low_bt, packed

    def _unpack_bits(self, packed: torch.Tensor) -> torch.Tensor:
        return ((packed.long().unsqueeze(-1) & self._mask.view(1, 1, -1).long()) != 0).long()

    def _entropy_full(self, quant_input_bt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Full implicit-codebook entropy: soft-assign each token to all 2^L binary codes.
        flat_input = quant_input_bt.reshape(-1, self.codebook_dim)
        ref_codebook = self._codebook.to(flat_input.dtype)
        # Up to constants, -||z-c||^2 gives 2 * z^T c, so dot-product logits match nearest-code likelihood.
        logits = (2.0 * torch.matmul(flat_input, ref_codebook.t())) * self.inv_temperature
        probs = torch.softmax(logits, dim=-1)

        # Per-sample entropy encourages confident assignments (lower is better).
        per_sample_entropy = (-(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)).mean()
        avg_prob = probs.mean(dim=0)
        # Batch entropy encourages global code diversity (higher is better).
        batch_entropy = (-(avg_prob * torch.log(avg_prob.clamp_min(1e-8))).sum())
        raw_entropy_aux_loss = per_sample_entropy - self.diversity_gamma * batch_entropy
        return per_sample_entropy, batch_entropy, raw_entropy_aux_loss

    def _entropy_factorized(
        self, quant_input_bt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Factorized binary entropy: O(codebook_dim) instead of O(2 ** codebook_dim).
        # Each bit is treated as an independent Bernoulli variable.
        bit_logits = 2.0 * self.inv_temperature * quant_input_bt
        p_pos = torch.sigmoid(bit_logits)

        # Entropy per bit, then sum bits for each token.
        bit_entropy = -(
            p_pos * torch.log(p_pos.clamp_min(1e-8))
            + (1.0 - p_pos) * torch.log((1.0 - p_pos).clamp_min(1e-8))
        )
        per_sample_entropy = bit_entropy.sum(dim=-1).mean()

        # Batch-wise bit entropy measures whether each bit uses both states across tokens.
        avg_p_pos = p_pos.mean(dim=(0, 1))
        batch_bit_entropy = -(
            avg_p_pos * torch.log(avg_p_pos.clamp_min(1e-8))
            + (1.0 - avg_p_pos) * torch.log((1.0 - avg_p_pos).clamp_min(1e-8))
        )
        batch_entropy = batch_bit_entropy.sum()

        raw_entropy_aux_loss = per_sample_entropy - self.diversity_gamma * batch_entropy
        return per_sample_entropy, batch_entropy, raw_entropy_aux_loss

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        z_low = self.in_proj(z)
        z_low_bt = z_low.transpose(1, 2).contiguous()

        quant_input_bt = self._prepare_quant_input(z_low_bt)

        q_hard_bt, packed = self._quantize_low(quant_input_bt)
        if self.training:
            q_low_bt = quant_input_bt + (q_hard_bt - quant_input_bt).detach()
        else:
            q_low_bt = q_hard_bt

        losses: dict[str, torch.Tensor] = {}
        usage_ratio = packed.unique().numel() / float(2**self.codebook_dim)
        bit_mean = (packed.unsqueeze(-1).bitwise_and(self._mask.view(1, 1, -1)) != 0).to(
            z_low_bt.dtype
        ).mean(dim=(0, 1))
        bit_balance_abs_error = (bit_mean - 0.5).abs().mean()
        info: dict[str, Any] = {
            "family": "lfq",
            "quantizer_type": self.quantizer_type,
            "entropy_type": self.entropy_type,
            "spherical": self.spherical,
            "codebook_dim": self.codebook_dim,
            "codebook_scale": self.codebook_scale,
            "num_unique_codes": packed.unique().numel(),
            "code_usage_ratio": z_low_bt.new_tensor(usage_ratio),
            "bit_mean": bit_mean,
            "bit_balance_abs_error": bit_balance_abs_error,
        }
        if compute_losses:
            raw_commitment_loss_per_sample = F.mse_loss(
                quant_input_bt, q_hard_bt.detach(), reduction="none"
            ).mean(dim=(1, 2))
            if self.entropy_type == "factorized":
                per_sample_entropy, batch_entropy, raw_entropy_aux_loss = self._entropy_factorized(
                    quant_input_bt
                )
            else:
                per_sample_entropy, batch_entropy, raw_entropy_aux_loss = self._entropy_full(
                    quant_input_bt
                )
            commitment_loss_per_sample = (
                raw_commitment_loss_per_sample * self.commitment_loss_weight
            )
            commitment_loss = commitment_loss_per_sample.mean()
            entropy_aux_loss = raw_entropy_aux_loss * self.entropy_loss_weight
            quantizer_loss = commitment_loss + entropy_aux_loss
            quantizer_loss_per_sample = commitment_loss_per_sample
            losses = {
                "commitment_loss": commitment_loss,
                "entropy_aux_loss": entropy_aux_loss,
                "codebook_loss": commitment_loss.new_tensor(0.0),
            }
            info.update(
                {
                    "per_sample_entropy": per_sample_entropy,
                    "batch_entropy": batch_entropy,
                    "raw_entropy_aux_loss": raw_entropy_aux_loss,
                    "entropy_aux_loss": entropy_aux_loss,
                    "quantizer_loss": quantizer_loss,
                    "raw_commitment_loss_per_sample": raw_commitment_loss_per_sample,
                    "commitment_loss_per_sample": commitment_loss_per_sample,
                    "codebook_loss_per_sample": commitment_loss_per_sample.new_zeros(
                        commitment_loss_per_sample.shape
                    ),
                    "quantizer_loss_per_sample": quantizer_loss_per_sample,
                }
            )

        q_low = q_low_bt.transpose(1, 2).contiguous()
        z_q = self.out_proj(q_low)

        codes = packed.unsqueeze(1)

        if lengths is not None:
            info["lengths"] = lengths
        return z_q, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        del lengths
        z_low = self.in_proj(z)
        z_low_bt = z_low.transpose(1, 2).contiguous()
        quant_input_bt = self._prepare_quant_input(z_low_bt)
        _, packed = self._quantize_low(quant_input_bt)
        return packed.unsqueeze(1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim == 3:
            if codes.shape[1] != 1:
                raise ValueError("LFQ expects codes shape [B, 1, N] or [B, N].")
            packed = codes[:, 0, :]
        elif codes.ndim == 2:
            packed = codes
        else:
            raise ValueError("codes must have shape [B, N] or [B, 1, N].")

        bits = self._unpack_bits(packed.long())
        q_low_bt = bits.to(torch.float32) * (2.0 * self.codebook_scale) - self.codebook_scale
        if self.spherical:
            q_low_bt = F.normalize(q_low_bt, p=2, dim=-1, eps=1e-8) * self.codebook_scale
        q_low = q_low_bt.transpose(1, 2).contiguous()
        return self.out_proj(q_low)