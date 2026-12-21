"""Quantizer topology wrappers for residual and grouped composition."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_quantizer

from .base import BaseQuantizer


def _build_quantizer_from_cfg(cfg: Mapping[str, Any]) -> BaseQuantizer:
    from neural_codec.models.builders import build_quantizer

    quantizer = build_quantizer(cfg)
    if not isinstance(quantizer, BaseQuantizer):
        raise TypeError("Built quantizer must inherit from BaseQuantizer.")
    return quantizer


@register_quantizer("residual_quantizer_wrapper")
class ResidualQuantizerWrapper(BaseQuantizer):
    """Residual/vertical composition over a family quantizer config."""

    def __init__(
        self,
        family_config: Mapping[str, Any],
        num_quantizers: int,
        quantizer_dropout: float = 0.0,
        residual_mode: str = "auto",
    ) -> None:
        super().__init__()

        if num_quantizers <= 0:
            raise ValueError("num_quantizers must be positive.")
        if not 0.0 <= quantizer_dropout <= 1.0:
            raise ValueError("quantizer_dropout must be in [0.0, 1.0].")

        self.num_quantizers = num_quantizers
        self.quantizer_dropout = quantizer_dropout
        self.residual_mode = residual_mode
        self.family_config = deepcopy(dict(family_config))

        self.quantizers = nn.ModuleList(
            [_build_quantizer_from_cfg(self.family_config) for _ in range(num_quantizers)]
        )

        with torch.no_grad():
            sample = torch.zeros(1, self.quantizers[0].dim, 1)
            self.codes_per_stage = int(self.quantizers[0].encode(sample).shape[1])

        first_quantizer = self.quantizers[0]
        detected = getattr(first_quantizer, "family", None)
        if residual_mode == "auto":
            self.residual_mode = detected if isinstance(detected, str) else "vq"

        family_params = dict(self.family_config.get("params", {}))
        levels = family_params.get("levels")
        if isinstance(levels, int):
            codebook_dim = int(family_params.get("codebook_dim", 1))
            levels = [levels] * codebook_dim
        if isinstance(levels, tuple):
            levels = list(levels)
        self.fsq_levels = levels if isinstance(levels, list) else None
        self.fsq_use_hard_clamp = bool(family_params.get("bound_hard_clamp", True))

        if self.residual_mode == "fsq" and self.fsq_use_hard_clamp:
            for quantizer in self.quantizers:
                if hasattr(quantizer, "bound_hard_clamp"):
                    setattr(quantizer, "bound_hard_clamp", True)

    def _fsq_stage_scale(
        self,
        *,
        stage_index: int,
        channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | float:
        if self.fsq_levels is None:
            return 1.0

        levels_tensor = torch.tensor(self.fsq_levels, dtype=dtype, device=device).to(
            torch.float32
        )
        # Match vq-pytorch ResidualFSQ when operating directly in level-dim space.
        if channels == len(self.fsq_levels):
            return levels_tensor.pow(-stage_index).to(dtype).view(1, -1, 1)

        # Fallback when wrapper operates outside codebook-dim space.
        return float(levels_tensor.mean().pow(-stage_index).item())

    def _fsq_soft_clamp(
        self,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        if self.fsq_levels is None:
            return tensor
        if tensor.shape[1] != len(self.fsq_levels):
            return tensor

        levels_tensor = torch.tensor(
            self.fsq_levels,
            dtype=tensor.dtype,
            device=tensor.device,
        ).view(1, -1, 1)
        clamp_value = 1.0 + (1.0 / (levels_tensor - 1.0))
        return (tensor / clamp_value).tanh() * clamp_value

    def _active_quantizers_per_sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        active = torch.full((batch_size,), self.num_quantizers, device=device, dtype=torch.long)

        if not self.training or self.quantizer_dropout <= 0.0:
            return active

        n_dropout = int(batch_size * self.quantizer_dropout)
        if n_dropout <= 0:
            return active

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
        if self.residual_mode == "fsq":
            residual = self._fsq_soft_clamp(residual)
        z_q_total = torch.zeros_like(z)

        codes_per_stage: list[torch.Tensor] = []
        stage_infos: list[dict[str, Any]] = []

        commitment_loss = z.new_tensor(0.0)
        codebook_loss = z.new_tensor(0.0)
        entropy_aux_loss = z.new_tensor(0.0)

        active_quantizers = self._active_quantizers_per_sample(z.shape[0], z.device)

        for idx, quantizer in enumerate(self.quantizers):
            if self.residual_mode == "fsq" and self.fsq_levels is not None:
                stage_scale = self._fsq_stage_scale(
                    stage_index=idx,
                    channels=residual.shape[1],
                    dtype=residual.dtype,
                    device=residual.device,
                )
                z_q_stage_raw, codes_stage, losses_stage, info_stage = quantizer(
                    residual / stage_scale,
                    lengths=lengths,
                    compute_losses=compute_losses,
                )
                z_q_stage = z_q_stage_raw * stage_scale
                detach_for_residual = z_q_stage.detach()
            elif self.residual_mode in {"lfq", "bsq"}:
                scale_value = float(2**-idx)
                z_q_stage_raw, codes_stage, losses_stage, info_stage = quantizer(
                    residual / scale_value,
                    lengths=lengths,
                    compute_losses=compute_losses,
                )
                z_q_stage = z_q_stage_raw * scale_value
                detach_for_residual = z_q_stage.detach()
            else:
                z_q_stage, codes_stage, losses_stage, info_stage = quantizer(
                    residual,
                    lengths=lengths,
                    compute_losses=compute_losses,
                )
                detach_for_residual = z_q_stage

            stage_is_active = (
                torch.full((z.shape[0],), fill_value=idx, device=z.device)
                < active_quantizers
            )
            mask = stage_is_active.to(dtype=z_q_stage.dtype)

            z_q_total = z_q_total + z_q_stage * mask[:, None, None]
            residual = residual - detach_for_residual

            if stage_is_active.any() and (~stage_is_active).any():
                inactive_mask = (~stage_is_active).view(-1, 1, 1)
                codes_stage = codes_stage.masked_fill(inactive_mask, -1)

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

                entropy_stage = losses_stage.get("entropy_aux_loss")
                if isinstance(entropy_stage, torch.Tensor):
                    entropy_aux_loss = entropy_aux_loss + entropy_stage * mask.mean()

        codes = torch.cat(codes_per_stage, dim=1)

        losses = {}
        if compute_losses:
            losses = {
                "commitment_loss": commitment_loss,
                "codebook_loss": codebook_loss,
                "entropy_aux_loss": entropy_aux_loss,
            }
        info: dict[str, Any] = {
            "topology": "residual",
            "residual_mode": self.residual_mode,
            "num_quantizers": self.num_quantizers,
            "codes_per_stage": self.codes_per_stage,
            "quantizer_dropout": self.quantizer_dropout,
            "active_quantizers_per_sample": active_quantizers,
            "per_stage": stage_infos,
        }
        if stage_infos:
            usage_vals = [
                stage.get("code_usage_ratio") for stage in stage_infos if isinstance(stage.get("code_usage_ratio"), torch.Tensor)
            ]
            bit_balance_vals = [
                stage.get("bit_balance_abs_error")
                for stage in stage_infos
                if isinstance(stage.get("bit_balance_abs_error"), torch.Tensor)
            ]
            if usage_vals:
                info["code_usage_ratio"] = torch.stack(usage_vals).mean()
            if bit_balance_vals:
                info["bit_balance_abs_error"] = torch.stack(bit_balance_vals).mean()
        if lengths is not None:
            info["lengths"] = lengths

        return z_q_total, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = z
        if self.residual_mode == "fsq":
            residual = self._fsq_soft_clamp(residual)
        codes_per_stage: list[torch.Tensor] = []

        for idx, quantizer in enumerate(self.quantizers):
            if self.residual_mode == "fsq" and self.fsq_levels is not None:
                stage_scale = self._fsq_stage_scale(
                    stage_index=idx,
                    channels=residual.shape[1],
                    dtype=residual.dtype,
                    device=residual.device,
                )
                codes_stage = quantizer.encode(residual / stage_scale, lengths=lengths)
                z_q_stage = quantizer.decode(codes_stage) * stage_scale
                residual = residual - z_q_stage.detach()
            elif self.residual_mode in {"lfq", "bsq"}:
                scale_value = float(2**-idx)
                codes_stage = quantizer.encode(residual / scale_value, lengths=lengths)
                z_q_stage = quantizer.decode(codes_stage) * scale_value
                residual = residual - z_q_stage.detach()
            else:
                codes_stage = quantizer.encode(residual, lengths=lengths)
                z_q_stage = quantizer.decode(codes_stage)
                residual = residual - z_q_stage
            codes_per_stage.append(codes_stage)

        return torch.cat(codes_per_stage, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3:
            raise ValueError("Residual wrapper expects codes shape [B, Q, N].")

        expected_codes = self.num_quantizers * self.codes_per_stage
        if codes.shape[1] != expected_codes:
            raise ValueError(
                f"codes second dimension must equal {expected_codes} for this wrapper."
            )

        z_q_total = None
        for idx, quantizer in enumerate(self.quantizers):
            start = idx * self.codes_per_stage
            end = start + self.codes_per_stage
            z_q_stage = quantizer.decode(codes[:, start:end, :])
            if self.residual_mode == "fsq" and self.fsq_levels is not None:
                stage_scale = self._fsq_stage_scale(
                    stage_index=idx,
                    channels=z_q_stage.shape[1],
                    dtype=z_q_stage.dtype,
                    device=z_q_stage.device,
                )
                z_q_stage = z_q_stage * stage_scale
            elif self.residual_mode in {"lfq", "bsq"}:
                z_q_stage = z_q_stage * float(2**-idx)
            z_q_total = z_q_stage if z_q_total is None else z_q_total + z_q_stage

        return z_q_total


@register_quantizer("grouped_quantizer_wrapper")
class GroupedQuantizerWrapper(BaseQuantizer):
    """Grouped/horizontal composition over channel groups."""

    def __init__(
        self,
        family_config: Mapping[str, Any],
        dim: int,
        num_groups: int,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")
        if num_groups <= 0:
            raise ValueError("num_groups must be positive.")
        if dim % num_groups != 0:
            raise ValueError("dim must be divisible by num_groups.")

        self.dim = dim
        self.num_groups = num_groups
        self.group_dim = dim // num_groups
        self.family_config = deepcopy(dict(family_config))

        self.group_quantizers = nn.ModuleList()
        self.codes_per_group: list[int] = []

        for _ in range(num_groups):
            group_cfg = deepcopy(self.family_config)
            params = dict(group_cfg.get("params", {}))
            params["dim"] = self.group_dim
            group_cfg["params"] = params

            quantizer = _build_quantizer_from_cfg(group_cfg)
            self.group_quantizers.append(quantizer)

            with torch.no_grad():
                sample = torch.zeros(1, self.group_dim, 1)
                self.codes_per_group.append(int(quantizer.encode(sample).shape[1]))

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        if z.shape[1] != self.dim:
            raise ValueError(f"Input channel dim must equal dim={self.dim}.")

        z_groups = torch.split(z, self.group_dim, dim=1)

        z_q_groups: list[torch.Tensor] = []
        code_groups: list[torch.Tensor] = []
        group_infos: list[dict[str, Any]] = []

        commitment_loss = z.new_tensor(0.0)
        codebook_loss = z.new_tensor(0.0)
        entropy_aux_loss = z.new_tensor(0.0)

        for z_group, quantizer in zip(z_groups, self.group_quantizers, strict=True):
            z_q_group, codes_group, losses_group, info_group = quantizer(
                z_group,
                lengths=lengths,
                compute_losses=compute_losses,
            )
            z_q_groups.append(z_q_group)
            code_groups.append(codes_group)
            group_infos.append(info_group)

            if compute_losses:
                commitment_loss = commitment_loss + losses_group["commitment_loss"]
                codebook_loss = codebook_loss + losses_group["codebook_loss"]
                entropy_group = losses_group.get("entropy_aux_loss")
                if isinstance(entropy_group, torch.Tensor):
                    entropy_aux_loss = entropy_aux_loss + entropy_group

        z_q = torch.cat(z_q_groups, dim=1)
        codes = torch.cat(code_groups, dim=1)

        losses = {}
        if compute_losses:
            losses = {
                "commitment_loss": commitment_loss / self.num_groups,
                "codebook_loss": codebook_loss / self.num_groups,
                "entropy_aux_loss": entropy_aux_loss / self.num_groups,
            }
        info: dict[str, Any] = {
            "topology": "grouped",
            "num_groups": self.num_groups,
            "codes_per_group": self.codes_per_group,
            "per_group": group_infos,
        }
        if group_infos:
            usage_vals = [
                group.get("code_usage_ratio") for group in group_infos if isinstance(group.get("code_usage_ratio"), torch.Tensor)
            ]
            bit_balance_vals = [
                group.get("bit_balance_abs_error")
                for group in group_infos
                if isinstance(group.get("bit_balance_abs_error"), torch.Tensor)
            ]
            if usage_vals:
                info["code_usage_ratio"] = torch.stack(usage_vals).mean()
            if bit_balance_vals:
                info["bit_balance_abs_error"] = torch.stack(bit_balance_vals).mean()
        if lengths is not None:
            info["lengths"] = lengths

        return z_q, codes, losses, info

    def encode(
        self, z: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        if z.shape[1] != self.dim:
            raise ValueError(f"Input channel dim must equal dim={self.dim}.")

        z_groups = torch.split(z, self.group_dim, dim=1)
        code_groups = [
            quantizer.encode(z_group, lengths=lengths)
            for z_group, quantizer in zip(z_groups, self.group_quantizers, strict=True)
        ]
        return torch.cat(code_groups, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3:
            raise ValueError("Grouped wrapper expects codes shape [B, Q, N].")

        expected_codes = sum(self.codes_per_group)
        if codes.shape[1] != expected_codes:
            raise ValueError(
                f"codes second dimension must equal {expected_codes} for this wrapper."
            )

        z_q_groups: list[torch.Tensor] = []
        start = 0
        for n_codes, quantizer in zip(self.codes_per_group, self.group_quantizers, strict=True):
            end = start + n_codes
            z_q_groups.append(quantizer.decode(codes[:, start:end, :]))
            start = end

        return torch.cat(z_q_groups, dim=1)