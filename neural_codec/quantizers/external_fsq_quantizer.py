"""Debug-only FSQ adapter backed by local vector-quantize-pytorch."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch

from neural_codec.models.registry import register_quantizer

from .base import BaseQuantizer


def _resolve_vqpt_root() -> Path:
    env_root = os.getenv("VQPT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    # this file: <repo>/neural_codec/quantizers/external_fsq_quantizer.py
    repo_parent = Path(__file__).resolve().parents[3]
    return repo_parent / "vector-quantize-pytorch"


def _load_vqpt_fsq_class():
    vqpt_root = _resolve_vqpt_root()
    if not vqpt_root.exists():
        raise ImportError(
            "vector-quantize-pytorch repository not found. "
            f"Expected at {vqpt_root}. "
            "Set VQPT_ROOT to override."
        )

    root_str = str(vqpt_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from vector_quantize_pytorch.finite_scalar_quantization import FSQ

    return FSQ


@register_quantizer("vqpt_fsq_quantizer")
class VectorQuantizePytorchFSQQuantizer(BaseQuantizer):
    """Adapter to run external vector-quantize-pytorch FSQ in neural_codec."""

    family = "vqpt_fsq"

    def __init__(
        self,
        dim: int,
        levels: int | list[int] | tuple[int, ...] = 8,
        codebook_dim: int | None = None,
        preserve_symmetry: bool = True,
        bound_hard_clamp: bool = False,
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

        self.dim = int(dim)
        self.levels = levels_list
        self.codebook_dim = int(codebook_dim)
        self.preserve_symmetry = bool(preserve_symmetry)
        self.bound_hard_clamp = bool(bound_hard_clamp)
        self.commitment_weight = float(commitment_weight)
        self.codebook_weight = float(codebook_weight)

        fsq_cls = _load_vqpt_fsq_class()
        self.fsq = fsq_cls(
            levels=self.levels,
            dim=self.dim,
            channel_first=True,
            return_indices=True,
            preserve_symmetry=self.preserve_symmetry,
            bound_hard_clamp=self.bound_hard_clamp,
        )

    def _normalize_indices(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.ndim == 2:
            return indices.unsqueeze(1)
        if indices.ndim == 3:
            if indices.shape[1] == 1:
                return indices
            if indices.shape[2] == 1:
                return indices.transpose(1, 2).contiguous()
        raise ValueError(f"Unexpected FSQ indices shape: {tuple(indices.shape)}")

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_losses: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        z_q, indices = self.fsq(z)
        if indices is None:
            raise RuntimeError("External FSQ returned indices=None with return_indices=True.")

        codes = self._normalize_indices(indices)

        losses: dict[str, torch.Tensor] = {}
        info: dict[str, Any] = {
            "family": self.family,
            "levels": self.levels,
            "codebook_dim": self.codebook_dim,
            "preserve_symmetry": self.preserve_symmetry,
        }

        if compute_losses:
            # Debug path: keep losses explicit and finite while reconstruction-only
            # experiments use zero quantizer loss weights.
            zero = z.new_tensor(0.0)
            losses = {
                "commitment_loss": zero,
                "codebook_loss": zero,
            }

        if lengths is not None:
            info["lengths"] = lengths

        return z_q, codes, losses, info

    def encode(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del lengths
        _, indices = self.fsq(z)
        if indices is None:
            raise RuntimeError("External FSQ returned indices=None with return_indices=True.")
        return self._normalize_indices(indices)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim == 3:
            if codes.shape[1] == 1:
                indices = codes[:, 0, :]
            elif codes.shape[2] == 1:
                indices = codes[:, :, 0]
            else:
                raise ValueError("vqpt_fsq expects codes shape [B, 1, N] or [B, N].")
        elif codes.ndim == 2:
            indices = codes
        else:
            raise ValueError("vqpt_fsq expects codes shape [B, 1, N] or [B, N].")

        return self.fsq.indices_to_codes(indices.long())
