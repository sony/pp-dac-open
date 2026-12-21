"""Waveform-domain reconstruction losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from neural_codec.models.registry import register_loss

from .base import BaseLoss


def _get_audio_tensors(
    outputs: dict[str, Any],
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    if "audio_hat" not in outputs:
        raise KeyError("outputs must include 'audio_hat'.")
    if "audio" not in batch:
        raise KeyError("batch must include 'audio'.")

    audio_hat = outputs["audio_hat"]
    audio = batch["audio"]
    if not isinstance(audio_hat, torch.Tensor) or not isinstance(audio, torch.Tensor):
        raise TypeError("'audio_hat' and 'audio' must both be torch.Tensor values.")

    return audio_hat, audio


@register_loss("waveform_l1")
class WaveformL1Loss(BaseLoss):
    """Sample-wise L1 waveform reconstruction loss."""

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        audio_hat, audio = _get_audio_tensors(outputs, batch)
        loss = F.l1_loss(audio_hat, audio)
        return loss, {"waveform_l1": loss.detach()}


@register_loss("waveform_mse")
class WaveformMSELoss(BaseLoss):
    """Sample-wise L2 waveform reconstruction loss."""

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        audio_hat, audio = _get_audio_tensors(outputs, batch)
        loss = F.mse_loss(audio_hat, audio)
        return loss, {"waveform_mse": loss.detach()}
