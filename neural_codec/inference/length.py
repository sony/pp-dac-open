"""Inference-only helpers for enforcing waveform sample length."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

LengthMode = Literal["crop", "pad", "crop_or_pad"]


def enforce_num_samples(
    audio: torch.Tensor,
    target_num_samples: int,
    mode: LengthMode = "crop_or_pad",
) -> torch.Tensor:
    """Adjust waveform length on the last dimension.

    This utility is intended for inference or analysis workflows where a fixed
    output length is required, without modifying training-time model behavior.

    Args:
        audio: Waveform tensor with shape [..., T].
        target_num_samples: Desired output sample length.
        mode: Adjustment policy:
            - "crop": only crop when output is longer than target.
            - "pad": only right-pad zeros when output is shorter than target.
            - "crop_or_pad": enforce exact target by cropping or right-padding.

    Returns:
        Length-adjusted waveform tensor.
    """
    if target_num_samples <= 0:
        raise ValueError("target_num_samples must be positive.")
    if mode not in {"crop", "pad", "crop_or_pad"}:
        raise ValueError("mode must be one of: 'crop', 'pad', 'crop_or_pad'.")

    current = audio.shape[-1]
    if current == target_num_samples:
        return audio

    if current > target_num_samples:
        if mode in {"crop", "crop_or_pad"}:
            return audio[..., :target_num_samples]
        return audio

    pad_right = target_num_samples - current
    if mode in {"pad", "crop_or_pad"}:
        return F.pad(audio, (0, pad_right))
    return audio
