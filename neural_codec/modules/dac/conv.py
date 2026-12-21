"""DAC-style convolution helpers."""

from __future__ import annotations

from torch import nn
from torch.nn.utils import weight_norm


def WNConv1d(*args, **kwargs) -> nn.Module:
    """Weight-normalized Conv1d layer used by DAC."""
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    """Weight-normalized ConvTranspose1d layer used by DAC."""
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))
