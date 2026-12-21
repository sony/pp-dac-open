"""Base interface for optional auxiliary prediction heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BaseHead(nn.Module):
    """Common interface for auxiliary heads consuming encoder latents."""

    def forward(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError
