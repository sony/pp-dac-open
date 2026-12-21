"""Base interfaces for modular codec losses."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BaseLoss(nn.Module):
    """Common interface for loss modules.

    Loss modules consume model outputs and the current batch, and return
    a scalar loss value plus optional log scalars.
    """

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError
