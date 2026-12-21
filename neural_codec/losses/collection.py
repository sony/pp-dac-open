"""Composable weighted loss collection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .base import BaseLoss


class LossCollection(nn.Module):
    """Aggregate a set of named losses with weights and optional start steps."""

    def __init__(self, losses: Mapping[str, BaseLoss], weights: Mapping[str, float], starts: Mapping[str, int]) -> None:
        super().__init__()
        self.losses = nn.ModuleDict(losses)
        self.weights = dict(weights)
        self.starts = dict(starts)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
        include_loss_names: set[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        step_info = step_info or {}
        global_step = int(step_info.get("global_step", 0))
        compute_diagnostic_losses = bool(step_info.get("compute_diagnostic_losses", True))
        include_set = set(include_loss_names) if include_loss_names is not None else None

        # Keep gradients attached by anchoring on the current prediction tensor.
        audio_hat = outputs.get("audio_hat")
        if not isinstance(audio_hat, torch.Tensor):
            raise KeyError("outputs must include tensor key 'audio_hat'.")
        total = audio_hat.new_tensor(0.0)
        logs: dict[str, torch.Tensor] = {}
        detached_outputs: dict[str, Any] | None = None

        for name, module in self.losses.items():
            if include_set is not None and name not in include_set:
                continue
            start_step = int(self.starts.get(name, 0))
            if global_step < start_step:
                continue

            weight = float(self.weights.get(name, 1.0))
            if weight == 0.0:
                if not compute_diagnostic_losses:
                    continue
                if detached_outputs is None:
                    detached_outputs = {
                        key: (val.detach() if isinstance(val, torch.Tensor) else val)
                        for key, val in outputs.items()
                    }
                with torch.no_grad():
                    loss_value, loss_logs = module(detached_outputs, batch, step_info)
                logs[f"loss/{name}"] = loss_value.detach()
                logs[f"loss/{name}_weighted"] = loss_value.new_tensor(0.0)
                for key, value in loss_logs.items():
                    logs[f"loss/{name}/{key}"] = value.detach()
                continue

            loss_value, loss_logs = module(outputs, batch, step_info)
            weighted = weight * loss_value
            total = total + weighted

            logs[f"loss/{name}"] = loss_value.detach()
            logs[f"loss/{name}_weighted"] = weighted.detach()
            for key, value in loss_logs.items():
                logs[f"loss/{name}/{key}"] = value.detach()

        logs["loss/total"] = total.detach()
        return total, logs
