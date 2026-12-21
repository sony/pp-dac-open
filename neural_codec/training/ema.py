"""Generator Exponential Moving Average (EMA) utilities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


class GeneratorEMA:
    """Maintains detached FP32 EMA shadow parameters for a generator module.

    Tracks floating-point tensors from ``model.named_parameters()`` rather than
    calling ``copy.deepcopy(model)``, which avoids failures on legacy
    ``torch.nn.utils.weight_norm`` non-leaf ``.weight`` attributes.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        start_step: int = 0,
        update_every: int = 1,
        use_warmup: bool = True,
    ) -> None:
        self.decay = float(decay)
        if not (0.0 <= self.decay < 1.0):
            raise ValueError(f"EMA decay must satisfy 0.0 <= decay < 1.0, got {self.decay}.")
        self.start_step = int(start_step)
        if self.start_step < 0:
            raise ValueError(f"EMA start_step must be >= 0, got {self.start_step}.")
        self.update_every = int(update_every)
        if self.update_every <= 0:
            raise ValueError(f"EMA update_every must be > 0, got {self.update_every}.")
        self.use_warmup = bool(use_warmup)

        self._param_names: list[str] = []
        self._shadow_params: list[torch.Tensor] = []
        self._bound_model_id: int = id(model)
        self._bound_params: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if not param.is_floating_point():
                continue
            self._param_names.append(name)
            self._shadow_params.append(param.detach().clone().to(dtype=torch.float32))
            self._bound_params.append(param)

        self.num_updates: int = 0
        self._started: bool = self.start_step == 0

    @property
    def is_active(self) -> bool:
        """Whether EMA shadow parameters are initialized and ready for evaluation."""
        return self._started

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(self._param_names)

    def current_decay(self, num_updates: int | None = None) -> float:
        """Compute effective EMA decay with optional step warmup."""
        if not self.use_warmup:
            return self.decay
        steps = self.num_updates if num_updates is None else int(num_updates)
        warmup_decay = (1.0 + float(steps)) / (10.0 + float(steps))
        return min(self.decay, warmup_decay)

    def _get_tracked_params(self, model: nn.Module) -> list[torch.Tensor]:
        if id(model) == self._bound_model_id:
            return self._bound_params
        named = dict(model.named_parameters())
        params: list[torch.Tensor] = []
        for name in self._param_names:
            param = named.get(name)
            if param is None:
                raise KeyError(f"Tracked EMA parameter '{name}' not found in model.")
            params.append(param)
        return params

    def _ensure_device(self, params: list[torch.Tensor]) -> None:
        if not self._shadow_params or not params:
            return
        if self._shadow_params[0].device == params[0].device:
            return
        self._shadow_params = [
            shadow.to(device=param.device, non_blocking=True)
            for shadow, param in zip(self._shadow_params, params, strict=True)
        ]

    def to(self, device: torch.device | str) -> GeneratorEMA:
        target = torch.device(device)
        if self._shadow_params and self._shadow_params[0].device != target:
            self._shadow_params = [
                shadow.to(device=target, non_blocking=True)
                for shadow in self._shadow_params
            ]
        return self

    def sync_started_state(self, generator_step: int) -> None:
        self._started = int(generator_step) >= self.start_step

    @torch.no_grad()
    def copy_from(self, model: nn.Module) -> None:
        """Overwrite all EMA shadow tensors from the current model parameters."""
        params = self._get_tracked_params(model)
        if not params:
            return
        self._ensure_device(params)
        if all(p.dtype == torch.float32 for p in params):
            torch._foreach_copy_(self._shadow_params, [p.detach() for p in params])
        else:
            for shadow, param in zip(self._shadow_params, params, strict=True):
                shadow.copy_(param.detach().to(dtype=torch.float32))

    @torch.no_grad()
    def copy_missing_from(self, model: nn.Module, param_names: Iterable[str]) -> None:
        """Initialize a subset of shadow tensors from the current model parameters."""
        missing_set = set(param_names)
        if not missing_set:
            return
        named = dict(model.named_parameters())
        for idx, name in enumerate(self._param_names):
            if name not in missing_set:
                continue
            param = named.get(name)
            if param is None:
                raise KeyError(f"Tracked EMA parameter '{name}' not found in model.")
            self._shadow_params[idx] = param.detach().clone().to(dtype=torch.float32)

    @torch.no_grad()
    def update(self, model: nn.Module, *, generator_step: int) -> bool:
        """Update EMA shadow parameters after a generator optimizer step.

        Returns True when an EMA lerp update was applied on this step.
        """
        g_step = int(generator_step)
        if g_step < self.start_step:
            return False

        if not self._started:
            self.copy_from(model)
            self._started = True
            if g_step == self.start_step:
                return False

        if (g_step - self.start_step) % self.update_every != 0:
            return False

        params = self._get_tracked_params(model)
        if not params:
            self.num_updates += 1
            return True

        self._ensure_device(params)
        next_updates = self.num_updates + 1
        eff_decay = self.current_decay(next_updates)
        weight = 1.0 - eff_decay

        if all(p.dtype == torch.float32 for p in params):
            torch._foreach_lerp_(self._shadow_params, [p.detach() for p in params], weight)
        else:
            src_fp32 = [p.detach().to(dtype=torch.float32) for p in params]
            torch._foreach_lerp_(self._shadow_params, src_fp32, weight)

        self.num_updates = next_updates
        return True

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights into ``model`` and restore on exit."""
        if not self._started or not self._shadow_params:
            yield
            return

        params = self._get_tracked_params(model)
        self._ensure_device(params)
        backup = [p.detach().clone() for p in params]
        try:
            with torch.no_grad():
                if all(p.dtype == torch.float32 for p in params):
                    torch._foreach_copy_(params, self._shadow_params)
                else:
                    for param, shadow in zip(params, self._shadow_params, strict=True):
                        param.copy_(shadow.to(dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(params, backup)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "start_step": self.start_step,
            "update_every": self.update_every,
            "use_warmup": self.use_warmup,
            "num_updates": self.num_updates,
            "started": self._started,
            "shadow_params": {
                name: tensor.detach().cpu().to(dtype=torch.float32)
                for name, tensor in zip(self._param_names, self._shadow_params, strict=True)
            },
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> list[str]:
        """Restore EMA shadow tensors and update counters from a checkpoint payload.

        Returns the list of tracked parameter names missing from ``state_dict``
        (for example when warm-starting into a model with newly added heads).
        """
        if not isinstance(state_dict, Mapping):
            raise TypeError(f"Expected mapping for ema_state_dict, got {type(state_dict)!r}.")

        shadow_mapping = state_dict.get("shadow_params")
        if not isinstance(shadow_mapping, Mapping):
            raise ValueError("ema_state_dict must contain a 'shadow_params' mapping.")

        num_updates = int(state_dict.get("num_updates", 0))
        if num_updates < 0:
            raise ValueError(f"ema_state_dict.num_updates must be >= 0, got {num_updates}.")
        self.num_updates = num_updates
        self._started = bool(state_dict.get("started", num_updates > 0 or self.start_step == 0))

        missing_names: list[str] = []
        for idx, name in enumerate(self._param_names):
            loaded = shadow_mapping.get(name)
            if loaded is None:
                missing_names.append(name)
                continue
            if not isinstance(loaded, torch.Tensor):
                raise TypeError(
                    f"ema_state_dict['shadow_params'][{name!r}] must be a torch.Tensor, "
                    f"got {type(loaded)!r}."
                )
            target = self._shadow_params[idx]
            if tuple(loaded.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for EMA parameter '{name}': "
                    f"checkpoint={tuple(loaded.shape)}, expected={tuple(target.shape)}."
                )
            self._shadow_params[idx] = loaded.detach().clone().to(
                device=target.device,
                dtype=torch.float32,
            )

        return missing_names


def apply_ema_shadow_to_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    ema_state_dict: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Overlay EMA shadow parameters onto a model state_dict, preserving buffers."""
    shadow_mapping = ema_state_dict.get("shadow_params")
    if not isinstance(shadow_mapping, Mapping):
        raise ValueError("Checkpoint ema_state_dict is missing 'shadow_params' mapping.")

    merged = dict(state_dict)
    matched = 0
    for name, target in state_dict.items():
        shadow = shadow_mapping.get(name)
        if shadow is None:
            continue
        if not isinstance(shadow, torch.Tensor):
            raise TypeError(
                f"ema_state_dict['shadow_params'][{name!r}] must be a torch.Tensor, "
                f"got {type(shadow)!r}."
            )
        if tuple(shadow.shape) != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch applying EMA shadow parameter '{name}': "
                f"ema={tuple(shadow.shape)}, model={tuple(target.shape)}."
            )
        merged[name] = shadow.to(dtype=target.dtype)
        matched += 1

    if matched == 0:
        raise ValueError(
            "Checkpoint ema_state_dict['shadow_params'] matched zero keys in model state_dict."
        )
    return merged
