"""Factory helpers for codec loss modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import neural_codec.losses.adversarial  # noqa: F401
import neural_codec.losses.auxiliary  # noqa: F401
import neural_codec.losses.feature_matching  # noqa: F401
import neural_codec.losses.semantic_distill  # noqa: F401
import neural_codec.losses.spectral  # noqa: F401
import neural_codec.losses.waveform  # noqa: F401

from neural_codec.models.registry import LOSS_REGISTRY

from .base import BaseLoss
from .collection import LossCollection


def _build_from_registry(cfg: Mapping[str, Any], registry: Mapping[str, type]) -> Any:
    if "type" not in cfg:
        raise ValueError("Missing required key 'type' in config.")

    loss_type = cfg["type"]
    params = cfg.get("params", {})

    if loss_type not in registry:
        known_types = ", ".join(sorted(registry)) or "<none>"
        raise ValueError(f"Unknown loss type '{loss_type}'. Known types: {known_types}")

    return registry[loss_type](**params)


def build_loss(cfg: Mapping[str, Any]) -> BaseLoss:
    loss = _build_from_registry(cfg, LOSS_REGISTRY)
    if not isinstance(loss, BaseLoss):
        raise TypeError("Constructed loss is not a BaseLoss instance.")
    return loss


def build_loss_collection(cfg: Mapping[str, Any]) -> LossCollection:
    if "losses" not in cfg:
        raise ValueError("Loss collection config must include top-level 'losses'.")

    losses_cfg = cfg["losses"]
    if not isinstance(losses_cfg, Mapping):
        raise TypeError("'losses' must be a mapping of loss-name to config.")

    built: dict[str, BaseLoss] = {}
    weights: dict[str, float] = {}
    starts: dict[str, int] = {}

    for name, item in losses_cfg.items():
        if not isinstance(item, Mapping):
            raise TypeError(f"Loss config '{name}' must be a mapping.")

        built[name] = build_loss(item)
        weights[name] = float(item.get("weight", 1.0))
        starts[name] = int(item.get("start_step", 0))

    return LossCollection(losses=built, weights=weights, starts=starts)
