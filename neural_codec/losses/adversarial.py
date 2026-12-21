"""Adversarial loss modules for generator/discriminator training."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from neural_codec.models.registry import register_loss

from .base import BaseLoss

_VALID_AGGREGATIONS = {"sum", "mean"}


def _flatten_logits(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]

    if isinstance(value, Mapping):
        if "logits" in value:
            return _flatten_logits(value["logits"])

        logits: list[torch.Tensor] = []
        for child in value.values():
            logits.extend(_flatten_logits(child))
        return logits

    if isinstance(value, (list, tuple)):
        logits: list[torch.Tensor] = []
        for child in value:
            logits.extend(_flatten_logits(child))
        return logits

    return []


def _require_fake_disc_outputs(outputs: Mapping[str, Any]) -> list[torch.Tensor]:
    fake = outputs.get("fake_disc_outputs")
    if fake is None:
        raise KeyError("outputs must include 'fake_disc_outputs' for adversarial generator loss.")
    logits = _flatten_logits(fake)
    if not logits:
        raise ValueError("No discriminator logits found in 'fake_disc_outputs'.")
    return logits


def _require_fake_real_disc_outputs(outputs: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    fake = outputs.get("fake_disc_outputs")
    real = outputs.get("real_disc_outputs")
    if fake is None or real is None:
        raise KeyError("outputs must include both 'fake_disc_outputs' and 'real_disc_outputs'.")

    fake_logits = _flatten_logits(fake)
    real_logits = _flatten_logits(real)
    if not fake_logits or not real_logits:
        raise ValueError("Could not extract logits from discriminator outputs.")
    if len(fake_logits) != len(real_logits):
        raise ValueError("Number of fake and real logits tensors must match.")

    return fake_logits, real_logits


def _validate_aggregation(aggregation: str) -> str:
    mode = str(aggregation).lower()
    if mode not in _VALID_AGGREGATIONS:
        raise ValueError(
            f"Invalid aggregation '{aggregation}'. "
            f"Expected one of {sorted(_VALID_AGGREGATIONS)}."
        )
    return mode


def _reduce(values: Iterable[torch.Tensor], anchor: torch.Tensor, aggregation: str) -> torch.Tensor:
    values = list(values)
    if not values:
        return anchor.new_tensor(0.0)
    stacked = torch.stack(values)
    if aggregation == "mean":
        return stacked.mean()
    return stacked.sum()


@register_loss("hinge_generator")
class HingeGeneratorLoss(BaseLoss):
    """Generator hinge objective: -E[D(fake)]."""

    def __init__(self, aggregation: str = "sum") -> None:
        super().__init__()
        self.aggregation = _validate_aggregation(aggregation)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del batch, step_info
        fake_logits = _require_fake_disc_outputs(outputs)
        terms = [-logit.mean() for logit in fake_logits]
        loss = _reduce(terms, fake_logits[0], self.aggregation)
        return loss, {"hinge_generator": loss.detach()}


@register_loss("hinge_discriminator")
class HingeDiscriminatorLoss(BaseLoss):
    """Discriminator hinge objective: E[max(0, 1-D(real)) + max(0, 1+D(fake))]."""

    def __init__(self, aggregation: str = "sum") -> None:
        super().__init__()
        self.aggregation = _validate_aggregation(aggregation)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del batch, step_info
        fake_logits, real_logits = _require_fake_real_disc_outputs(outputs)

        terms = [
            F.relu(1.0 - real_logit).mean() + F.relu(1.0 + fake_logit).mean()
            for fake_logit, real_logit in zip(fake_logits, real_logits)
        ]
        loss = _reduce(terms, fake_logits[0], self.aggregation)
        return loss, {"hinge_discriminator": loss.detach()}


@register_loss("lsgan_generator")
@register_loss("dac_lsgan_generator")
class LSGANGeneratorLoss(BaseLoss):
    """DAC-like least-squares generator objective: E[(1 - D(fake))^2]."""

    def __init__(self, aggregation: str = "sum") -> None:
        super().__init__()
        self.aggregation = _validate_aggregation(aggregation)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del batch, step_info
        fake_logits = _require_fake_disc_outputs(outputs)

        terms = [((1.0 - logit) ** 2).mean() for logit in fake_logits]
        loss = _reduce(terms, fake_logits[0], self.aggregation)
        return loss, {"lsgan_generator": loss.detach()}


@register_loss("lsgan_discriminator")
@register_loss("dac_lsgan_discriminator")
class LSGANDiscriminatorLoss(BaseLoss):
    """DAC-like least-squares discriminator objective.

    E[D(fake)^2 + (1 - D(real))^2]
    """

    def __init__(self, aggregation: str = "sum") -> None:
        super().__init__()
        self.aggregation = _validate_aggregation(aggregation)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del batch, step_info
        fake_logits, real_logits = _require_fake_real_disc_outputs(outputs)

        terms = [
            (fake_logit**2).mean() + ((1.0 - real_logit) ** 2).mean()
            for fake_logit, real_logit in zip(fake_logits, real_logits)
        ]
        loss = _reduce(terms, fake_logits[0], self.aggregation)
        return loss, {"lsgan_discriminator": loss.detach()}


__all__ = [
    "HingeDiscriminatorLoss",
    "HingeGeneratorLoss",
    "LSGANDiscriminatorLoss",
    "LSGANGeneratorLoss",
]
