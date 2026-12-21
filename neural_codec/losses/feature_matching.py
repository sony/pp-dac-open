"""Feature-matching loss for adversarial training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from neural_codec.models.registry import register_loss

from .base import BaseLoss

_VALID_AGGREGATIONS = {"sum", "mean", "friendly_sa"}


def _extract_feature_maps(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]

    if isinstance(value, Mapping):
        if "feature_maps" in value:
            return _extract_feature_maps(value["feature_maps"])

        feature_maps: list[torch.Tensor] = []
        for child in value.values():
            feature_maps.extend(_extract_feature_maps(child))
        return feature_maps

    if isinstance(value, (list, tuple)):
        feature_maps: list[torch.Tensor] = []
        for child in value:
            feature_maps.extend(_extract_feature_maps(child))
        return feature_maps

    return []


def _split_feature_maps(feature_maps: list[torch.Tensor], counts: Sequence[int]) -> list[list[torch.Tensor]]:
    groups: list[list[torch.Tensor]] = []
    start = 0
    for raw_count in counts:
        count = int(raw_count)
        if count < 0:
            raise ValueError("feature_maps_per_branch must contain non-negative integers.")
        end = start + count
        groups.append(feature_maps[start:end])
        start = end

    if start != len(feature_maps):
        raise ValueError(
            "feature_maps_per_branch does not match the number of extracted feature maps."
        )

    return groups


def _extract_feature_map_groups(value: Any) -> list[list[torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        return [[value]]

    if isinstance(value, Mapping):
        if "feature_maps" in value:
            feature_maps = _extract_feature_maps(value["feature_maps"])
            info = value.get("info", {})
            if isinstance(info, Mapping):
                branch_counts = info.get("feature_maps_per_branch")
            else:
                branch_counts = None

            if branch_counts is None:
                return [feature_maps] if feature_maps else []

            if not isinstance(branch_counts, Sequence):
                raise TypeError("feature_maps_per_branch must be a sequence of integers.")

            return _split_feature_maps(feature_maps, branch_counts)

        feature_map_groups: list[list[torch.Tensor]] = []
        for child in value.values():
            feature_map_groups.extend(_extract_feature_map_groups(child))
        return feature_map_groups

    if isinstance(value, (list, tuple)):
        feature_map_groups: list[list[torch.Tensor]] = []
        for child in value:
            feature_map_groups.extend(_extract_feature_map_groups(child))
        return feature_map_groups

    return []


@register_loss("feature_matching")
class FeatureMatchingLoss(BaseLoss):
    """L1 feature matching between fake and real discriminator features."""

    def __init__(self, detach_real: bool = True, aggregation: str = "sum") -> None:
        super().__init__()
        self.detach_real = bool(detach_real)
        self.aggregation = self._validate_aggregation(aggregation)

    @staticmethod
    def _validate_aggregation(aggregation: str) -> str:
        mode = str(aggregation).lower()
        if mode not in _VALID_AGGREGATIONS:
            raise ValueError(
                f"Invalid aggregation '{aggregation}'. "
                f"Expected one of {sorted(_VALID_AGGREGATIONS)}."
            )
        return mode

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del batch, step_info
        fake = outputs.get("fake_disc_outputs")
        real = outputs.get("real_disc_outputs")
        if fake is None or real is None:
            raise KeyError("outputs must include both 'fake_disc_outputs' and 'real_disc_outputs'.")

        fake_maps = _extract_feature_maps(fake)
        real_maps = _extract_feature_maps(real)
        if not fake_maps or not real_maps:
            raise ValueError("Could not extract discriminator feature maps.")
        if len(fake_maps) != len(real_maps):
            raise ValueError("Number of fake and real feature maps must match.")

        if self.aggregation == "friendly_sa":
            fake_groups = _extract_feature_map_groups(fake)
            real_groups = _extract_feature_map_groups(real)
            if not fake_groups or not real_groups:
                raise ValueError("Could not extract grouped discriminator feature maps.")
            if len(fake_groups) != len(real_groups):
                raise ValueError("Number of fake and real feature-map groups must match.")

            branch_terms = []
            for fake_group, real_group in zip(fake_groups, real_groups):
                if len(fake_group) != len(real_group):
                    raise ValueError("Number of fake and real feature maps per branch must match.")

                map_terms = []
                for fake_map, real_map in zip(fake_group, real_group):
                    target = real_map.detach() if self.detach_real else real_map
                    map_terms.append(F.l1_loss(fake_map, target))

                branch_terms.append(torch.stack(map_terms).mean())

            loss = torch.stack(branch_terms).sum()
        else:
            terms = []
            for fake_map, real_map in zip(fake_maps, real_maps):
                target = real_map.detach() if self.detach_real else real_map
                terms.append(F.l1_loss(fake_map, target))

            stacked = torch.stack(terms)
            loss = stacked.mean() if self.aggregation == "mean" else stacked.sum()
        return loss, {"feature_matching": loss.detach()}


__all__ = ["FeatureMatchingLoss"]
