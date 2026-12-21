"""Collection wrapper for composing multiple discriminator modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from neural_codec.models.registry import register_discriminator

from .base import BaseDiscriminator


@register_discriminator("discriminator_collection")
class DiscriminatorCollection(nn.Module):
    """Compose multiple discriminators and return structured outputs."""

    def __init__(
        self,
        discriminators: Mapping[str, nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleDict(dict(discriminators or {}))

    def forward(self, audio: torch.Tensor) -> dict[str, dict[str, Any]]:
        outputs: dict[str, dict[str, Any]] = {}

        for name, discriminator in self.discriminators.items():
            if isinstance(discriminator, BaseDiscriminator):
                logits, feature_maps, info = discriminator(audio)
                outputs[name] = {
                    "logits": logits,
                    "feature_maps": feature_maps,
                    "info": info,
                }
                continue

            raw = discriminator(audio)
            if isinstance(raw, tuple) and len(raw) == 3:
                logits, feature_maps, info = raw
            elif isinstance(raw, tuple) and len(raw) == 2:
                logits, feature_maps = raw
                info = {}
            elif isinstance(raw, dict):
                logits = raw.get("logits")
                feature_maps = raw.get("feature_maps", [])
                info = raw.get("info", {})
            else:
                logits = raw
                feature_maps = []
                info = {}

            outputs[name] = {
                "logits": logits,
                "feature_maps": feature_maps,
                "info": info,
            }

        return outputs
