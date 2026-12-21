"""Factory helpers to construct components from config dictionaries."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import neural_codec.discriminators  # noqa: F401
import neural_codec.decoders  # noqa: F401
import neural_codec.encoders  # noqa: F401
import neural_codec.heads  # noqa: F401
import neural_codec.quantizers  # noqa: F401
from torch import nn

from .codec import NeuralCodec
from .registry import (
    DECODER_REGISTRY,
    DISCRIMINATOR_REGISTRY,
    ENCODER_REGISTRY,
    HEAD_REGISTRY,
    QUANTIZER_REGISTRY,
)


def _build_from_registry(cfg: Mapping[str, Any], registry: Mapping[str, type]) -> Any:
    if "type" not in cfg:
        raise ValueError("Missing required key 'type' in config.")

    component_type = cfg["type"]
    params = cfg.get("params", {})

    if component_type not in registry:
        known_types = ", ".join(sorted(registry)) or "<none>"
        raise ValueError(
            f"Unknown component type '{component_type}'. Known types: {known_types}"
        )

    cls = registry[component_type]
    return cls(**params)


def build_encoder(cfg: Mapping[str, Any]) -> Any:
    """Build an encoder instance from config.

    Expected config format:
    {
        "type": "name_in_registry",
        "params": {...}
    }
    """
    return _build_from_registry(cfg, ENCODER_REGISTRY)


def build_decoder(cfg: Mapping[str, Any]) -> Any:
    """Build a decoder instance from config.

    Expected config format:
    {
        "type": "name_in_registry",
        "params": {...}
    }
    """
    return _build_from_registry(cfg, DECODER_REGISTRY)


def build_quantizer(cfg: Mapping[str, Any]) -> Any:
    """Build a quantizer instance from config.

    Legacy config format:
    {
        "type": "name_in_registry",
        "params": {...}
    }

    Milestone-A normalized format:
    {
        "family": {"type": "vq|fsq|lfq|bsq", "params": {...}},
        "topology": {"type": "single|residual|grouped", "params": {...}}
    }

    Topology may also be a list to compose wrappers in sequence.
    """
    if "family" in cfg:
        return _build_quantizer_with_family_topology(cfg)

    return _build_from_registry(cfg, QUANTIZER_REGISTRY)


def _resolve_family_type(family_type: str) -> str:
    aliases = {
        "vq": "dac_style_vector_quantizer",
        "fsq": "finite_scalar_quantizer",
        "vqpt_fsq": "vqpt_fsq_quantizer",
        "lfq": "lookup_free_quantizer",
        "bsq": "lookup_free_quantizer",
    }
    return aliases.get(family_type, family_type)


def _build_quantizer_with_family_topology(cfg: Mapping[str, Any]) -> Any:
    family_cfg = cfg.get("family")
    if not isinstance(family_cfg, Mapping):
        raise TypeError("Config key 'family' must be a mapping.")

    family_type = family_cfg.get("type")
    if not isinstance(family_type, str) or not family_type.strip():
        raise ValueError("Config key 'family.type' must be a non-empty string.")

    resolved_family_cfg = {
        "type": _resolve_family_type(family_type),
        "params": deepcopy(dict(family_cfg.get("params", {}))),
    }

    # BSQ uses the lookup-free quantizer with explicit BSQ mode.
    if family_type == "bsq":
        resolved_family_cfg["params"]["spherical"] = True
        resolved_family_cfg["params"]["quantizer_type"] = "bsq"

    topology_cfg = cfg.get("topology", {"type": "single", "params": {}})
    topology_items: list[Mapping[str, Any]]
    if isinstance(topology_cfg, list):
        topology_items = topology_cfg
    elif isinstance(topology_cfg, Mapping):
        topology_items = [topology_cfg]
    else:
        raise TypeError("Config key 'topology' must be a mapping or list of mappings.")

    current_cfg = resolved_family_cfg
    current_quantizer = build_quantizer(current_cfg)

    for item in topology_items:
        if not isinstance(item, Mapping):
            raise TypeError("Each topology item must be a mapping.")

        topology_type = item.get("type", "single")
        params = deepcopy(dict(item.get("params", {})))

        if topology_type in {"single", "none"}:
            continue

        if topology_type in {"residual", "vertical"}:
            wrapper_cfg = {
                "type": "residual_quantizer_wrapper",
                "params": {
                    "family_config": current_cfg,
                    "num_quantizers": int(params.get("num_quantizers", 1)),
                    "quantizer_dropout": float(params.get("quantizer_dropout", 0.0)),
                    "residual_mode": str(params.get("residual_mode", "auto")),
                },
            }
        elif topology_type in {"grouped", "horizontal"}:
            if "dim" not in params:
                base_params = dict(current_cfg.get("params", {}))
                if "dim" not in base_params:
                    raise ValueError(
                        "Grouped topology requires 'dim' in topology params or family params."
                    )
                params["dim"] = int(base_params["dim"])

            wrapper_cfg = {
                "type": "grouped_quantizer_wrapper",
                "params": {
                    "family_config": current_cfg,
                    "dim": int(params["dim"]),
                    "num_groups": int(params.get("num_groups", 1)),
                },
            }
        else:
            raise ValueError(
                "Unsupported topology type "
                f"'{topology_type}'. Expected single/residual/grouped variants."
            )

        current_cfg = wrapper_cfg
        current_quantizer = build_quantizer(current_cfg)

    return current_quantizer


def build_head(cfg: Mapping[str, Any]) -> Any:
    """Build an auxiliary head instance from config.

    Expected config format:
    {
        "type": "name_in_registry",
        "params": {...}
    }
    """
    return _build_from_registry(cfg, HEAD_REGISTRY)


def build_discriminator(cfg: Mapping[str, Any]) -> Any:
    """Build a discriminator instance from config.

    Expected config format:
    {
        "type": "name_in_registry",
        "params": {...}
    }
    """
    return _build_from_registry(cfg, DISCRIMINATOR_REGISTRY)


def build_discriminator_collection(cfg: Mapping[str, Any]) -> Any:
    """Build a discriminator collection from named discriminator configs.

    Expected config format:
    {
        "discriminators": {
            "name": {"type": ..., "params": ...},
            ...
        }
    }
    """
    from neural_codec.discriminators.collection import DiscriminatorCollection

    if "discriminators" not in cfg:
        raise ValueError("Missing required key 'discriminators' in config.")

    discriminator_cfg = cfg["discriminators"]
    if not isinstance(discriminator_cfg, Mapping):
        raise TypeError("Config key 'discriminators' must be a mapping.")

    built = {
        name: build_discriminator(sub_cfg)
        for name, sub_cfg in discriminator_cfg.items()
    }
    return DiscriminatorCollection(discriminators=built)


def build_codec(cfg: Mapping[str, Any]) -> NeuralCodec:
    """Build a full codec model from nested component configs.

    Expected format:
    {
        "encoder": {"type": ..., "params": ...},
        "quantizer": {"type": ..., "params": ...},
        "decoder": {"type": ..., "params": ...},
    }
    """
    required = ("encoder", "quantizer", "decoder")
    missing = [name for name in required if name not in cfg]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Missing required top-level codec config keys: {missing_str}")

    encoder = build_encoder(cfg["encoder"])
    quantizer = build_quantizer(cfg["quantizer"])
    decoder = build_decoder(cfg["decoder"])

    auxiliary_heads_cfg = cfg.get("auxiliary_heads", {})
    if not isinstance(auxiliary_heads_cfg, Mapping):
        raise TypeError("Config key 'auxiliary_heads' must be a mapping when provided.")

    auxiliary_heads = nn.ModuleDict(
        {name: build_head(head_cfg) for name, head_cfg in auxiliary_heads_cfg.items()}
    )

    return NeuralCodec(
        encoder=encoder,
        quantizer=quantizer,
        decoder=decoder,
        auxiliary_heads=auxiliary_heads,
    )
