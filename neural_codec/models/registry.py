"""Registries for codec components."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar


T = TypeVar("T")

ENCODER_REGISTRY: dict[str, type] = {}
DECODER_REGISTRY: dict[str, type] = {}
QUANTIZER_REGISTRY: dict[str, type] = {}
HEAD_REGISTRY: dict[str, type] = {}
DISCRIMINATOR_REGISTRY: dict[str, type] = {}
LOSS_REGISTRY: dict[str, type] = {}


def register_encoder(name: str) -> Callable[[type[T]], type[T]]:
    """Register an encoder class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in ENCODER_REGISTRY:
            raise ValueError(f"Encoder '{name}' is already registered.")
        ENCODER_REGISTRY[name] = cls
        return cls

    return wrapper


def register_quantizer(name: str) -> Callable[[type[T]], type[T]]:
    """Register a quantizer class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in QUANTIZER_REGISTRY:
            raise ValueError(f"Quantizer '{name}' is already registered.")
        QUANTIZER_REGISTRY[name] = cls
        return cls

    return wrapper


def register_decoder(name: str) -> Callable[[type[T]], type[T]]:
    """Register a decoder class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in DECODER_REGISTRY:
            raise ValueError(f"Decoder '{name}' is already registered.")
        DECODER_REGISTRY[name] = cls
        return cls

    return wrapper


def register_loss(name: str) -> Callable[[type[T]], type[T]]:
    """Register a loss class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in LOSS_REGISTRY:
            raise ValueError(f"Loss '{name}' is already registered.")
        LOSS_REGISTRY[name] = cls
        return cls

    return wrapper


def register_head(name: str) -> Callable[[type[T]], type[T]]:
    """Register an auxiliary head class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in HEAD_REGISTRY:
            raise ValueError(f"Head '{name}' is already registered.")
        HEAD_REGISTRY[name] = cls
        return cls

    return wrapper


def register_discriminator(name: str) -> Callable[[type[T]], type[T]]:
    """Register a discriminator class by a configuration-facing name."""

    def wrapper(cls: type[T]) -> type[T]:
        if name in DISCRIMINATOR_REGISTRY:
            raise ValueError(f"Discriminator '{name}' is already registered.")
        DISCRIMINATOR_REGISTRY[name] = cls
        return cls

    return wrapper
