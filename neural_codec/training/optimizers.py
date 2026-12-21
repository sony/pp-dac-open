"""Optimizer construction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch.optim import lr_scheduler
from torch import nn
from torch.optim import Adam, AdamW, Optimizer


def build_optimizer(module: nn.Module, cfg: Mapping[str, Any]) -> Optimizer:
    """Build an optimizer from a small config mapping.

    Expected keys:
    - type: "adam" or "adamw"
    - lr: learning rate
    - weight_decay: optional weight decay
    - betas: optional beta tuple/list
    """

    opt_type = str(cfg.get("type", "adamw")).lower()
    lr = float(cfg.get("lr", 3e-4))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    betas = cfg.get("betas", (0.9, 0.999))

    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError("'betas' must be a tuple/list of length 2.")

    params = list(module.parameters())
    use_fused = bool(params) and all(p.is_cuda and p.is_floating_point() for p in params)

    if opt_type == "adam":
        return Adam(params, lr=lr, betas=tuple(betas), weight_decay=weight_decay, fused=use_fused)
    if opt_type == "adamw":
        return AdamW(params, lr=lr, betas=tuple(betas), weight_decay=weight_decay, fused=use_fused)

    raise ValueError(f"Unsupported optimizer type '{opt_type}'. Supported: adam, adamw")


def build_scheduler(
    optimizer: Optimizer,
    cfg: Mapping[str, Any] | None,
    *,
    max_steps: int | None = None,
) -> lr_scheduler.LRScheduler | None:
    """Build a learning-rate scheduler from a small config mapping.

    Supported scheduler types:
    - "exponential": torch.optim.lr_scheduler.ExponentialLR
    - "warmup_cosine": Linear warmup followed by cosine annealing
    - "none": disable scheduler
    """

    if cfg is None:
        return None

    scheduler_type = str(cfg.get("type", "none")).strip().lower()
    if scheduler_type in {"", "none", "null"}:
        return None

    if scheduler_type in {"exponential", "exponentiallr"}:
        gamma = float(cfg.get("gamma", 0.999996))
        if not (0.0 < gamma < 1.0):
            raise ValueError("Scheduler 'exponential' requires 0 < gamma < 1.")
        return lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    if scheduler_type in {"warmup_cosine", "warmup+cosine", "warmup_cosine_annealing"}:
        warmup_steps = int(cfg.get("warmup_steps", 0))
        total_steps_cfg = cfg.get("total_steps")
        total_steps = int(total_steps_cfg) if total_steps_cfg is not None else None
        if total_steps is None:
            total_steps = max_steps

        if total_steps is None or int(total_steps) <= 0:
            raise ValueError(
                "Scheduler 'warmup_cosine' requires positive 'total_steps' in config "
                "or a positive trainer max_steps."
            )
        if warmup_steps < 0:
            raise ValueError("Scheduler 'warmup_cosine' requires warmup_steps >= 0.")
        if warmup_steps >= total_steps:
            raise ValueError("Scheduler 'warmup_cosine' requires warmup_steps < total_steps.")

        min_lr = float(cfg.get("min_lr", 0.0))
        if min_lr < 0.0:
            raise ValueError("Scheduler 'warmup_cosine' requires min_lr >= 0.")

        if warmup_steps == 0:
            return lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(total_steps),
                eta_min=min_lr,
            )

        warmup = lr_scheduler.LinearLR(
            optimizer,
            start_factor=float(cfg.get("warmup_start_factor", 1e-6)),
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(total_steps) - warmup_steps,
            eta_min=min_lr,
        )
        return lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )

    raise ValueError(
        "Unsupported scheduler type "
        f"'{scheduler_type}'. Supported: exponential, warmup_cosine, none"
    )
