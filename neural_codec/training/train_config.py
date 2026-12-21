"""Training configuration and component-construction helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from neural_codec.data import WaveformDataModule, load_audio_paths_from_manifests
from neural_codec.losses.builders import build_loss_collection
from neural_codec.models.builders import build_codec, build_discriminator_collection
from neural_codec.training.lightning_module import ReconstructionLightningModule
from neural_codec.utils import validate_train_config


def make_path_resolver(project_root: Path) -> Callable[[str], Path]:
    """Create a resolver for config-relative paths under project root."""

    def _resolve_path(path_like: str) -> Path:
        path = Path(path_like)
        if path.is_absolute():
            return path
        return project_root / path

    return _resolve_path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected mapping YAML at {path}, got {type(loaded)!r}")
    return loaded


def _deep_merge_dict(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mapping overrides into a dict and return a new dict."""
    merged: dict[str, Any] = dict(base)
    for key, value in overrides.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_profile_path(profile: str, *, resolve_path: Callable[[str], Path], project_root: Path) -> Path:
    profile_path = Path(profile)
    if profile_path.suffix in {".yaml", ".yml"}:
        return resolve_path(str(profile_path))
    return project_root / "configs" / "train" / "profiles" / f"{profile}.yaml"


def resolve_train_cfg(
    *,
    profile: str | None,
    config: str | None,
    resolve_path: Callable[[str], Path],
    project_root: Path,
) -> tuple[dict[str, Any], str]:
    if profile and config:
        raise ValueError("Pass only one of --profile or --config.")

    if config:
        cfg_path = resolve_path(config)
        cfg = load_yaml(cfg_path)
        validate_train_config(cfg, resolve_path=resolve_path)
        return cfg, str(cfg_path)

    selected_profile = profile or "reconstruction_only"
    profile_cfg = load_yaml(_resolve_profile_path(selected_profile, resolve_path=resolve_path, project_root=project_root))
    train_config_rel = profile_cfg.get("train_config")
    if not isinstance(train_config_rel, str):
        raise ValueError("Profile config must include string key 'train_config'.")

    cfg_path = resolve_path(train_config_rel)
    cfg = load_yaml(cfg_path)
    validate_train_config(cfg, resolve_path=resolve_path)
    return cfg, str(cfg_path)


def build_datamodule_from_cfg(
    *,
    cfg: dict[str, Any],
    seed: int,
    resolve_path: Callable[[str], Path],
) -> WaveformDataModule:
    data_cfg = dict(cfg.get("data", {}))
    train_roots = data_cfg.get("train_roots")
    val_roots = data_cfg.get("val_roots")

    train_files: list[str] | None = None
    val_files: list[str] | None = None

    train_manifests = data_cfg.get("train_manifests")
    val_manifests = data_cfg.get("val_manifests")
    dataset_root = data_cfg.get("dataset_root")
    deduplicate_manifest_paths = bool(data_cfg.get("deduplicate_manifest_paths", False))

    if train_manifests:
        if not isinstance(train_manifests, list):
            raise TypeError("Config key data.train_manifests must be a list when provided.")
        resolved_train_manifests = [str(resolve_path(str(item))) for item in train_manifests]
        resolved_dataset_root = str(resolve_path(str(dataset_root))) if dataset_root else None
        train_files = [
            str(p)
            for p in load_audio_paths_from_manifests(
                resolved_train_manifests,
                dataset_root=resolved_dataset_root,
                deduplicate=deduplicate_manifest_paths,
            )
        ]

        if val_manifests:
            if not isinstance(val_manifests, list):
                raise TypeError("Config key data.val_manifests must be a list when provided.")
            resolved_val_manifests = [str(resolve_path(str(item))) for item in val_manifests]
            val_files = [
                str(p)
                for p in load_audio_paths_from_manifests(
                    resolved_val_manifests,
                    dataset_root=resolved_dataset_root,
                    deduplicate=deduplicate_manifest_paths,
                )
            ]

    if not train_roots and train_files is None:
        raise ValueError(
            "Config data must include either non-empty train_roots or train_manifests."
        )

    return WaveformDataModule(
        train_roots=train_roots,
        val_roots=val_roots,
        sample_rate=int(data_cfg.get("sample_rate", 44100)),
        segment_num_samples=int(data_cfg.get("segment_num_samples", 24000)),
        val_segment_num_samples=(
            int(data_cfg["val_segment_num_samples"])
            if data_cfg.get("val_segment_num_samples") is not None
            else None
        ),
        batch_size=int(data_cfg.get("batch_size", 2)),
        val_batch_size=(
            int(data_cfg["val_batch_size"])
            if data_cfg.get("val_batch_size") is not None
            else None
        ),
        train_files=train_files,
        val_files=val_files,
        num_workers=int(data_cfg.get("num_workers", 0)),
        prefetch_factor=int(data_cfg.get("prefetch_factor", 2)),
        val_split_ratio=float(data_cfg.get("val_split_ratio", 0.05)),
        split_seed=int(data_cfg.get("split_seed", seed)),
        resample_if_needed=bool(data_cfg.get("resample_if_needed", True)),
        channel_mode=str(data_cfg.get("channel_mode", "mono")),
        preflight_check_audio=bool(data_cfg.get("preflight_check_audio", True)),
        preflight_min_duration_samples=(
            int(data_cfg["preflight_min_duration_samples"])
            if data_cfg.get("preflight_min_duration_samples") is not None
            else None
        ),
        preflight_silence_threshold=(
            float(data_cfg["preflight_silence_threshold"])
            if data_cfg.get("preflight_silence_threshold") is not None
            else None
        ),
        preflight_max_silence_fraction=(
            float(data_cfg["preflight_max_silence_fraction"])
            if data_cfg.get("preflight_max_silence_fraction") is not None
            else None
        ),
        preflight_clipping_threshold=(
            float(data_cfg["preflight_clipping_threshold"])
            if data_cfg.get("preflight_clipping_threshold") is not None
            else None
        ),
        preflight_max_clipping_fraction=(
            float(data_cfg["preflight_max_clipping_fraction"])
            if data_cfg.get("preflight_max_clipping_fraction") is not None
            else None
        ),
    )


def build_module_from_cfg(
    *,
    cfg: dict[str, Any],
    resolve_path: Callable[[str], Path],
) -> ReconstructionLightningModule:
    model_cfg = load_yaml(resolve_path(str(cfg["model_config"])))
    loss_cfg = load_yaml(resolve_path(str(cfg["loss_config"])))

    model = build_codec(model_cfg)
    losses = build_loss_collection(loss_cfg)

    discriminator_config = cfg.get("discriminator_config")
    generator_loss_config = cfg.get("generator_loss_config")
    discriminator_loss_config = cfg.get("discriminator_loss_config")
    generator_loss_overrides = cfg.get("generator_loss_overrides")
    discriminator_loss_overrides = cfg.get("discriminator_loss_overrides")
    trainer_cfg = dict(cfg.get("trainer", {}))
    legacy_clip_val = float(trainer_cfg.get("gradient_clip_val", 0.0))
    clip_val_generator = float(trainer_cfg.get("gradient_clip_val_generator", legacy_clip_val))
    clip_val_discriminator = float(trainer_cfg.get("gradient_clip_val_discriminator", legacy_clip_val))
    gradient_diagnostic_cfg = trainer_cfg.get("gradient_diagnostics", {})
    if gradient_diagnostic_cfg is None:
        gradient_diagnostic_cfg = {}
    if not isinstance(gradient_diagnostic_cfg, Mapping):
        raise TypeError("trainer.gradient_diagnostics must be a mapping when provided.")
    gradient_diagnostic_prefixes = gradient_diagnostic_cfg.get("parameter_prefixes", {})
    if gradient_diagnostic_prefixes is None:
        gradient_diagnostic_prefixes = {}
    if not isinstance(gradient_diagnostic_prefixes, Mapping):
        raise TypeError("trainer.gradient_diagnostics.parameter_prefixes must be a mapping.")
    gradient_diagnostic_log_every_n_steps = int(
        gradient_diagnostic_cfg.get("log_every_n_steps", 0)
    )
    quantizer_monitor_window_steps = int(trainer_cfg.get("quantizer_monitor_window_steps", 0))
    post_training_dual_segment_cfg = trainer_cfg.get("post_training_dual_segment", {})
    ema_cfg = cfg.get("ema", {})

    if discriminator_config is None:
        return ReconstructionLightningModule(
            model=model,
            losses=losses,
            optimizer_cfg=cfg.get("optimizer", {}),
            scheduler_cfg=cfg.get("scheduler", {}),
            quantizer_loss_weights=cfg.get("quantizer_loss_weights", {}),
            manual_gradient_clip_val_generator=clip_val_generator,
            manual_gradient_clip_val_discriminator=clip_val_discriminator,
            manual_gradient_clip_algorithm=str(trainer_cfg.get("gradient_clip_algorithm", "norm")),
            gradient_diagnostic_prefixes=gradient_diagnostic_prefixes,
            gradient_diagnostic_log_every_n_steps=gradient_diagnostic_log_every_n_steps,
            quantizer_monitor_window_steps=quantizer_monitor_window_steps,
            post_training_dual_segment_cfg=post_training_dual_segment_cfg,
            ema_cfg=ema_cfg,
        )

    if generator_loss_config is None or discriminator_loss_config is None:
        raise ValueError(
            "Adversarial path requires discriminator_config, generator_loss_config, and discriminator_loss_config."
        )

    discriminator_cfg = load_yaml(resolve_path(str(discriminator_config)))
    generator_loss_cfg = load_yaml(resolve_path(str(generator_loss_config)))
    discriminator_loss_cfg = load_yaml(resolve_path(str(discriminator_loss_config)))

    if generator_loss_overrides is not None:
        if not isinstance(generator_loss_overrides, Mapping):
            raise TypeError("generator_loss_overrides must be a mapping when provided.")
        generator_loss_cfg = _deep_merge_dict(generator_loss_cfg, generator_loss_overrides)

    if discriminator_loss_overrides is not None:
        if not isinstance(discriminator_loss_overrides, Mapping):
            raise TypeError("discriminator_loss_overrides must be a mapping when provided.")
        discriminator_loss_cfg = _deep_merge_dict(discriminator_loss_cfg, discriminator_loss_overrides)

    return ReconstructionLightningModule(
        model=model,
        losses=losses,
        optimizer_cfg=cfg.get("optimizer", {}),
        scheduler_cfg=cfg.get("scheduler", {}),
        quantizer_loss_weights=cfg.get("quantizer_loss_weights", {}),
        discriminator=build_discriminator_collection(discriminator_cfg),
        generator_losses=build_loss_collection(generator_loss_cfg),
        discriminator_losses=build_loss_collection(discriminator_loss_cfg),
        discriminator_optimizer_cfg=cfg.get("discriminator_optimizer", {}),
        discriminator_scheduler_cfg=cfg.get("discriminator_scheduler", {}),
        optimization_schedule=cfg.get("optimization_schedule", {}),
        manual_gradient_clip_val_generator=clip_val_generator,
        manual_gradient_clip_val_discriminator=clip_val_discriminator,
        manual_gradient_clip_algorithm=str(trainer_cfg.get("gradient_clip_algorithm", "norm")),
        gradient_diagnostic_prefixes=gradient_diagnostic_prefixes,
        gradient_diagnostic_log_every_n_steps=gradient_diagnostic_log_every_n_steps,
        quantizer_monitor_window_steps=quantizer_monitor_window_steps,
        post_training_dual_segment_cfg=post_training_dual_segment_cfg,
        ema_cfg=ema_cfg,
    )
