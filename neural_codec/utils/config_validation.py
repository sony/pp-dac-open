"""Validation helpers for train/profile configuration files."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"'{name}' must be a mapping.")
    return value


def _require_existing_path(path_like: Any, *, name: str, resolve_path: Callable[[str], Path]) -> None:
    if not isinstance(path_like, str) or not path_like:
        raise ValueError(f"'{name}' must be a non-empty string path.")
    path = resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"Referenced config path for '{name}' does not exist: {path}")


def _to_int(value: Any, *, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be an integer-like value.") from exc


def _to_float(value: Any, *, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a numeric value.") from exc


def _validate_optimizer_cfg(cfg: Mapping[str, Any], *, name: str) -> None:
    optimizer_cfg = _require_mapping(cfg, name=name)

    optimizer_type = optimizer_cfg.get("type")
    if not isinstance(optimizer_type, str) or not optimizer_type.strip():
        raise ValueError(f"'{name}.type' must be a non-empty string.")

    lr = _to_float(optimizer_cfg.get("lr"), name=f"{name}.lr")
    if lr <= 0.0:
        raise ValueError(f"'{name}.lr' must be > 0.")

    weight_decay = _to_float(optimizer_cfg.get("weight_decay", 0.0), name=f"{name}.weight_decay")
    if weight_decay < 0.0:
        raise ValueError(f"'{name}.weight_decay' must be >= 0.")

    betas = optimizer_cfg.get("betas")
    if betas is not None:
        if not isinstance(betas, (list, tuple)) or len(betas) != 2:
            raise ValueError(f"'{name}.betas' must be a sequence of length 2.")
        beta1 = _to_float(betas[0], name=f"{name}.betas[0]")
        beta2 = _to_float(betas[1], name=f"{name}.betas[1]")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"'{name}.betas' values must satisfy 0 <= beta < 1.")


def _validate_scheduler_cfg(cfg: Mapping[str, Any], *, name: str) -> None:
    scheduler_cfg = _require_mapping(cfg, name=name)

    scheduler_type = str(scheduler_cfg.get("type", "none")).strip().lower()
    if scheduler_type in {"", "none", "null"}:
        return

    if scheduler_type in {"exponential", "exponentiallr"}:
        gamma = _to_float(scheduler_cfg.get("gamma", 0.999996), name=f"{name}.gamma")
        if not (0.0 < gamma < 1.0):
            raise ValueError(f"'{name}.gamma' must satisfy 0 < gamma < 1.")
        return

    if scheduler_type in {"warmup_cosine", "warmup+cosine", "warmup_cosine_annealing"}:
        warmup_steps = _to_int(scheduler_cfg.get("warmup_steps", 0), name=f"{name}.warmup_steps")
        if warmup_steps < 0:
            raise ValueError(f"'{name}.warmup_steps' must be >= 0.")

        total_steps = scheduler_cfg.get("total_steps")
        if total_steps is not None:
            total_steps_i = _to_int(total_steps, name=f"{name}.total_steps")
            if total_steps_i <= 0:
                raise ValueError(f"'{name}.total_steps' must be > 0 when provided.")
            if warmup_steps >= total_steps_i:
                raise ValueError(f"'{name}.warmup_steps' must be < {name}.total_steps.")

        min_lr = _to_float(scheduler_cfg.get("min_lr", 0.0), name=f"{name}.min_lr")
        if min_lr < 0.0:
            raise ValueError(f"'{name}.min_lr' must be >= 0.")
        return

    raise ValueError(
        f"'{name}.type' unsupported value '{scheduler_type}'. "
        "Supported: none, exponential, warmup_cosine."
    )


def _validate_data_cfg(cfg: Mapping[str, Any]) -> None:
    data_cfg = _require_mapping(cfg, name="data")
    train_roots = data_cfg.get("train_roots")
    train_manifests = data_cfg.get("train_manifests")

    has_train_roots = isinstance(train_roots, list) and len(train_roots) > 0
    has_train_manifests = isinstance(train_manifests, list) and len(train_manifests) > 0
    if not (has_train_roots or has_train_manifests):
        raise ValueError(
            "Data config must include either non-empty 'data.train_roots' or 'data.train_manifests'."
        )

    if train_roots is not None and not isinstance(train_roots, list):
        raise ValueError("'data.train_roots' must be a list when provided.")

    if train_manifests is not None and not isinstance(train_manifests, list):
        raise ValueError("'data.train_manifests' must be a list when provided.")

    val_manifests = data_cfg.get("val_manifests")
    if val_manifests is not None and not isinstance(val_manifests, list):
        raise ValueError("'data.val_manifests' must be a list when provided.")

    dataset_root = data_cfg.get("dataset_root")
    if dataset_root is not None and (not isinstance(dataset_root, str) or not dataset_root.strip()):
        raise ValueError("'data.dataset_root' must be a non-empty string when provided.")

    deduplicate_manifest_paths = data_cfg.get("deduplicate_manifest_paths")
    if deduplicate_manifest_paths is not None and not isinstance(deduplicate_manifest_paths, bool):
        raise ValueError("'data.deduplicate_manifest_paths' must be a boolean when provided.")

    channel_mode = str(data_cfg.get("channel_mode", "mono")).strip().lower()
    if channel_mode not in {"mono", "stereo"}:
        raise ValueError("'data.channel_mode' must be 'mono' or 'stereo'.")

    preflight_check_audio = data_cfg.get("preflight_check_audio")
    if preflight_check_audio is not None and not isinstance(preflight_check_audio, bool):
        raise ValueError("'data.preflight_check_audio' must be a boolean when provided.")

    min_duration_samples = data_cfg.get("preflight_min_duration_samples")
    if min_duration_samples is not None:
        min_duration_samples_i = _to_int(min_duration_samples, name="data.preflight_min_duration_samples")
        if min_duration_samples_i <= 0:
            raise ValueError("'data.preflight_min_duration_samples' must be > 0 when provided.")

    silence_threshold = data_cfg.get("preflight_silence_threshold")
    if silence_threshold is not None:
        silence_threshold_f = _to_float(silence_threshold, name="data.preflight_silence_threshold")
        if silence_threshold_f < 0.0:
            raise ValueError("'data.preflight_silence_threshold' must be >= 0.")

    max_silence_fraction = data_cfg.get("preflight_max_silence_fraction")
    if max_silence_fraction is not None:
        max_silence_fraction_f = _to_float(
            max_silence_fraction,
            name="data.preflight_max_silence_fraction",
        )
        if not (0.0 <= max_silence_fraction_f <= 1.0):
            raise ValueError("'data.preflight_max_silence_fraction' must be in [0, 1].")

    clipping_threshold = data_cfg.get("preflight_clipping_threshold")
    if clipping_threshold is not None:
        clipping_threshold_f = _to_float(clipping_threshold, name="data.preflight_clipping_threshold")
        if clipping_threshold_f < 0.0:
            raise ValueError("'data.preflight_clipping_threshold' must be >= 0.")

    max_clipping_fraction = data_cfg.get("preflight_max_clipping_fraction")
    if max_clipping_fraction is not None:
        max_clipping_fraction_f = _to_float(
            max_clipping_fraction,
            name="data.preflight_max_clipping_fraction",
        )
        if not (0.0 <= max_clipping_fraction_f <= 1.0):
            raise ValueError("'data.preflight_max_clipping_fraction' must be in [0, 1].")

    batch_size = _to_int(data_cfg.get("batch_size", 0), name="data.batch_size")
    if batch_size <= 0:
        raise ValueError("'data.batch_size' must be > 0.")

    val_batch_size = data_cfg.get("val_batch_size")
    if val_batch_size is not None:
        val_batch_size_i = _to_int(val_batch_size, name="data.val_batch_size")
        if val_batch_size_i <= 0:
            raise ValueError("'data.val_batch_size' must be > 0 when provided.")

    segment_num_samples = _to_int(
        data_cfg.get("segment_num_samples", 0),
        name="data.segment_num_samples",
    )
    if segment_num_samples <= 0:
        raise ValueError("'data.segment_num_samples' must be > 0.")

    val_segment_num_samples = data_cfg.get("val_segment_num_samples")
    if val_segment_num_samples is not None:
        val_segment_num_samples_i = _to_int(
            val_segment_num_samples,
            name="data.val_segment_num_samples",
        )
        if val_segment_num_samples_i <= 0:
            raise ValueError("'data.val_segment_num_samples' must be > 0 when provided.")

    sample_rate = _to_int(data_cfg.get("sample_rate", 0), name="data.sample_rate")
    if sample_rate <= 0:
        raise ValueError("'data.sample_rate' must be > 0.")

    num_workers = _to_int(data_cfg.get("num_workers", 0), name="data.num_workers")
    if num_workers < 0:
        raise ValueError("'data.num_workers' must be >= 0.")

    prefetch_factor = data_cfg.get("prefetch_factor")
    if prefetch_factor is not None:
        prefetch_factor_i = _to_int(prefetch_factor, name="data.prefetch_factor")
        if prefetch_factor_i <= 0:
            raise ValueError("'data.prefetch_factor' must be > 0 when provided.")

    val_split_ratio = _to_float(data_cfg.get("val_split_ratio", 0.0), name="data.val_split_ratio")
    if not (0.0 <= val_split_ratio <= 1.0):
        raise ValueError("'data.val_split_ratio' must be in [0, 1].")


def _validate_trainer_cfg(cfg: Mapping[str, Any]) -> None:
    trainer_cfg = _require_mapping(cfg, name="trainer")

    max_steps = _to_int(trainer_cfg.get("max_steps", -1), name="trainer.max_steps")
    if max_steps == 0 or max_steps < -1:
        raise ValueError("'trainer.max_steps' must be > 0 or -1.")

    max_epochs = _to_int(trainer_cfg.get("max_epochs", 1), name="trainer.max_epochs")
    if max_epochs <= 0:
        raise ValueError("'trainer.max_epochs' must be > 0.")

    log_every_n_steps = _to_int(
        trainer_cfg.get("log_every_n_steps", 10),
        name="trainer.log_every_n_steps",
    )
    if log_every_n_steps <= 0:
        raise ValueError("'trainer.log_every_n_steps' must be > 0.")

    val_check_interval = trainer_cfg.get("val_check_interval", 1.0)
    if isinstance(val_check_interval, bool):
        raise ValueError("'trainer.val_check_interval' must be numeric and > 0.")
    val_check_interval_f = _to_float(val_check_interval, name="trainer.val_check_interval")
    if val_check_interval_f <= 0.0:
        raise ValueError("'trainer.val_check_interval' must be > 0.")

    for key in ("limit_train_batches", "limit_val_batches"):
        raw = trainer_cfg.get(key, 1.0)
        if isinstance(raw, bool):
            raise ValueError(f"'trainer.{key}' must be numeric.")
        value = _to_float(raw, name=f"trainer.{key}")
        if value <= 0.0:
            raise ValueError(f"'trainer.{key}' must be > 0.")

    gradient_clip_val = _to_float(
        trainer_cfg.get("gradient_clip_val", 0.0),
        name="trainer.gradient_clip_val",
    )
    if gradient_clip_val < 0.0:
        raise ValueError("'trainer.gradient_clip_val' must be >= 0.")

    gradient_clip_val_generator = _to_float(
        trainer_cfg.get("gradient_clip_val_generator", gradient_clip_val),
        name="trainer.gradient_clip_val_generator",
    )
    if gradient_clip_val_generator < 0.0:
        raise ValueError("'trainer.gradient_clip_val_generator' must be >= 0.")

    gradient_clip_val_discriminator = _to_float(
        trainer_cfg.get("gradient_clip_val_discriminator", gradient_clip_val),
        name="trainer.gradient_clip_val_discriminator",
    )
    if gradient_clip_val_discriminator < 0.0:
        raise ValueError("'trainer.gradient_clip_val_discriminator' must be >= 0.")

    gradient_clip_algorithm = str(trainer_cfg.get("gradient_clip_algorithm", "norm")).strip().lower()
    if gradient_clip_algorithm not in {"norm", "value"}:
        raise ValueError("'trainer.gradient_clip_algorithm' must be one of: norm, value.")

    num_sanity_val_steps = _to_int(
        trainer_cfg.get("num_sanity_val_steps", 0),
        name="trainer.num_sanity_val_steps",
    )
    if num_sanity_val_steps < 0:
        raise ValueError("'trainer.num_sanity_val_steps' must be >= 0.")

    if trainer_cfg.get("quantizer_monitor_window_steps") is not None:
        quantizer_monitor_window_steps = _to_int(
            trainer_cfg.get("quantizer_monitor_window_steps"),
            name="trainer.quantizer_monitor_window_steps",
        )
        if quantizer_monitor_window_steps < 0:
            raise ValueError("'trainer.quantizer_monitor_window_steps' must be >= 0.")

    precision = trainer_cfg.get("precision", "32-true")
    valid_precision = {
        16,
        32,
        64,
        "16-mixed",
        "bf16-mixed",
        "16-true",
        "bf16-true",
        "32-true",
        "64-true",
    }
    if precision not in valid_precision:
        valid_str = ", ".join(str(v) for v in sorted(valid_precision, key=str))
        raise ValueError(f"'trainer.precision' must be one of: {valid_str}.")

    checkpoint_interval_steps = trainer_cfg.get("checkpoint_interval_steps")
    if checkpoint_interval_steps is not None:
        value = _to_int(
            checkpoint_interval_steps,
            name="trainer.checkpoint_interval_steps",
        )
        if value <= 0:
            raise ValueError("'trainer.checkpoint_interval_steps' must be > 0 when provided.")

    validation_audio_log_samples = trainer_cfg.get("validation_audio_log_samples")
    if validation_audio_log_samples is not None:
        value = _to_int(
            validation_audio_log_samples,
            name="trainer.validation_audio_log_samples",
        )
        if value < 0:
            raise ValueError("'trainer.validation_audio_log_samples' must be >= 0 when provided.")

    validation_audio_log_max_batches = trainer_cfg.get("validation_audio_log_max_batches")
    if validation_audio_log_max_batches is not None:
        value = _to_int(
            validation_audio_log_max_batches,
            name="trainer.validation_audio_log_max_batches",
        )
        if value <= 0:
            raise ValueError("'trainer.validation_audio_log_max_batches' must be > 0 when provided.")

    validation_audio_log_every_n_epochs = trainer_cfg.get("validation_audio_log_every_n_epochs")
    if validation_audio_log_every_n_epochs is not None:
        value = _to_int(
            validation_audio_log_every_n_epochs,
            name="trainer.validation_audio_log_every_n_epochs",
        )
        if value <= 0:
            raise ValueError("'trainer.validation_audio_log_every_n_epochs' must be > 0 when provided.")

    check_val_every_n_epoch = trainer_cfg.get("check_val_every_n_epoch")
    if check_val_every_n_epoch is not None:
        value = _to_int(
            check_val_every_n_epoch,
            name="trainer.check_val_every_n_epoch",
        )
        if value <= 0:
            raise ValueError("'trainer.check_val_every_n_epoch' must be > 0 when provided.")

    logger_backend = str(trainer_cfg.get("logger_backend", "tensorboard")).strip().lower()
    if logger_backend not in {"tensorboard", "wandb"}:
        raise ValueError("'trainer.logger_backend' must be 'tensorboard' or 'wandb'.")

    logger_project = trainer_cfg.get("logger_project")
    if logger_backend == "wandb":
        if not isinstance(logger_project, str) or not logger_project.strip():
            raise ValueError("'trainer.logger_project' must be a non-empty string when logger_backend=wandb.")

    for key in ("logger_entity", "logger_run_name"):
        value = trainer_cfg.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"'trainer.{key}' must be a non-empty string when provided.")

    logger_tags = trainer_cfg.get("logger_tags")
    if logger_tags is not None:
        if not isinstance(logger_tags, list):
            raise ValueError("'trainer.logger_tags' must be a list when provided.")
        if any(not isinstance(tag, str) or not tag.strip() for tag in logger_tags):
            raise ValueError("'trainer.logger_tags' entries must be non-empty strings.")

    logger_resume = str(trainer_cfg.get("logger_resume", "allow")).strip().lower()
    if logger_resume not in {"allow", "must", "never"}:
        raise ValueError("'trainer.logger_resume' must be one of: allow, must, never.")


def _validate_warmstart_cfg(
    cfg: Mapping[str, Any],
    *,
    resolve_path: Callable[[str], Path],
) -> None:
    warmstart_checkpoint_path = cfg.get("warmstart_checkpoint_path")
    warmstart_cfg_any = cfg.get("warmstart")
    warmstart_cfg: Mapping[str, Any] = {}
    if warmstart_cfg_any is not None:
        warmstart_cfg = _require_mapping(warmstart_cfg_any, name="warmstart")

    warmstart_cfg_checkpoint_path = warmstart_cfg.get("checkpoint_path")
    if warmstart_checkpoint_path is not None and warmstart_cfg_checkpoint_path is not None:
        raise ValueError(
            "Specify only one warm-start checkpoint source: "
            "'warmstart_checkpoint_path' or 'warmstart.checkpoint_path'."
        )

    selected_warmstart_path = warmstart_checkpoint_path
    if selected_warmstart_path is None:
        selected_warmstart_path = warmstart_cfg_checkpoint_path
    if selected_warmstart_path is not None:
        _require_existing_path(
            selected_warmstart_path,
            name="warmstart.checkpoint_path",
            resolve_path=resolve_path,
        )

    continue_full_state = warmstart_cfg.get("continue_full_state")
    if continue_full_state is not None and not isinstance(continue_full_state, bool):
        raise ValueError("'warmstart.continue_full_state' must be a boolean when provided.")
    continue_full_state_enabled = bool(continue_full_state)

    reset_lr_schedulers = warmstart_cfg.get("reset_lr_schedulers")
    if reset_lr_schedulers is not None and not isinstance(reset_lr_schedulers, bool):
        raise ValueError("'warmstart.reset_lr_schedulers' must be a boolean when provided.")

    optimizer_lr_overrides = warmstart_cfg.get("optimizer_lr_overrides")
    if optimizer_lr_overrides is not None:
        optimizer_lr_overrides_cfg = _require_mapping(
            optimizer_lr_overrides,
            name="warmstart.optimizer_lr_overrides",
        )
        allowed_keys = {"generator", "discriminator"}
        invalid_keys = set(optimizer_lr_overrides_cfg.keys()).difference(allowed_keys)
        if invalid_keys:
            invalid = ", ".join(sorted(str(item) for item in invalid_keys))
            raise ValueError(
                "'warmstart.optimizer_lr_overrides' contains unsupported key(s): "
                f"{invalid}. Allowed keys: generator, discriminator."
            )
        for key in allowed_keys:
            if key not in optimizer_lr_overrides_cfg:
                continue
            value = _to_float(
                optimizer_lr_overrides_cfg[key],
                name=f"warmstart.optimizer_lr_overrides.{key}",
            )
            if value <= 0.0:
                raise ValueError(
                    f"'warmstart.optimizer_lr_overrides.{key}' must be > 0 when provided."
                )

    resume_checkpoint_path = warmstart_cfg.get("resume_checkpoint_path")
    if resume_checkpoint_path is not None:
        raise ValueError(
            "'warmstart.resume_checkpoint_path' is no longer supported; use "
            "'warmstart.checkpoint_path' with 'warmstart.continue_full_state: true'."
        )

    if continue_full_state_enabled and selected_warmstart_path is None:
        raise ValueError(
            "'warmstart.continue_full_state' requires a warm-start checkpoint source via "
            "'warmstart_checkpoint_path' or 'warmstart.checkpoint_path'."
        )

    if (bool(reset_lr_schedulers) or optimizer_lr_overrides is not None) and not continue_full_state_enabled:
        raise ValueError(
            "'warmstart.reset_lr_schedulers' and 'warmstart.optimizer_lr_overrides' require "
            "'warmstart.continue_full_state: true'."
        )

    for key in ("allow_missing_target_prefixes", "allow_unexpected_source_prefixes"):
        value = warmstart_cfg.get(key)
        if value is None:
            continue
        if not isinstance(value, list):
            raise ValueError(f"'warmstart.{key}' must be a list when provided.")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(f"'warmstart.{key}' entries must be non-empty strings.")

    report_filename = warmstart_cfg.get("report_filename")
    if report_filename is not None and (not isinstance(report_filename, str) or not report_filename.strip()):
        raise ValueError("'warmstart.report_filename' must be a non-empty string when provided.")


def _validate_ema_cfg(cfg: Mapping[str, Any]) -> None:
    ema_any = cfg.get("ema")
    if ema_any is None:
        return

    ema_cfg = _require_mapping(ema_any, name="ema")
    allowed = {"enabled", "decay", "start_step", "update_every", "use_warmup", "eval_mode"}
    invalid = set(ema_cfg.keys()).difference(allowed)
    if invalid:
        names = ", ".join(sorted(str(k) for k in invalid))
        raise ValueError(
            f"'ema' contains unsupported key(s): {names}. "
            "Allowed keys: enabled, decay, start_step, update_every, use_warmup, eval_mode."
        )

    enabled = ema_cfg.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("'ema.enabled' must be a boolean when provided.")

    decay = _to_float(ema_cfg.get("decay", 0.999), name="ema.decay")
    if not (0.0 <= decay < 1.0):
        raise ValueError("'ema.decay' must satisfy 0.0 <= decay < 1.0.")

    start_step = _to_int(ema_cfg.get("start_step", 0), name="ema.start_step")
    if start_step < 0:
        raise ValueError("'ema.start_step' must be >= 0.")

    update_every = _to_int(ema_cfg.get("update_every", 1), name="ema.update_every")
    if update_every <= 0:
        raise ValueError("'ema.update_every' must be > 0.")

    use_warmup = ema_cfg.get("use_warmup")
    if use_warmup is not None and not isinstance(use_warmup, bool):
        raise ValueError("'ema.use_warmup' must be a boolean when provided.")

    eval_mode = str(ema_cfg.get("eval_mode", "both")).strip().lower()
    if eval_mode not in {"ema", "both", "raw"}:
        raise ValueError("'ema.eval_mode' must be one of: ema, both, raw.")


def _validate_quantizer_loss_weights(cfg: Mapping[str, Any]) -> None:
    weights = cfg.get("quantizer_loss_weights")
    if weights is None:
        return

    weights_cfg = _require_mapping(weights, name="quantizer_loss_weights")
    allowed = {"commitment_loss", "codebook_loss", "entropy_aux_loss"}
    forbidden = {"quantizer_loss"}

    provided = set(weights_cfg.keys())
    invalid = provided.difference(allowed).union(provided.intersection(forbidden))
    if invalid:
        names = ", ".join(sorted(invalid))
        raise ValueError(
            "'quantizer_loss_weights' contains forbidden/unknown key(s): "
            f"{names}. Allowed keys: commitment_loss, codebook_loss, entropy_aux_loss."
        )

    for key in allowed:
        if key not in weights_cfg:
            continue
        value = _to_float(weights_cfg[key], name=f"quantizer_loss_weights.{key}")
        if value < 0.0:
            raise ValueError(f"'quantizer_loss_weights.{key}' must be >= 0.")


def _load_yaml(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, Mapping):
        raise TypeError(f"Expected mapping YAML at {path}, got {type(loaded)!r}")
    return loaded


def _validate_loss_cfg(
    loss_cfg: Mapping[str, Any],
    *,
    resolve_path: Callable[[str], Path],
) -> None:
    losses = _require_mapping(loss_cfg.get("losses", {}), name="losses")
    for loss_name, loss_item_any in losses.items():
        loss_item = _require_mapping(loss_item_any, name=f"losses.{loss_name}")
        loss_type = str(loss_item.get("type", "")).strip().lower()
        params = _require_mapping(loss_item.get("params", {}), name=f"losses.{loss_name}.params")

        if loss_type in {"semantic_distill_l2", "semantic_distill_cosine"}:
            teacher_type = str(params.get("teacher_type", "aria_amt")).strip().lower()
            if teacher_type == "aria_amt":
                teacher_params = _require_mapping(
                    params.get("teacher_params", {}),
                    name=f"losses.{loss_name}.params.teacher_params",
                )
                checkpoint_name = f"losses.{loss_name}.params.teacher_params.checkpoint_path"
                checkpoint_path = teacher_params.get("checkpoint_path")
                if checkpoint_path is None:
                    raise ValueError(
                        "Loss config validation failed: "
                        f"'{checkpoint_name}' must be supplied for semantic distillation teacher loading."
                    )
                _require_existing_path(
                    checkpoint_path,
                    name=checkpoint_name,
                    resolve_path=resolve_path,
                )

        # Perceptual weighting in STFT-family losses requires explicit sample rate.
        if "stft" not in loss_type:
            continue

        perceptual_weighting = bool(params.get("perceptual_weighting", False))
        if not perceptual_weighting:
            continue

        if params.get("sample_rate") is None:
            raise ValueError(
                "Loss config validation failed: "
                f"'losses.{loss_name}.params.sample_rate' must be supplied when "
                f"'losses.{loss_name}.params.perceptual_weighting' is true."
            )

        sample_rate = _to_int(
            params.get("sample_rate"),
            name=f"losses.{loss_name}.params.sample_rate",
        )
        if sample_rate <= 0:
            raise ValueError(
                f"'losses.{loss_name}.params.sample_rate' must be > 0 when perceptual_weighting is true."
            )

        # Validate weighting_type if specified
        weighting_type = params.get("weighting_type", "aw")
        if weighting_type not in {"aw", "kw"}:
            raise ValueError(
                f"Loss config validation failed: "
                f"'losses.{loss_name}.params.weighting_type' must be 'aw' or 'kw', "
                f"got '{weighting_type}'."
            )


def _resolve_profile_path(profile: str, *, resolve_path: Callable[[str], Path]) -> Path:
    profile_path = Path(profile)
    if profile_path.suffix in {".yaml", ".yml"}:
        return resolve_path(profile)
    return resolve_path(f"configs/train/profiles/{profile}.yaml")


def validate_train_config(
    cfg: Mapping[str, Any],
    *,
    resolve_path: Callable[[str], Path],
) -> None:
    """Validate top-level training config wiring.

    This function enforces fast-fail checks for required keys and mutually
    dependent adversarial settings so misconfigured experiments fail before
    model construction.
    """

    _require_existing_path(cfg.get("model_config"), name="model_config", resolve_path=resolve_path)
    _require_existing_path(cfg.get("loss_config"), name="loss_config", resolve_path=resolve_path)

    loss_cfg = _load_yaml(resolve_path(str(cfg.get("loss_config"))))
    _validate_loss_cfg(loss_cfg, resolve_path=resolve_path)

    _validate_optimizer_cfg(_require_mapping(cfg.get("optimizer", {}), name="optimizer"), name="optimizer")
    _validate_scheduler_cfg(_require_mapping(cfg.get("scheduler", {}), name="scheduler"), name="scheduler")
    _validate_quantizer_loss_weights(cfg)
    _validate_ema_cfg(cfg)
    _validate_data_cfg(_require_mapping(cfg.get("data", {}), name="data"))
    _validate_trainer_cfg(_require_mapping(cfg.get("trainer", {}), name="trainer"))
    _validate_warmstart_cfg(cfg, resolve_path=resolve_path)

    data_cfg = _require_mapping(cfg.get("data", {}), name="data")
    channel_mode = str(data_cfg.get("channel_mode", "mono")).strip().lower()
    effective_data_channels = 1 if channel_mode == "mono" else 2

    model_cfg = _load_yaml(resolve_path(str(cfg.get("model_config"))))
    encoder_cfg = _require_mapping(model_cfg.get("encoder", {}), name="model.encoder")
    decoder_cfg = _require_mapping(model_cfg.get("decoder", {}), name="model.decoder")
    encoder_params = _require_mapping(encoder_cfg.get("params", {}), name="model.encoder.params")
    decoder_params = _require_mapping(decoder_cfg.get("params", {}), name="model.decoder.params")

    encoder_input_channels = _to_int(
        encoder_params.get("input_channels"),
        name="model.encoder.params.input_channels",
    )
    decoder_output_channels = _to_int(
        decoder_params.get("output_channels"),
        name="model.decoder.params.output_channels",
    )

    channel_errors: list[str] = []
    if encoder_input_channels != effective_data_channels:
        channel_errors.append(
            "model.encoder.params.input_channels="
            f"{encoder_input_channels} != effective_data_channels={effective_data_channels}"
        )
    if decoder_output_channels != effective_data_channels:
        channel_errors.append(
            "model.decoder.params.output_channels="
            f"{decoder_output_channels} != effective_data_channels={effective_data_channels}"
        )

    has_discriminator = cfg.get("discriminator_config") is not None
    has_generator_loss = cfg.get("generator_loss_config") is not None
    has_discriminator_loss = cfg.get("discriminator_loss_config") is not None

    if has_discriminator or has_generator_loss or has_discriminator_loss:
        if not (has_discriminator and has_generator_loss and has_discriminator_loss):
            raise ValueError(
                "Adversarial config must include all of: discriminator_config, "
                "generator_loss_config, discriminator_loss_config."
            )

        _require_existing_path(
            cfg.get("discriminator_config"),
            name="discriminator_config",
            resolve_path=resolve_path,
        )
        _require_existing_path(
            cfg.get("generator_loss_config"),
            name="generator_loss_config",
            resolve_path=resolve_path,
        )
        _require_existing_path(
            cfg.get("discriminator_loss_config"),
            name="discriminator_loss_config",
            resolve_path=resolve_path,
        )

        generator_loss_overrides = cfg.get("generator_loss_overrides")
        if generator_loss_overrides is not None:
            _require_mapping(generator_loss_overrides, name="generator_loss_overrides")

        discriminator_loss_overrides = cfg.get("discriminator_loss_overrides")
        if discriminator_loss_overrides is not None:
            _require_mapping(discriminator_loss_overrides, name="discriminator_loss_overrides")

        optimization_schedule = _require_mapping(
            cfg.get("optimization_schedule", {}),
            name="optimization_schedule",
        )
        for key in ("g_steps", "d_steps"):
            value = int(optimization_schedule.get(key, 1))
            if value <= 0:
                raise ValueError(f"'optimization_schedule.{key}' must be > 0.")

        _validate_optimizer_cfg(
            _require_mapping(cfg.get("discriminator_optimizer", {}), name="discriminator_optimizer"),
            name="discriminator_optimizer",
        )
        _validate_scheduler_cfg(
            _require_mapping(cfg.get("discriminator_scheduler", {}), name="discriminator_scheduler"),
            name="discriminator_scheduler",
        )

        discriminator_cfg = _load_yaml(resolve_path(str(cfg.get("discriminator_config"))))
        discriminators = _require_mapping(
            discriminator_cfg.get("discriminators", {}),
            name="discriminator.discriminators",
        )
        for disc_name, disc_cfg_any in discriminators.items():
            disc_cfg = _require_mapping(disc_cfg_any, name=f"discriminator.{disc_name}")
            disc_params = _require_mapping(
                disc_cfg.get("params", {}),
                name=f"discriminator.{disc_name}.params",
            )
            if "input_channels" not in disc_params:
                channel_errors.append(
                    "discriminator."
                    f"{disc_name}.params.input_channels is required for channel consistency checks"
                )
                continue

            disc_input_channels = _to_int(
                disc_params.get("input_channels"),
                name=f"discriminator.{disc_name}.params.input_channels",
            )
            if disc_input_channels != effective_data_channels:
                channel_errors.append(
                    "discriminator."
                    f"{disc_name}.params.input_channels={disc_input_channels} "
                    f"!= effective_data_channels={effective_data_channels}"
                )

    if channel_errors:
        raise ValueError(
            "Channel consistency validation failed for data/model/discriminator settings: "
            + "; ".join(channel_errors)
            + f" (data.channel_mode={channel_mode})"
        )


def validate_experiment_descriptor(
    cfg: Mapping[str, Any],
    *,
    resolve_path: Callable[[str], Path],
) -> None:
    """Validate experiment descriptor and profile wiring.

    This ensures the versioned baseline descriptor points to a valid
    entrypoint, profile, and resolved train config path.
    """

    _require_mapping(cfg, name="experiment")

    entrypoint_cfg = _require_mapping(cfg.get("entrypoint", {}), name="entrypoint")
    _require_existing_path(
        entrypoint_cfg.get("script"),
        name="entrypoint.script",
        resolve_path=resolve_path,
    )

    profile = entrypoint_cfg.get("profile")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("'entrypoint.profile' must be a non-empty string.")

    profile_path = _resolve_profile_path(profile, resolve_path=resolve_path)
    if not profile_path.exists():
        raise FileNotFoundError(f"Referenced profile does not exist: {profile_path}")

    profile_cfg = _load_yaml(profile_path)
    train_config = profile_cfg.get("train_config")
    _require_existing_path(
        train_config,
        name="profile.train_config",
        resolve_path=resolve_path,
    )
