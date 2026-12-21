"""Unified profile-driven training entrypoint.

Usage examples:
    /usr/bin/python3 scripts/train.py --profile reconstruction_only
    /usr/bin/python3 scripts/train.py --profile dac_adversarial_baseline
    /usr/bin/python3 scripts/train.py --config configs/train/reconstruction_only.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from torch.optim import Optimizer

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover - fallback for older environments
    import pytorch_lightning as pl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neural_codec.training import (
    ReconstructionLightningModule,
    ValidationArtifactLogger,
)
from neural_codec.training.checkpoint_migration import (
    migrate_checkpoint_for_strict_resume,
    migrate_checkpoint_into_model,
)
from neural_codec.training.checkpoint_preflight import (
    preflight_strict_resume_state_restore,
    validate_strict_resume_state_checkpoint,
)
from neural_codec.training import train_runtime as _train_runtime
from neural_codec.training.train_config import (
    build_datamodule_from_cfg as _build_datamodule_from_cfg_impl,
    build_module_from_cfg as _build_module_from_cfg_impl,
    load_yaml as _load_yaml_impl,
    make_path_resolver,
    resolve_train_cfg as _resolve_train_cfg_impl,
)
from neural_codec.training.train_runtime import build_default_callbacks
from neural_codec.training.teacher_diagnostics import (
    build_teacher_load_report,
    collect_external_teacher_state_prefixes,
    collect_reconstructable_loss_state_prefixes,
)
from neural_codec.utils import build_run_metadata, write_json

_RESOLVE_PATH = make_path_resolver(PROJECT_ROOT)


def _resolve_path(path_like: str) -> Path:
    return _RESOLVE_PATH(path_like)


def _load_yaml(path: Path) -> dict[str, Any]:
    return _load_yaml_impl(path)


def resolve_train_cfg(profile: str | None, config: str | None) -> tuple[dict[str, Any], str]:
    return _resolve_train_cfg_impl(
        profile=profile,
        config=config,
        resolve_path=_resolve_path,
        project_root=PROJECT_ROOT,
    )


def build_datamodule_from_cfg(cfg: dict[str, Any], seed: int):
    return _build_datamodule_from_cfg_impl(cfg=cfg, seed=seed, resolve_path=_resolve_path)


def build_module_from_cfg(cfg: dict[str, Any]) -> ReconstructionLightningModule:
    return _build_module_from_cfg_impl(cfg=cfg, resolve_path=_resolve_path)


def _create_wandb_logger(
    *,
    output_dir: Path,
    project: str,
    entity: str | None,
    run_name: str | None,
    tags: list[str],
    run_id: str,
    resume: str,
) -> Any:
    return _train_runtime._create_wandb_logger(
        output_dir=output_dir,
        project=project,
        entity=entity,
        run_name=run_name,
        tags=tags,
        run_id=run_id,
        resume=resume,
    )


def _build_experiment_logger(trainer_cfg: dict[str, Any], output_dir: Path) -> tuple[Any, dict[str, Any]]:
    return _train_runtime.build_experiment_logger(
        trainer_cfg,
        output_dir,
        create_wandb_logger=_create_wandb_logger,
    )


def _extract_optimizer_list(configure_result: Any) -> list[Optimizer]:
    if isinstance(configure_result, Optimizer):
        return [configure_result]
    if isinstance(configure_result, dict):
        optimizer = configure_result.get("optimizer")
        if isinstance(optimizer, Optimizer):
            return [optimizer]
        raise TypeError("configure_optimizers dict result missing optimizer.")
    if isinstance(configure_result, tuple):
        if len(configure_result) == 0:
            raise TypeError("configure_optimizers returned empty tuple.")
        first = configure_result[0]
        if isinstance(first, list) and all(isinstance(item, Optimizer) for item in first):
            return list(first)
        if all(isinstance(item, Optimizer) for item in configure_result):
            return list(configure_result)
    if isinstance(configure_result, list):
        if all(isinstance(item, Optimizer) for item in configure_result):
            return list(configure_result)
    raise TypeError("Unsupported configure_optimizers return type for optimizer template extraction.")


def _extract_lr_scheduler_list(configure_result: Any) -> list[Any]:
    if isinstance(configure_result, dict):
        lr_scheduler_cfg = configure_result.get("lr_scheduler")
        if isinstance(lr_scheduler_cfg, dict):
            scheduler = lr_scheduler_cfg.get("scheduler")
            if scheduler is not None:
                return [scheduler]
        return []

    if isinstance(configure_result, tuple):
        if len(configure_result) < 2:
            return []
        second = configure_result[1]
        if isinstance(second, list):
            schedulers: list[Any] = []
            for scheduler_cfg in second:
                if not isinstance(scheduler_cfg, dict):
                    raise TypeError("Unsupported scheduler config entry in configure_optimizers tuple result.")
                scheduler = scheduler_cfg.get("scheduler")
                if scheduler is None:
                    continue
                schedulers.append(scheduler)
            return schedulers
        return []

    return []


def _build_optimizer_state_templates(module: ReconstructionLightningModule) -> list[dict[str, Any]]:
    configure_result = module.configure_optimizers()
    optimizers = _extract_optimizer_list(configure_result)
    return [optimizer.state_dict() for optimizer in optimizers]


def _build_lr_scheduler_state_templates(module: ReconstructionLightningModule) -> list[dict[str, Any]]:
    configure_result = module.configure_optimizers()
    schedulers = _extract_lr_scheduler_list(configure_result)
    return [scheduler.state_dict() for scheduler in schedulers]


def _parse_optimizer_lr_overrides(
    *,
    warmstart_cfg: dict[str, Any],
    use_manual_optimization: bool,
) -> list[float | None] | None:
    raw_overrides = warmstart_cfg.get("optimizer_lr_overrides")
    if raw_overrides is None:
        return None
    if not isinstance(raw_overrides, dict):
        raise TypeError("'warmstart.optimizer_lr_overrides' must be a mapping when provided.")

    overrides: list[float | None] = [None, None] if use_manual_optimization else [None]
    if "generator" in raw_overrides:
        overrides[0] = float(raw_overrides["generator"])

    if "discriminator" in raw_overrides:
        if not use_manual_optimization:
            raise ValueError(
                "'warmstart.optimizer_lr_overrides.discriminator' is only valid for manual optimization "
                "(generator+discriminator) runs."
            )
        overrides[1] = float(raw_overrides["discriminator"])

    return overrides


def run_training(
    *,
    profile: str | None,
    config: str | None,
    ckpt_path: str | None,
    warmstart_checkpoint_path: str | None = None,
    max_steps: int | None,
    limit_train_batches: float | None,
    limit_val_batches: float | None,
) -> None:
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    cfg, cfg_source = resolve_train_cfg(profile=profile, config=config)

    seed = int(cfg.get("seed", 0))
    pl.seed_everything(seed, workers=True)

    datamodule = build_datamodule_from_cfg(cfg=cfg, seed=seed)
    module = build_module_from_cfg(cfg)

    output_dir = _resolve_path(str(cfg.get("output_dir", "runs/train")))
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_payload = {
        "config_source": cfg_source,
        "selected_profile": profile,
        "config": cfg,
    }
    write_json(output_dir / "resolved_config.json", resolved_payload)

    teacher_load_report = build_teacher_load_report(module)
    teacher_load_report_path: str | None = None
    if teacher_load_report is not None:
        teacher_load_report_path = str(output_dir / "teacher_load_report.json")
        write_json(output_dir / "teacher_load_report.json", teacher_load_report)

    run_metadata = build_run_metadata(
        cfg_source=cfg_source,
        selected_profile=profile,
        seed=seed,
        project_root=PROJECT_ROOT,
    )

    trainer_cfg = dict(cfg.get("trainer", {}))
    warmstart_cfg_raw = cfg.get("warmstart", {})
    warmstart_cfg = dict(warmstart_cfg_raw) if isinstance(warmstart_cfg_raw, dict) else {}
    cfg_warmstart_checkpoint_path = cfg.get("warmstart_checkpoint_path")
    if cfg_warmstart_checkpoint_path is None:
        cfg_warmstart_checkpoint_path = warmstart_cfg.get("checkpoint_path")
    selected_warmstart_path = warmstart_checkpoint_path or cfg_warmstart_checkpoint_path
    warmstart_continue_full_state = bool(warmstart_cfg.get("continue_full_state", False))
    warmstart_reset_lr_schedulers = bool(warmstart_cfg.get("reset_lr_schedulers", False))
    warmstart_optimizer_lr_overrides = _parse_optimizer_lr_overrides(
        warmstart_cfg=warmstart_cfg,
        use_manual_optimization=bool(module.use_manual_optimization),
    )

    if selected_warmstart_path is not None and ckpt_path is not None:
        raise ValueError("Warm-start migration and ckpt resume are mutually exclusive. Use only one of them.")

    start_path = "fresh_start"
    if selected_warmstart_path is not None:
        if warmstart_continue_full_state:
            start_path = "warmstart_migration_resume_state"
        else:
            start_path = "warmstart_migration"
    elif ckpt_path is not None:
        start_path = "resume_checkpoint"

    print(f"[train] start_path={start_path}")

    if max_steps is not None:
        trainer_cfg["max_steps"] = int(max_steps)
    if limit_train_batches is not None:
        trainer_cfg["limit_train_batches"] = float(limit_train_batches)
    if limit_val_batches is not None:
        trainer_cfg["limit_val_batches"] = float(limit_val_batches)

    checkpoint_interval_steps = int(trainer_cfg.get("checkpoint_interval_steps", 0))
    validation_audio_log_samples = int(trainer_cfg.get("validation_audio_log_samples", 2))
    validation_audio_log_max_batches = int(trainer_cfg.get("validation_audio_log_max_batches", 1))
    validation_audio_log_every_n_epochs = int(trainer_cfg.get("validation_audio_log_every_n_epochs", 1))
    logging_sample_rate = int(
        getattr(datamodule, "sample_rate", cfg.get("data", {}).get("sample_rate", 44100))
    )

    logger, logger_metadata = _build_experiment_logger(trainer_cfg, output_dir)
    artifact_logger = ValidationArtifactLogger(
        output_dir=output_dir,
        sample_rate=logging_sample_rate,
        max_samples=validation_audio_log_samples,
        max_batches=validation_audio_log_max_batches,
        every_n_epochs=validation_audio_log_every_n_epochs,
    )
    run_metadata["logging"] = {
        **logger_metadata,
        **artifact_logger.metadata_payload(),
    }
    run_metadata["ema"] = {
        "enabled": bool(module.ema_enabled),
        "decay": float(module.ema.decay) if module.ema is not None else None,
        "start_step": int(module.ema.start_step) if module.ema is not None else None,
        "update_every": int(module.ema.update_every) if module.ema is not None else None,
        "use_warmup": bool(module.ema.use_warmup) if module.ema is not None else None,
        "eval_mode": str(module.ema_eval_mode) if module.ema is not None else None,
    }
    run_metadata["teacher_loading"] = {
        "report_path": teacher_load_report_path,
        "teacher_count": int(teacher_load_report.get("teacher_count", 0)) if teacher_load_report else 0,
        "error_count": int(teacher_load_report.get("error_count", 0)) if teacher_load_report else 0,
        "status": str(teacher_load_report.get("status", "not_present")) if teacher_load_report else "not_present",
    }
    run_metadata["checkpoint_init"] = {
        "start_path": start_path,
        "ckpt_path": ckpt_path,
        "warmstart_checkpoint_path": (
            str(_resolve_path(str(selected_warmstart_path)))
            if selected_warmstart_path is not None
            else None
        ),
        "warmstart_continue_full_state": warmstart_continue_full_state,
        "warmstart_reset_lr_schedulers": warmstart_reset_lr_schedulers,
        "warmstart_optimizer_lr_overrides": {
            "generator": warmstart_optimizer_lr_overrides[0]
            if warmstart_optimizer_lr_overrides is not None
            else None,
            "discriminator": warmstart_optimizer_lr_overrides[1]
            if warmstart_optimizer_lr_overrides is not None and len(warmstart_optimizer_lr_overrides) > 1
            else None,
        },
        "strict_state_restore": bool(warmstart_continue_full_state),
        "strict_resume_checkpoint_path": None,
        "strict_resume_excluded_state_prefixes": [],
        "strict_resume_excluded_teacher_state_prefixes": [],
        "strict_resume_excluded_reconstructable_state_prefixes": [],
    }
    write_json(output_dir / "run_metadata.json", run_metadata)

    if teacher_load_report is not None and str(teacher_load_report.get("status", "")).lower() != "ok":
        raise ValueError(
            "Teacher checkpoint load invariant violation: "
            f"error_count={teacher_load_report['error_count']}. "
            f"See {output_dir / 'teacher_load_report.json'}."
        )

    callbacks = build_default_callbacks(
        output_dir=output_dir,
        checkpoint_interval_steps=checkpoint_interval_steps,
        artifact_logger=artifact_logger,
    )

    deterministic = bool(trainer_cfg.get("deterministic", False))
    benchmark = bool(trainer_cfg.get("benchmark", not deterministic))

    trainer_kwargs: dict[str, Any] = {
        "default_root_dir": str(output_dir),
        "logger": logger,
        "accelerator": trainer_cfg.get("accelerator", "auto"),
        "devices": trainer_cfg.get("devices", "auto"),
        "strategy": trainer_cfg.get("strategy", "auto"),
        "precision": trainer_cfg.get("precision", "32-true"),
        "max_epochs": int(trainer_cfg.get("max_epochs", 1)),
        "max_steps": int(trainer_cfg.get("max_steps", -1)),
        "log_every_n_steps": int(trainer_cfg.get("log_every_n_steps", 10)),
        "val_check_interval": trainer_cfg.get("val_check_interval", 1.0),
        "check_val_every_n_epoch": trainer_cfg.get("check_val_every_n_epoch", 1),
        "limit_train_batches": trainer_cfg.get("limit_train_batches", 1.0),
        "limit_val_batches": trainer_cfg.get("limit_val_batches", 1.0),
        "num_sanity_val_steps": int(trainer_cfg.get("num_sanity_val_steps", 1)),
        "callbacks": callbacks,
        "deterministic": deterministic,
        "benchmark": benchmark,
    }

    # Lightning forbids mixing Trainer-level clipping with manual calls to
    # self.clip_gradients(...), so manual-optimization runs must not pass
    # gradient_clip_val/gradient_clip_algorithm to Trainer.
    if not module.use_manual_optimization:
        trainer_kwargs["gradient_clip_val"] = float(trainer_cfg.get("gradient_clip_val", 0.0))
        trainer_kwargs["gradient_clip_algorithm"] = str(trainer_cfg.get("gradient_clip_algorithm", "norm"))

    trainer = pl.Trainer(**trainer_kwargs)

    fit_ckpt_path = ckpt_path
    if selected_warmstart_path is not None:
        resolved_warmstart_path = _resolve_path(str(selected_warmstart_path))
        semantic_prefixes: list[str] = []
        dual_segment_cfg_raw = trainer_cfg.get("post_training_dual_segment", {})
        dual_segment_cfg = dict(dual_segment_cfg_raw) if isinstance(dual_segment_cfg_raw, dict) else {}
        if bool(dual_segment_cfg.get("enabled", False)):
            semantic_head_name = str(dual_segment_cfg.get("semantic_head_name", "")).strip()
            if semantic_head_name:
                semantic_prefixes.append(f"auxiliary_heads.{semantic_head_name}.")

        allow_missing_target_prefixes = [
            str(item)
            for item in warmstart_cfg.get("allow_missing_target_prefixes", [])
        ]
        for prefix in semantic_prefixes:
            if prefix not in allow_missing_target_prefixes:
                allow_missing_target_prefixes.append(prefix)

        allow_unexpected_source_prefixes = [
            str(item)
            for item in warmstart_cfg.get("allow_unexpected_source_prefixes", [])
        ]

        migration_report = migrate_checkpoint_into_model(
            model=module.model,
            checkpoint_path=resolved_warmstart_path,
            allow_missing_target_prefixes=allow_missing_target_prefixes,
            allow_unexpected_source_prefixes=allow_unexpected_source_prefixes,
        )
        report_filename = str(warmstart_cfg.get("report_filename", "warmstart_migration_report.json")).strip()
        write_json(output_dir / report_filename, migration_report)
        if warmstart_continue_full_state:
            external_teacher_state_prefixes = collect_external_teacher_state_prefixes(module)
            reconstructable_loss_state_prefixes = collect_reconstructable_loss_state_prefixes(module)
            strict_resume_excluded_state_prefixes = sorted(
                set(external_teacher_state_prefixes).union(reconstructable_loss_state_prefixes)
            )

            strict_resume_checkpoint_filename = str(
                warmstart_cfg.get("strict_resume_checkpoint_filename", "strict_resume_migrated.ckpt")
            ).strip()
            strict_resume_checkpoint_path = output_dir / strict_resume_checkpoint_filename
            strict_resume_migration_report_filename = str(
                warmstart_cfg.get(
                    "strict_resume_migration_report_filename",
                    "strict_resume_checkpoint_migration_report.json",
                )
            ).strip()
            strict_resume_migration_report = migrate_checkpoint_for_strict_resume(
                module=module,
                checkpoint_path=resolved_warmstart_path,
                output_checkpoint_path=strict_resume_checkpoint_path,
                allow_missing_target_prefixes=allow_missing_target_prefixes,
                allow_unexpected_source_prefixes=allow_unexpected_source_prefixes,
                exclude_target_prefixes=strict_resume_excluded_state_prefixes,
                optimizer_state_templates=_build_optimizer_state_templates(module),
                optimizer_lr_overrides=warmstart_optimizer_lr_overrides,
                reset_lr_schedulers=warmstart_reset_lr_schedulers,
                lr_scheduler_state_templates=(
                    _build_lr_scheduler_state_templates(module)
                    if warmstart_reset_lr_schedulers
                    else None
                ),
            )
            write_json(output_dir / strict_resume_migration_report_filename, strict_resume_migration_report)

            run_metadata["checkpoint_init"]["strict_resume_excluded_state_prefixes"] = (
                strict_resume_excluded_state_prefixes
            )
            run_metadata["checkpoint_init"]["strict_resume_checkpoint_path"] = str(
                strict_resume_checkpoint_path
            )
            run_metadata["checkpoint_init"]["strict_resume_excluded_teacher_state_prefixes"] = (
                external_teacher_state_prefixes
            )
            run_metadata["checkpoint_init"][
                "strict_resume_excluded_reconstructable_state_prefixes"
            ] = reconstructable_loss_state_prefixes
            write_json(output_dir / "run_metadata.json", run_metadata)
            validate_strict_resume_state_checkpoint(
                checkpoint_path=strict_resume_checkpoint_path,
                expect_manual_optimization=bool(module.use_manual_optimization),
            )
            strict_prefit_report_filename = str(
                warmstart_cfg.get("strict_prefit_report_filename", "strict_resume_prefit_report.json")
            ).strip()
            strict_prefit_report = preflight_strict_resume_state_restore(
                module=module,
                checkpoint_path=strict_resume_checkpoint_path,
                allow_missing_target_prefixes=allow_missing_target_prefixes,
                exclude_state_prefixes=strict_resume_excluded_state_prefixes,
                exclude_state_prefix_groups={
                    "teacher": external_teacher_state_prefixes,
                    "reconstructable_loss_buffers": reconstructable_loss_state_prefixes,
                },
                output_dir=output_dir,
                report_filename=strict_prefit_report_filename,
            )
            if strict_prefit_report["status"] != "ok":
                raise ValueError(
                    "Strict prefit state restore invariant violation: "
                    f"shape_mismatches={strict_prefit_report['shape_mismatch_count']}, "
                    f"disallowed_missing_target_keys={strict_prefit_report['disallowed_missing_target_key_count']}, "
                    f"unexpected_source_keys={strict_prefit_report['unexpected_source_key_count']}. "
                    f"See {output_dir / strict_prefit_report_filename}."
                )
            fit_ckpt_path = str(strict_resume_checkpoint_path)
        else:
            fit_ckpt_path = None

    trainer.fit(module, datamodule=datamodule, ckpt_path=fit_ckpt_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified profile-driven codec training")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Named profile under configs/train/profiles or direct profile yaml path.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct training config yaml (overrides profile selection).",
    )
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="Optional checkpoint path to resume training.",
    )
    parser.add_argument(
        "--warmstart-checkpoint-path",
        type=str,
        default=None,
        help="Optional checkpoint path for architecture-changed warm-start migration.",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit-train-batches", type=float, default=None)
    parser.add_argument("--limit-val-batches", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training(
        profile=args.profile,
        config=args.config,
        ckpt_path=args.ckpt_path,
        warmstart_checkpoint_path=args.warmstart_checkpoint_path,
        max_steps=args.max_steps,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )


if __name__ == "__main__":
    main()
