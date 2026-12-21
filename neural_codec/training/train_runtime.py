"""Runtime helpers for trainer logger and callback wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger
except ImportError:  # pragma: no cover - fallback for older environments
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
    except Exception:
        return None
    return loaded if isinstance(loaded, dict) else None


class LatestSymlinkModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that atomically symlinks latest.ckpt to each saved checkpoint."""

    def _save_checkpoint(self, trainer: pl.Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if not getattr(trainer, "is_global_zero", True):
            return
        target = Path(filepath)
        if not target.is_file():
            return
        latest_path = target.parent / "latest.ckpt"
        tmp_path = target.parent / f".latest.ckpt.tmp.{os.getpid()}"
        if tmp_path.exists() or tmp_path.is_symlink():
            tmp_path.unlink()
        os.symlink(target.name, tmp_path)
        os.replace(tmp_path, latest_path)


def _build_tensorboard_logger(output_dir: Path) -> tuple[Any, dict[str, Any]]:
    return TensorBoardLogger(save_dir=str(output_dir), name="lightning_logs"), {
        "backend": "tensorboard",
        "tensorboard_root_dir": str(output_dir / "lightning_logs"),
    }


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
    try:
        try:
            from lightning.pytorch.loggers import WandbLogger
        except ImportError:  # pragma: no cover - fallback for older environments
            from pytorch_lightning.loggers import WandbLogger
    except ImportError as exc:  # pragma: no cover - import path guard
        raise ImportError(
            "W&B logging requires WandbLogger support in Lightning and the 'wandb' package installed."
        ) from exc

    return WandbLogger(
        save_dir=str(output_dir),
        project=project,
        entity=entity,
        name=run_name,
        tags=tags,
        id=run_id,
        resume=resume,
        log_model=False,
    )


def build_experiment_logger(
    trainer_cfg: dict[str, Any],
    output_dir: Path,
    *,
    create_wandb_logger: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    backend = str(trainer_cfg.get("logger_backend", "tensorboard")).strip().lower()
    if backend == "tensorboard":
        return _build_tensorboard_logger(output_dir)

    if backend != "wandb":
        raise ValueError(f"Unsupported trainer.logger_backend '{backend}'.")

    existing_metadata = _load_json_if_exists(output_dir / "run_metadata.json") or {}
    existing_logging = existing_metadata.get("logging", {}) if isinstance(existing_metadata, dict) else {}
    if not isinstance(existing_logging, dict):
        existing_logging = {}

    run_id = str(existing_logging.get("wandb_run_id") or uuid4().hex)
    project = str(trainer_cfg.get("logger_project"))
    entity = trainer_cfg.get("logger_entity")
    run_name = trainer_cfg.get("logger_run_name")
    tags = [str(tag) for tag in trainer_cfg.get("logger_tags", [])]
    resume = str(trainer_cfg.get("logger_resume", "allow"))

    wandb_logger_factory = create_wandb_logger or _create_wandb_logger
    logger = wandb_logger_factory(
        output_dir=output_dir,
        project=project,
        entity=str(entity) if entity is not None else None,
        run_name=str(run_name) if run_name is not None else None,
        tags=tags,
        run_id=run_id,
        resume=resume,
    )
    return logger, {
        "backend": "wandb",
        "wandb_project": project,
        "wandb_entity": str(entity) if entity is not None else None,
        "wandb_run_name": str(run_name) if run_name is not None else None,
        "wandb_run_id": run_id,
        "wandb_resume": resume,
        "wandb_tags": tags,
    }


def build_default_callbacks(
    *,
    output_dir: Path,
    checkpoint_interval_steps: int,
    artifact_logger: Any,
) -> list[Any]:
    interval_ckpt_kwargs: dict[str, Any] = {
        "dirpath": str(output_dir / "checkpoints"),
        "filename": "step{step:08d}",
        "monitor": None,
        "save_top_k": -1,
        "save_last": False,
        "auto_insert_metric_name": False,
        "enable_version_counter": False,
    }
    if checkpoint_interval_steps > 0:
        interval_ckpt_kwargs["every_n_train_steps"] = checkpoint_interval_steps
        interval_ckpt_kwargs["every_n_epochs"] = 0
    else:
        interval_ckpt_kwargs["every_n_train_steps"] = 0
        interval_ckpt_kwargs["every_n_epochs"] = 1
        interval_ckpt_kwargs["save_on_train_epoch_end"] = True

    return [
        LatestSymlinkModelCheckpoint(**interval_ckpt_kwargs),
        LearningRateMonitor(logging_interval="step"),
        artifact_logger,
    ]
