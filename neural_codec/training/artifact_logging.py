"""Training artifact logging callbacks for Phase 11 observability work."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover - fallback for older environments
    import pytorch_lightning as pl

import soundfile as sf
import torch


def _sanitize_fragment(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return sanitized.strip("_") or "sample"


class ValidationArtifactLogger(pl.Callback):
    """Log validation audio artifacts and a human-readable run summary."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        sample_rate: int,
        max_samples: int = 2,
        max_batches: int = 1,
        every_n_epochs: int = 1,
        summary_filename: str = "run_summary.log",
    ) -> None:
        super().__init__()
        if int(sample_rate) <= 0:
            raise ValueError("sample_rate must be > 0.")
        if int(max_samples) < 0:
            raise ValueError("max_samples must be >= 0.")
        if int(max_batches) <= 0:
            raise ValueError("max_batches must be > 0.")
        if int(every_n_epochs) <= 0:
            raise ValueError("every_n_epochs must be > 0.")

        self.output_dir = Path(output_dir)
        self.sample_rate = int(sample_rate)
        self.max_samples = int(max_samples)
        self.max_batches = int(max_batches)
        self.every_n_epochs = int(every_n_epochs)
        self.summary_path = self.output_dir / summary_filename
        self.validation_audio_dir = self.output_dir / "validation_audio"
        self._last_artifact_epoch: int | None = None
        self._active_artifact_epoch: int | None = None
        self._written_pairs: list[str] = []

    def metadata_payload(self) -> dict[str, Any]:
        return {
            "summary_log_path": str(self.summary_path),
            "validation_audio_dir": str(self.validation_audio_dir),
            "validation_audio_format": "flac",
            "validation_audio_log_samples": self.max_samples,
            "validation_audio_log_max_batches": self.max_batches,
            "validation_audio_log_every_n_epochs": self.every_n_epochs,
        }

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True):
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.validation_audio_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(
            "\n".join(
                [
                    "# PP-DAC-Open Run Summary",
                    f"default_root_dir: {getattr(trainer, 'default_root_dir', self.output_dir)}",
                    f"validation_audio_dir: {self.validation_audio_dir}",
                    "validation_audio_format: flac",
                    f"validation_audio_log_samples: {self.max_samples}",
                    f"validation_audio_log_max_batches: {self.max_batches}",
                    f"validation_audio_log_every_n_epochs: {self.every_n_epochs}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def _should_log_artifacts(self, trainer: pl.Trainer) -> bool:
        if not getattr(trainer, "is_global_zero", True):
            return False
        if bool(getattr(trainer, "sanity_checking", False)):
            return False
        if self.max_samples <= 0:
            return False
        epoch = int(getattr(trainer, "current_epoch", 0))
        if self._last_artifact_epoch == epoch:
            return False
        return (epoch + 1) % self.every_n_epochs == 0

    def _append_summary_line(self, text: str) -> None:
        with self.summary_path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")

    def _write_audio_file(self, path: Path, audio: torch.Tensor) -> None:
        clamped = audio.detach().cpu().float().clamp(-1.0, 1.0)
        sf.write(str(path), clamped.transpose(0, 1).numpy(), self.sample_rate, format="FLAC")

    def _log_audio_to_backend(
        self,
        trainer: pl.Trainer,
        *,
        tag: str,
        audio: torch.Tensor,
        global_step: int,
    ) -> None:
        logger = getattr(trainer, "logger", None)
        experiment = getattr(logger, "experiment", None)
        if experiment is None:
            return

        audio_cpu = audio.detach().cpu().float().clamp(-1.0, 1.0)
        if hasattr(experiment, "add_audio"):
            # TensorBoard SummaryWriter.add_audio expects a 1D tensor, so use a
            # deterministic mono fold-down for multi-channel validation samples.
            if audio_cpu.ndim != 2 or audio_cpu.shape[0] <= 0:
                return
            if audio_cpu.shape[0] == 1:
                tb_audio = audio_cpu[0]
            else:
                tb_audio = audio_cpu.mean(dim=0)
            experiment.add_audio(
                tag,
                tb_audio,
                global_step=global_step,
                sample_rate=self.sample_rate,
            )
            return

        if not hasattr(experiment, "log"):
            return

        try:
            wandb = importlib.import_module("wandb")
        except ImportError:
            return

        experiment.log(
            {
                tag: wandb.Audio(
                    audio_cpu.transpose(0, 1).numpy(),
                    sample_rate=self.sample_rate,
                    caption=tag,
                )
            },
            step=global_step,
        )

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del outputs
        if dataloader_idx != 0 or not self._should_log_artifacts(trainer):
            return
        if batch_idx >= self.max_batches:
            return

        epoch = int(getattr(trainer, "current_epoch", 0))
        if self._active_artifact_epoch != epoch:
            self._active_artifact_epoch = epoch
            self._written_pairs = []

        remaining = self.max_samples - len(self._written_pairs)
        if remaining <= 0:
            return

        audio, lengths = pl_module._validate_audio_batch(batch)
        ema = getattr(pl_module, "ema", None)
        ema_eval_mode = str(getattr(pl_module, "ema_eval_mode", "raw")).strip().lower()
        ema_active = ema is not None and bool(getattr(ema, "is_active", False))
        use_ema_primary = ema_active and ema_eval_mode == "ema"
        log_ema_side_by_side = ema_active and ema_eval_mode == "both"

        with torch.no_grad():
            if use_ema_primary:
                with ema.average_parameters(pl_module.model):
                    model_outputs = pl_module.model(audio, lengths=lengths)
            else:
                model_outputs = pl_module.model(audio, lengths=lengths)

            audio_hat_ema: torch.Tensor | None = None
            if log_ema_side_by_side:
                with ema.average_parameters(pl_module.model):
                    model_outputs_ema = pl_module.model(audio, lengths=lengths)
                audio_hat_ema = model_outputs_ema["audio_hat"].detach().cpu()

        audio_hat = model_outputs["audio_hat"].detach().cpu()
        audio = audio.detach().cpu()
        path_entries = batch.get("path") if isinstance(batch, dict) else None
        paths = path_entries if isinstance(path_entries, list) else ["sample"] * int(audio.shape[0])

        global_step = int(getattr(trainer, "global_step", 0))

        for local_idx in range(min(remaining, int(audio.shape[0]))):
            sample_idx = len(self._written_pairs)
            valid_len = int(audio.shape[-1])
            if lengths is not None:
                valid_len = min(valid_len, int(lengths[local_idx].item()))
            valid_len = min(valid_len, int(audio_hat.shape[-1]))
            if audio_hat_ema is not None:
                valid_len = min(valid_len, int(audio_hat_ema.shape[-1]))

            source_name = Path(str(paths[local_idx])).stem
            stem = _sanitize_fragment(source_name)
            prefix = f"epoch{epoch:04d}_step{global_step:08d}_sample{sample_idx:02d}_{stem}"

            reference = audio[local_idx, :, :valid_len]
            reconstruction = audio_hat[local_idx, :, :valid_len]

            reference_path = self.validation_audio_dir / f"{prefix}_reference.flac"
            reconstruction_path = self.validation_audio_dir / f"{prefix}_reconstruction.flac"

            self._write_audio_file(reference_path, reference)
            self._write_audio_file(reconstruction_path, reconstruction)
            self._log_audio_to_backend(
                trainer,
                tag=f"val/audio/reference/{stem}/sample_{sample_idx}",
                audio=reference,
                global_step=global_step,
            )
            self._log_audio_to_backend(
                trainer,
                tag=f"val/audio/reconstruction/{stem}/sample_{sample_idx}",
                audio=reconstruction,
                global_step=global_step,
            )
            written_entry = f"{reference_path.name},{reconstruction_path.name}"
            if audio_hat_ema is not None:
                reconstruction_ema = audio_hat_ema[local_idx, :, :valid_len]
                reconstruction_ema_path = self.validation_audio_dir / f"{prefix}_reconstruction_ema.flac"
                self._write_audio_file(reconstruction_ema_path, reconstruction_ema)
                self._log_audio_to_backend(
                    trainer,
                    tag=f"val/audio/reconstruction_ema/{stem}/sample_{sample_idx}",
                    audio=reconstruction_ema,
                    global_step=global_step,
                )
                written_entry = f"{written_entry},{reconstruction_ema_path.name}"
            self._written_pairs.append(written_entry)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True):
            return
        if bool(getattr(trainer, "sanity_checking", False)):
            return

        current_epoch = int(getattr(trainer, "current_epoch", 0))
        global_step = int(getattr(trainer, "global_step", 0))
        if self._active_artifact_epoch == current_epoch and self._written_pairs:
            self._append_summary_line(
                "validation_artifacts "
                f"epoch={current_epoch} step={global_step} files={';'.join(self._written_pairs)}"
            )
            self._last_artifact_epoch = current_epoch
            self._active_artifact_epoch = None
            self._written_pairs = []

        callback_metrics = getattr(trainer, "callback_metrics", {})

        formatted_metrics: list[str] = []
        preferred_keys = [
            "val_epoch/loss",
            "val_epoch/loss/total",
            "val_epoch/loss/mel_stereo_lr_ms/mel_total",
            "val_epoch/loss/stft_stereo_lr_sum_diff/stft_total",
            "val_epoch/loss/stft_stereo_lr_sum_diff/stft_lr_total",
            "val_epoch/loss/stft_stereo_lr_sum_diff/stft_sum_total",
            "val_epoch/loss/stft_stereo_lr_sum_diff/stft_diff_total",
            "val_epoch/loss/stft_stereo_lr_sum_diff/stft_sum_diff_total",
            "val_epoch/loss/waveform/l1",
            "val_epoch_ema/loss",
            "val_epoch_ema/loss/total",
            "val_epoch_ema/loss/mel_stereo_lr_ms/mel_total",
            "val_epoch_ema/loss/stft_stereo_lr_sum_diff/stft_total",
            "val_epoch_ema/loss/stft_stereo_lr_sum_diff/stft_lr_total",
            "val_epoch_ema/loss/stft_stereo_lr_sum_diff/stft_sum_total",
            "val_epoch_ema/loss/stft_stereo_lr_sum_diff/stft_diff_total",
            "val_epoch_ema/loss/stft_stereo_lr_sum_diff/stft_sum_diff_total",
            "val_epoch_ema/loss/waveform/l1",
            "train_epoch/loss",
            "train_step/loss",
            "train_step/loss/stft_stereo_lr_sum_diff/stft_total",
            "train_step/loss/stft_stereo_lr_sum_diff/stft_lr_total",
            "train_step/loss/stft_stereo_lr_sum_diff/stft_sum_total",
            "train_step/loss/stft_stereo_lr_sum_diff/stft_diff_total",
            "train_step/loss/stft_stereo_lr_sum_diff/stft_sum_diff_total",
            "opt_step/lr_generator",
            "opt_step/lr_discriminator",
            "opt_step/step_generator",
            "opt_step/grad_norm_generator_manual_clip_pre_unscaled",
            "opt_step/grad_norm_generator_manual_clip_post_unscaled",
            "opt_step/grad_norm_discriminator_manual_clip_pre_unscaled",
            "opt_step/grad_norm_discriminator_manual_clip_post_unscaled",
        ]

        for key in preferred_keys:
            if key not in callback_metrics:
                continue
            value = callback_metrics[key]
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                metric_value = float(value.detach().cpu().item())
            else:
                try:
                    metric_value = float(value)
                except (TypeError, ValueError):
                    continue
            formatted_metrics.append(f"{key}={metric_value:.6f}")

        if not formatted_metrics:
            formatted_metrics.append("metrics=none")

        self._append_summary_line(
            f"validation_summary epoch={current_epoch} step={global_step} " + " ".join(formatted_metrics)
        )