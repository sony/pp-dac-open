"""PyTorch Lightning module for reconstruction-only codec training."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import random
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover - fallback for older environments
    import pytorch_lightning as pl

from neural_codec.losses.collection import LossCollection
from neural_codec.models.codec import NeuralCodec

from .ema import GeneratorEMA
from .optimizers import build_optimizer, build_scheduler

def set_requires_grad(module, flag: bool):
    for p in module.parameters():
        p.requires_grad_(flag)

class ReconstructionLightningModule(pl.LightningModule):
    """Minimal training module for codec reconstruction objectives."""
    _QUANTIZER_LOSS_KEYS = ("commitment_loss", "codebook_loss", "entropy_aux_loss")
    _QUANTIZER_INFO_KEYS = ("code_usage_ratio", "bit_balance_abs_error", "per_sample_entropy", "batch_entropy")

    def __init__(
        self,
        model: NeuralCodec,
        losses: LossCollection,
        optimizer_cfg: Mapping[str, Any] | None = None,
        quantizer_loss_weights: Mapping[str, float] | None = None,
        scheduler_cfg: Mapping[str, Any] | None = None,
        discriminator: nn.Module | None = None,
        generator_losses: LossCollection | None = None,
        discriminator_losses: LossCollection | None = None,
        discriminator_optimizer_cfg: Mapping[str, Any] | None = None,
        discriminator_scheduler_cfg: Mapping[str, Any] | None = None,
        optimization_schedule: Mapping[str, Any] | None = None,
        manual_gradient_clip_val_generator: float = 0.0,
        manual_gradient_clip_val_discriminator: float = 0.0,
        manual_gradient_clip_algorithm: str = "norm",
        gradient_diagnostic_prefixes: Mapping[str, str] | None = None,
        gradient_diagnostic_log_every_n_steps: int = 0,
        quantizer_monitor_window_steps: int = 0,
        post_training_dual_segment_cfg: Mapping[str, Any] | None = None,
        ema_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.losses = losses
        self.optimizer_cfg = dict(optimizer_cfg or {"type": "adamw", "lr": 3e-4, "weight_decay": 0.0})
        self.scheduler_cfg = dict(scheduler_cfg or {})
        self.quantizer_loss_weights = dict(quantizer_loss_weights or {})
        self._effective_quantizer_loss_weights = {
            key: float(self.quantizer_loss_weights.get(key, 1.0))
            for key in self._QUANTIZER_LOSS_KEYS
        }
        self._compute_quantizer_losses = any(
            weight != 0.0 for weight in self._effective_quantizer_loss_weights.values()
        )

        self.discriminator = discriminator
        self.generator_losses = generator_losses
        self.discriminator_losses = discriminator_losses
        self.discriminator_optimizer_cfg = dict(
            discriminator_optimizer_cfg
            or {"type": "adamw", "lr": 3e-4, "weight_decay": 0.0}
        )
        self.discriminator_scheduler_cfg = dict(discriminator_scheduler_cfg or {})
        schedule = dict(optimization_schedule or {})
        self.g_steps = int(schedule.get("g_steps", 1))
        self.d_steps = int(schedule.get("d_steps", 1))
        if self.g_steps <= 0 or self.d_steps <= 0:
            raise ValueError("optimization_schedule g_steps and d_steps must be > 0")
        if self.g_steps != 1 or self.d_steps != 1:
            raise ValueError(
                "DAC-aligned adversarial training requires optimization_schedule g_steps=1 and d_steps=1."
            )

        self.manual_gradient_clip_val_generator = float(manual_gradient_clip_val_generator)
        if self.manual_gradient_clip_val_generator < 0.0:
            raise ValueError("manual_gradient_clip_val_generator must be >= 0.")
        self.manual_gradient_clip_val_discriminator = float(manual_gradient_clip_val_discriminator)
        if self.manual_gradient_clip_val_discriminator < 0.0:
            raise ValueError("manual_gradient_clip_val_discriminator must be >= 0.")
        self.manual_gradient_clip_algorithm = str(manual_gradient_clip_algorithm).strip().lower()
        if self.manual_gradient_clip_algorithm not in {"norm", "value"}:
            raise ValueError("manual_gradient_clip_algorithm must be one of: norm, value.")
        self.gradient_diagnostic_prefixes = {
            str(name): str(prefix)
            for name, prefix in (gradient_diagnostic_prefixes or {}).items()
        }
        self.gradient_diagnostic_log_every_n_steps = int(gradient_diagnostic_log_every_n_steps)
        if self.gradient_diagnostic_log_every_n_steps < 0:
            raise ValueError("gradient_diagnostic_log_every_n_steps must be >= 0.")
        self._auto_grad_stats_after_clip: dict[str, float] | None = None
        self.quantizer_monitor_window_steps = int(quantizer_monitor_window_steps)
        if self.quantizer_monitor_window_steps < 0:
            raise ValueError("quantizer_monitor_window_steps must be >= 0.")
        self._quantizer_monitor_codes: deque[torch.Tensor] = deque(maxlen=self.quantizer_monitor_window_steps or None)
        self._quantizer_monitor_bit_sums: deque[torch.Tensor] = deque(maxlen=self.quantizer_monitor_window_steps or None)
        self._quantizer_monitor_token_counts: deque[int] = deque(maxlen=self.quantizer_monitor_window_steps or None)
        self._quantizer_monitor_codebook_dim: int | None = None

        dual_segment_cfg = dict(post_training_dual_segment_cfg or {})
        self.enable_post_training_dual_segment = bool(dual_segment_cfg.get("enabled", False))
        self.semantic_segment_num_samples = int(dual_segment_cfg.get("semantic_segment_num_samples", 0))
        self.codec_segment_num_samples = int(dual_segment_cfg.get("codec_segment_num_samples", 0))
        self.semantic_head_name = str(dual_segment_cfg.get("semantic_head_name", "semantic")).strip()
        semantic_loss_names = dual_segment_cfg.get("semantic_loss_names", ["semantic_distill"])
        if not isinstance(semantic_loss_names, list) or len(semantic_loss_names) == 0:
            raise ValueError("post_training_dual_segment_cfg.semantic_loss_names must be a non-empty list.")
        self.semantic_loss_names = {str(name).strip() for name in semantic_loss_names if str(name).strip()}
        if not self.semantic_loss_names:
            raise ValueError("post_training_dual_segment_cfg.semantic_loss_names must include at least one non-empty name.")
        if self.enable_post_training_dual_segment:
            if self.semantic_segment_num_samples <= 0:
                raise ValueError(
                    "post_training_dual_segment_cfg.semantic_segment_num_samples must be > 0 when enabled."
                )
            if self.codec_segment_num_samples <= 0:
                raise ValueError(
                    "post_training_dual_segment_cfg.codec_segment_num_samples must be > 0 when enabled."
                )
            if self.codec_segment_num_samples > self.semantic_segment_num_samples:
                raise ValueError(
                    "post_training_dual_segment_cfg.codec_segment_num_samples must be <= semantic_segment_num_samples."
                )
            if not self.semantic_head_name:
                raise ValueError("post_training_dual_segment_cfg.semantic_head_name must be a non-empty string.")

        self.use_manual_optimization = self.discriminator is not None
        if self.use_manual_optimization:
            if self.generator_losses is None or self.discriminator_losses is None:
                raise ValueError(
                    "generator_losses and discriminator_losses are required when discriminator is provided."
                )
            self.automatic_optimization = False
        if self.enable_post_training_dual_segment and not self.use_manual_optimization:
            raise ValueError(
                "post_training_dual_segment_cfg.enabled requires discriminator/manual optimization path."
            )

        # Persistent step counter for generator updates so logs/checkpoints can
        # report generator progress independently from Lightning global_step.
        self.register_buffer("generator_update_step", torch.tensor(0, dtype=torch.long), persistent=True)
        self._generator_update_step_int: int = 0

        ema_settings = dict(ema_cfg or {})
        self.ema_enabled = bool(ema_settings.get("enabled", False))
        self.ema_eval_mode = str(ema_settings.get("eval_mode", "both")).strip().lower()
        if self.ema_eval_mode not in {"ema", "both", "raw"}:
            raise ValueError(
                f"ema.eval_mode must be one of: ema, both, raw. Got '{self.ema_eval_mode}'."
            )
        self.ema: GeneratorEMA | None = None
        self._ema_loaded_from_checkpoint: bool = False
        self._ema_missing_param_names: list[str] = []
        self._ema_runtime_synced: bool = False
        if self.ema_enabled:
            self.ema = GeneratorEMA(
                self.model,
                decay=float(ema_settings.get("decay", 0.999)),
                start_step=int(ema_settings.get("start_step", 0)),
                update_every=int(ema_settings.get("update_every", 1)),
                use_warmup=bool(ema_settings.get("use_warmup", True)),
            )

    def _sync_ema_runtime_state(self) -> None:
        self._generator_update_step_int = int(self.generator_update_step.item())
        if self.ema is None:
            self._ema_runtime_synced = True
            return

        if not self._ema_loaded_from_checkpoint:
            self.ema.copy_from(self.model)
            self.ema.sync_started_state(self._generator_update_step_int)
        elif self._ema_missing_param_names:
            self.ema.copy_missing_from(self.model, self._ema_missing_param_names)
            self._ema_missing_param_names = []

        self.ema.to(self.device)
        self._ema_runtime_synced = True

    def on_fit_start(self) -> None:
        self._sync_ema_runtime_state()

    def on_validation_start(self) -> None:
        if not self._ema_runtime_synced:
            self._sync_ema_runtime_state()
        elif self.ema is not None:
            self.ema.to(self.device)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.state_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self._ema_runtime_synced = False
        if self.ema is None:
            return
        ema_state = checkpoint.get("ema_state_dict")
        if isinstance(ema_state, Mapping):
            self._ema_missing_param_names = self.ema.load_state_dict(ema_state)
            self._ema_loaded_from_checkpoint = True
        else:
            self._ema_loaded_from_checkpoint = False
            self._ema_missing_param_names = []

    def _update_ema_after_generator_step(self, *, batch_size: int | None = None) -> None:
        if self.ema is None:
            return
        updated = self.ema.update(self.model, generator_step=self._generator_update_step_int)
        if updated and batch_size is not None:
            self._log_metric(
                "opt_step/ema_decay",
                float(self.ema.current_decay()),
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

    def _is_distributed_training(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return False
        world_size = int(getattr(trainer, "world_size", 1))
        return world_size > 1

    def _log_metric(self, name: str, value: Any, **kwargs: Any) -> None:
        on_epoch = bool(kwargs.get("on_epoch", False))
        if "sync_dist" not in kwargs:
            kwargs["sync_dist"] = on_epoch and self._is_distributed_training()
        self.log(name, value, **kwargs)

    def _should_compute_diagnostic_losses(self) -> bool:
        if not self.training or not torch.is_grad_enabled():
            return True
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return True
        logger_connector = getattr(trainer, "_logger_connector", None)
        if logger_connector is not None and hasattr(logger_connector, "should_update_logs"):
            return bool(logger_connector.should_update_logs)
        log_every = int(getattr(trainer, "log_every_n_steps", 1))
        if log_every <= 0:
            return False
        return (int(self.global_step) + 1) % log_every == 0

    def _build_loss_step_info(self) -> dict[str, Any]:
        return {
            "global_step": int(self.global_step),
            "compute_diagnostic_losses": self._should_compute_diagnostic_losses(),
        }

    def _compute_reconstruction_total_loss(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        include_loss_names: set[str] | None = None,
        include_quantizer_losses: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        recon_total, recon_logs = self.losses(
            outputs=outputs,
            batch=batch,
            step_info=self._build_loss_step_info(),
            include_loss_names=include_loss_names,
        )

        if include_quantizer_losses is None:
            include_quantizer_losses = include_loss_names is None

        q_total = recon_total.new_tensor(0.0)
        q_logs: dict[str, torch.Tensor] = {}
        if include_quantizer_losses and self._compute_quantizer_losses:
            q_losses = outputs.get("quantizer_losses", {})
            if not isinstance(q_losses, Mapping):
                raise TypeError("Model output 'quantizer_losses' must be a mapping.")

            for name in self._QUANTIZER_LOSS_KEYS:
                value = q_losses.get(name)
                if not isinstance(value, torch.Tensor):
                    continue
                weight = self._effective_quantizer_loss_weights[name]
                if weight == 0.0:
                    # Skip zero-weight terms entirely to avoid 0 * inf -> NaN.
                    continue
                weighted = weight * value
                q_total = q_total + weighted
                q_logs[f"loss/quantizer/{name}"] = value.detach()
                q_logs[f"loss/quantizer/{name}_weighted"] = weighted.detach()

        outputs_info = outputs.get("info", {})
        if isinstance(outputs_info, Mapping):
            quantizer_info = outputs_info.get("quantizer", {})
            if isinstance(quantizer_info, Mapping):
                for name in self._QUANTIZER_INFO_KEYS:
                    value = quantizer_info.get(name)
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        q_logs[f"metric/quantizer/{name}"] = value.detach()
                q_logs.update(self._update_quantizer_monitor(outputs=outputs, quantizer_info=quantizer_info))

        total = recon_total + q_total
        logs = {**recon_logs, **q_logs, "loss/quantizer_total": q_total.detach(), "loss/train_total": total.detach()}
        return total, logs

    def _extract_quantizer_family(self, quantizer_info: Mapping[str, Any]) -> str | None:
        family = quantizer_info.get("family")
        if isinstance(family, str):
            return family

        for nested_key in ("per_group", "per_stage"):
            nested = quantizer_info.get(nested_key)
            if isinstance(nested, list) and nested:
                first = nested[0]
                if isinstance(first, Mapping):
                    family = first.get("family")
                    if isinstance(family, str):
                        return family
        return None

    def _extract_codebook_dim(self, quantizer_info: Mapping[str, Any]) -> int | None:
        codebook_dim = quantizer_info.get("codebook_dim")
        if isinstance(codebook_dim, int):
            return codebook_dim

        for nested_key in ("per_group", "per_stage"):
            nested = quantizer_info.get(nested_key)
            if isinstance(nested, list) and nested:
                first = nested[0]
                if isinstance(first, Mapping):
                    codebook_dim = first.get("codebook_dim")
                    if isinstance(codebook_dim, int):
                        return codebook_dim
        return None

    def _reset_quantizer_monitor(self) -> None:
        self._quantizer_monitor_codes.clear()
        self._quantizer_monitor_bit_sums.clear()
        self._quantizer_monitor_token_counts.clear()
        self._quantizer_monitor_codebook_dim = None

    def _update_quantizer_monitor(
        self,
        *,
        outputs: Mapping[str, Any],
        quantizer_info: Mapping[str, Any],
    ) -> dict[str, torch.Tensor]:
        if not self.training or self.quantizer_monitor_window_steps <= 0:
            return {}

        family = self._extract_quantizer_family(quantizer_info)
        if family != "lfq":
            return {}

        codebook_dim = self._extract_codebook_dim(quantizer_info)
        if codebook_dim is None or codebook_dim <= 0:
            return {}

        codes = outputs.get("codes")
        if not isinstance(codes, torch.Tensor):
            return {}

        flat_codes = codes.detach().long().reshape(-1)
        if flat_codes.numel() == 0:
            return {}

        if self._quantizer_monitor_codebook_dim != codebook_dim:
            self._reset_quantizer_monitor()
            self._quantizer_monitor_codebook_dim = codebook_dim

        mask = (2 ** torch.arange(codebook_dim - 1, -1, -1, dtype=torch.long, device=flat_codes.device)).view(1, -1)
        bit_sums = ((flat_codes.unsqueeze(-1) & mask) != 0).to(torch.float64).sum(dim=0).cpu()

        self._quantizer_monitor_codes.append(flat_codes.cpu())
        self._quantizer_monitor_bit_sums.append(bit_sums)
        self._quantizer_monitor_token_counts.append(int(flat_codes.numel()))

        monitor_codes = torch.cat(list(self._quantizer_monitor_codes), dim=0)
        unique_codes = int(monitor_codes.unique().numel())
        vocab_size = float(2**codebook_dim)

        total_tokens = sum(self._quantizer_monitor_token_counts)
        total_bit_sums = torch.stack(list(self._quantizer_monitor_bit_sums), dim=0).sum(dim=0)
        rolling_bit_mean = total_bit_sums / float(total_tokens)
        rolling_bit_balance_abs_error = (rolling_bit_mean - 0.5).abs().mean()

        device = codes.device
        return {
            "metric/quantizer_window/code_usage_ratio": torch.tensor(unique_codes / vocab_size, device=device),
            "metric/quantizer_window/bit_balance_abs_error": rolling_bit_balance_abs_error.to(device=device, dtype=torch.float32),
            "metric/quantizer_window/fill_steps": torch.tensor(float(len(self._quantizer_monitor_codes)), device=device),
        }

    def _compute_generator_total_loss(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        include_reconstruction_loss_names: set[str] | None = None,
        include_adversarial_losses: bool = True,
        include_quantizer_losses: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        recon_total, recon_logs = self._compute_reconstruction_total_loss(
            outputs=outputs,
            batch=batch,
            include_loss_names=include_reconstruction_loss_names,
            include_quantizer_losses=include_quantizer_losses,
        )

        if self.generator_losses is None or not include_adversarial_losses:
            return recon_total, recon_logs

        adv_total, adv_logs = self.generator_losses(
            outputs=outputs,
            batch=batch,
            step_info=self._build_loss_step_info(),
        )
        total = recon_total + adv_total
        logs = {
            **recon_logs,
            **{f"adv/{k}": v for k, v in adv_logs.items()},
            "loss/generator_reconstruction": recon_total.detach(),
            "loss/generator_adversarial": adv_total.detach(),
            "loss/generator_total": total.detach(),
        }
        return total, logs

    def _compute_total_loss(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Backward-compatible alias for reconstruction+quantizer total loss."""
        return self._compute_reconstruction_total_loss(outputs=outputs, batch=batch)

    def _extract_subsegment(
        self,
        audio: torch.Tensor,
        lengths: torch.Tensor | None,
        target_num_samples: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if target_num_samples <= 0:
            raise ValueError("target_num_samples must be > 0.")

        batch_size, channels, total_samples = audio.shape
        if lengths is None:
            valid_lengths = torch.full(
                (batch_size,),
                fill_value=int(total_samples),
                dtype=torch.long,
                device=audio.device,
            )
        else:
            valid_lengths = lengths.to(device=audio.device, dtype=torch.long).view(batch_size)

        segments: list[torch.Tensor] = []
        segment_lengths: list[int] = []
        for sample_idx in range(batch_size):
            sample = audio[sample_idx]
            valid = int(valid_lengths[sample_idx].item())
            valid = max(0, min(valid, int(total_samples)))

            if valid >= target_num_samples:
                max_start = valid - target_num_samples
                start = random.randint(0, max_start) if max_start > 0 else 0
                segment = sample[:, start : start + target_num_samples]
                segment_valid = target_num_samples
            else:
                raw = sample[:, :valid]
                pad = target_num_samples - valid
                segment = F.pad(raw, (0, pad))
                segment_valid = valid

            if segment.shape != (channels, target_num_samples):
                raise RuntimeError(
                    "Subsegment extraction produced unexpected shape: "
                    f"got {tuple(segment.shape)}, expected {(channels, target_num_samples)}"
                )

            segments.append(segment)
            segment_lengths.append(segment_valid)

        segment_audio = torch.stack(segments, dim=0)
        segment_lengths_tensor = torch.tensor(segment_lengths, device=audio.device, dtype=torch.long)
        return segment_audio, segment_lengths_tensor

    def _forward_semantic_encoder_step(
        self,
        audio: torch.Tensor,
        lengths: torch.Tensor | None,
    ) -> dict[str, Any]:
        if self.semantic_head_name not in self.model.auxiliary_heads:
            available = ", ".join(sorted(self.model.auxiliary_heads.keys()))
            raise KeyError(
                "Configured semantic head not found in model auxiliary heads: "
                f"'{self.semantic_head_name}'. Available: [{available}]"
            )

        z, encoder_info = self.model.encoder(audio, lengths=lengths)
        semantic_head = self.model.auxiliary_heads[self.semantic_head_name]
        prediction, head_info = semantic_head(z, lengths=lengths)
        return {
            # Keep LossCollection contract satisfied while avoiding decoder/quantizer.
            "audio_hat": audio,
            "z": z,
            "aux_outputs": {
                self.semantic_head_name: {
                    "prediction": prediction,
                    "info": head_info,
                }
            },
            "info": {
                "encoder": encoder_info,
            },
        }

    def _compute_discriminator_total_loss(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.discriminator_losses is None:
            raise RuntimeError("discriminator_losses is not configured.")

        disc_total, disc_logs = self.discriminator_losses(
            outputs=outputs,
            batch=batch,
            step_info=self._build_loss_step_info(),
        )
        logs = {
            **{f"disc/{k}": v for k, v in disc_logs.items()},
            "loss/discriminator_total": disc_total.detach(),
        }
        return disc_total, logs

    def _forward_model(
        self,
        audio: torch.Tensor,
        lengths: torch.Tensor | None,
    ) -> dict[str, Any]:
        try:
            return self.model(
                audio,
                lengths=lengths,
                compute_quantizer_losses=self._compute_quantizer_losses,
            )
        except TypeError as exc:
            if "compute_quantizer_losses" not in str(exc):
                raise
            return self.model(audio, lengths=lengths)

    def _run_validation_pass(
        self,
        batch: dict[str, Any],
        *,
        prefix: str,
        prog_bar: bool,
    ) -> torch.Tensor:
        audio, lengths = self._validate_audio_batch(batch)
        outputs = self._forward_model(audio, lengths)
        total, logs = self._compute_reconstruction_total_loss(outputs=outputs, batch=batch)

        batch_size = int(audio.shape[0])
        self._log_metric(
            f"{prefix}/loss",
            total,
            prog_bar=prog_bar,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        for key, value in logs.items():
            self._log_metric(
                f"{prefix}/{key}",
                value,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        return total

    def _shared_step(self, batch: dict[str, Any], stage: str) -> torch.Tensor:
        if stage != "train":
            return self._run_validation_pass(batch, prefix="val_epoch", prog_bar=True)

        audio, lengths = self._validate_audio_batch(batch)
        outputs = self._forward_model(audio, lengths)
        total, logs = self._compute_reconstruction_total_loss(outputs=outputs, batch=batch)

        self._log_metric("train_step/loss", total, prog_bar=True, on_step=True, on_epoch=False, batch_size=audio.shape[0])
        self._log_metric("train_epoch/loss", total, prog_bar=False, on_step=False, on_epoch=True, batch_size=audio.shape[0])
        for key, value in logs.items():
            self._log_metric(
                f"train_step/{key}",
                value,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=audio.shape[0],
            )
            self._log_metric(
                f"train_epoch/{key}",
                value,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                batch_size=audio.shape[0],
            )
        return total

    def _validate_audio_batch(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
        if "audio" not in batch:
            raise KeyError("Batch must include key 'audio'.")

        audio = batch["audio"]
        if not isinstance(audio, torch.Tensor):
            raise TypeError("batch['audio'] must be a torch.Tensor.")
        if audio.ndim != 3:
            raise ValueError(
                "batch['audio'] must have shape [B, C, T]. "
                f"Got {tuple(audio.shape)}"
            )
        if audio.shape[1] <= 0:
            raise ValueError("batch['audio'] channel dimension must be > 0.")

        lengths = batch.get("lengths")
        if lengths is not None and not isinstance(lengths, torch.Tensor):
            raise TypeError("batch['lengths'] must be a torch.Tensor when provided.")

        return audio, lengths

    def _build_discriminator_outputs_for_d(
        self,
        audio: torch.Tensor,
        outputs: dict[str, Any],
    ) -> dict[str, Any]:
        fake_disc_outputs_d = self.discriminator(outputs["audio_hat"].detach())
        real_disc_outputs_d = self.discriminator(audio)
        return {
            "fake_disc_outputs": fake_disc_outputs_d,
            "real_disc_outputs": real_disc_outputs_d,
            "audio_hat": outputs["audio_hat"],
        }

    def _build_discriminator_outputs_for_g(
        self,
        audio: torch.Tensor,
        outputs: dict[str, Any],
    ) -> dict[str, Any]:
        fake_disc_outputs_g = self.discriminator(outputs["audio_hat"])
        # Real-path discriminator features are used as detached feature-matching
        # targets, so we can skip autograd graph construction here.
        with torch.no_grad():
            real_disc_outputs_g = self.discriminator(audio)
        return {
            **outputs,
            "fake_disc_outputs": fake_disc_outputs_g,
            "real_disc_outputs": real_disc_outputs_g,
        }

    def _step_discriminator(
        self,
        opt_d: torch.optim.Optimizer,
        outputs_for_d: dict[str, Any],
        batch: dict[str, Any],
        batch_size: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        d_total, d_logs = self._compute_discriminator_total_loss(outputs=outputs_for_d, batch=batch)

        # During adversarial warmup (e.g., start_step > global_step), all
        # discriminator losses may be inactive and return a scalar without a
        # grad graph. In that case, skip backward/step safely.
        if not d_total.requires_grad:
            return d_total, d_logs

        opt_d.zero_grad()
        self.manual_backward(d_total)
        self._log_metric(
            "opt_step/grad_clip_val_discriminator",
            float(self.manual_gradient_clip_val_discriminator),
            prog_bar=False,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )
        self._clip_manual_optimizer_gradients(
            opt_d,
            optimizer_name="discriminator",
            clip_value=self.manual_gradient_clip_val_discriminator,
            batch_size=batch_size,
        )
        opt_d.step()

        return d_total, d_logs

    def _step_generator(
        self,
        opt_g: torch.optim.Optimizer,
        outputs_for_g: dict[str, Any],
        batch: dict[str, Any],
        batch_size: int,
        zero_grad: bool = True,
        include_reconstruction_loss_names: set[str] | None = None,
        include_quantizer_losses: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        g_total, g_logs = self._compute_generator_total_loss(
            outputs=outputs_for_g,
            batch=batch,
            include_reconstruction_loss_names=include_reconstruction_loss_names,
            include_quantizer_losses=include_quantizer_losses,
        )

        if zero_grad:
            opt_g.zero_grad()
        self.manual_backward(g_total)
        self._log_metric(
            "opt_step/grad_clip_val_generator",
            float(self.manual_gradient_clip_val_generator),
            prog_bar=False,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )
        self._clip_manual_optimizer_gradients(
            opt_g,
            optimizer_name="generator",
            clip_value=self.manual_gradient_clip_val_generator,
            batch_size=batch_size,
        )
        opt_g.step()
        self.generator_update_step.add_(1)
        self._generator_update_step_int += 1
        self._update_ema_after_generator_step(batch_size=batch_size)

        return g_total, g_logs

    def _accumulate_semantic_pre_gradients(
        self,
        outputs_for_g: dict[str, Any],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        g_sem_total, g_sem_logs = self._compute_generator_total_loss(
            outputs=outputs_for_g,
            batch=batch,
            include_reconstruction_loss_names=self.semantic_loss_names,
            include_adversarial_losses=False,
            include_quantizer_losses=False,
        )

        if g_sem_total.requires_grad:
            self.manual_backward(g_sem_total)

        return g_sem_total, g_sem_logs

    def _clip_manual_optimizer_gradients(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        optimizer_name: str,
        clip_value: float,
        batch_size: int,
    ) -> None:
        if not self.use_manual_optimization or clip_value <= 0.0:
            return

        raw_optimizer = self._resolve_raw_optimizer(optimizer)
        grad_scale = self._current_grad_scale()
        self._unscale_optimizer_gradients_for_manual_clipping(raw_optimizer)

        params = [
            param
            for param_group in raw_optimizer.param_groups
            for param in param_group["params"]
            if getattr(param, "grad", None) is not None
        ]
        if params:
            if self.manual_gradient_clip_algorithm == "norm":
                pre_clip_norm = torch.nn.utils.clip_grad_norm_(
                    params,
                    max_norm=clip_value,
                ).detach().to(dtype=torch.float32)
                post_clip_norm = torch.where(
                    torch.isfinite(pre_clip_norm),
                    torch.clamp(pre_clip_norm, max=clip_value),
                    pre_clip_norm,
                )
            else:
                pre_clip_norm = self._grad_norm_l2_tensor(params)
                torch.nn.utils.clip_grad_value_(params, clip_value=clip_value)
                post_clip_norm = self._grad_norm_l2_tensor(params)
        else:
            pre_clip_norm = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            post_clip_norm = pre_clip_norm

        if grad_scale is not None:
            self._log_metric(
                f"opt_step/grad_scale_{optimizer_name}",
                grad_scale,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

        self._log_metric(
            f"opt_step/grad_norm_{optimizer_name}_manual_clip_pre_unscaled",
            pre_clip_norm,
            prog_bar=False,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )
        self._log_metric(
            f"opt_step/grad_norm_{optimizer_name}_manual_clip_post_unscaled",
            post_clip_norm,
            prog_bar=False,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )

    def _step_manual_schedulers(self, *, batch_size: int) -> None:
        schedulers = self.lr_schedulers()
        if schedulers is None:
            return

        if not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers]

        for scheduler in schedulers:
            scheduler.step()

        optimizers = self.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        if len(optimizers) >= 1:
            self._log_metric(
                "opt_step/lr_generator",
                float(optimizers[0].param_groups[0]["lr"]),
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )
        if len(optimizers) >= 2:
            self._log_metric(
                "opt_step/lr_discriminator",
                float(optimizers[1].param_groups[0]["lr"]),
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

    def _log_manual_training_outputs(
        self,
        batch_size: int,
        g_total: torch.Tensor,
        d_total: torch.Tensor,
        g_logs: dict[str, torch.Tensor],
        d_logs: dict[str, torch.Tensor],
    ) -> None:
        self._log_metric("train_step/loss", g_total, prog_bar=True, on_step=True, on_epoch=False, batch_size=batch_size)
        self._log_metric("train_epoch/loss", g_total, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        self._log_metric("train_step/loss_generator", g_total, prog_bar=False, on_step=True, on_epoch=False, batch_size=batch_size)
        self._log_metric("train_epoch/loss_generator", g_total, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        self._log_metric("train_step/loss_discriminator", d_total, prog_bar=False, on_step=True, on_epoch=False, batch_size=batch_size)
        self._log_metric("train_epoch/loss_discriminator", d_total, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)

        for key, value in g_logs.items():
            self._log_metric(f"train_step/{key}", value, prog_bar=False, on_step=True, on_epoch=False, batch_size=batch_size)
            self._log_metric(f"train_epoch/{key}", value, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        for key, value in d_logs.items():
            self._log_metric(f"train_step/{key}", value, prog_bar=False, on_step=True, on_epoch=False, batch_size=batch_size)
            self._log_metric(f"train_epoch/{key}", value, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)

    def _manual_training_step(self, batch: dict[str, Any]) -> torch.Tensor:
        if self.discriminator is None:
            raise RuntimeError("Manual optimization path requires discriminator.")

        audio, lengths = self._validate_audio_batch(batch)

        opt_g, opt_d = self.optimizers()
        batch_size = int(audio.shape[0])

        if self.enable_post_training_dual_segment:
            semantic_audio, semantic_lengths = self._extract_subsegment(
                audio,
                lengths,
                target_num_samples=self.semantic_segment_num_samples,
            )
            semantic_batch = dict(batch)
            semantic_batch["audio"] = semantic_audio
            semantic_batch["lengths"] = semantic_lengths

            semantic_outputs = self._forward_semantic_encoder_step(semantic_audio, semantic_lengths)
            opt_g.zero_grad()
            g_sem_total, g_sem_logs = self._accumulate_semantic_pre_gradients(
                outputs_for_g=semantic_outputs,
                batch=semantic_batch,
            )
            self._log_metric(
                "train_step/loss_generator_semantic_pre",
                g_sem_total,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )
            self._log_metric(
                "train_epoch/loss_generator_semantic_pre",
                g_sem_total,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
            for key, value in g_sem_logs.items():
                self._log_metric(
                    f"train_step/semantic_pre/{key}",
                    value,
                    prog_bar=False,
                    on_step=True,
                    on_epoch=False,
                    batch_size=batch_size,
                )
                self._log_metric(
                    f"train_epoch/semantic_pre/{key}",
                    value,
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )

            audio, lengths = self._extract_subsegment(
                audio,
                lengths,
                target_num_samples=self.codec_segment_num_samples,
            )
            batch = dict(batch)
            batch["audio"] = audio
            batch["lengths"] = lengths

        outputs = self._forward_model(audio, lengths)

        set_requires_grad(self.discriminator, True)
        outputs_for_d = self._build_discriminator_outputs_for_d(audio=audio, outputs=outputs)
        d_total, d_logs = self._step_discriminator(
            opt_d=opt_d,
            outputs_for_d=outputs_for_d,
            batch=batch,
            batch_size=batch_size,
        )

        set_requires_grad(self.discriminator, False)
        outputs_for_g = self._build_discriminator_outputs_for_g(audio=audio, outputs=outputs)
        include_reconstruction_loss_names: set[str] | None = None
        include_quantizer_losses: bool | None = None
        if self.enable_post_training_dual_segment:
            # Semantic losses are already applied in the semantic-pre branch.
            # Exclude them from the short codec/GAN branch to avoid double accumulation.
            include_reconstruction_loss_names = set(self.losses.losses.keys()) - self.semantic_loss_names
            include_quantizer_losses = True

        g_total, g_logs = self._step_generator(
            opt_g=opt_g,
            outputs_for_g=outputs_for_g,
            batch=batch,
            batch_size=batch_size,
            zero_grad=not self.enable_post_training_dual_segment,
            include_reconstruction_loss_names=include_reconstruction_loss_names,
            include_quantizer_losses=include_quantizer_losses,
        )
        set_requires_grad(self.discriminator, True)

        self._log_manual_training_outputs(
            batch_size=batch_size,
            g_total=g_total,
            d_total=d_total,
            g_logs=g_logs,
            d_logs=d_logs,
        )
        self._log_metric(
            "opt_step/step_generator",
            self.generator_update_step.to(dtype=torch.float32),
            prog_bar=False,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )
        self._step_manual_schedulers(batch_size=batch_size)

        return g_total

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        del batch_idx
        if self.use_manual_optimization:
            return self._manual_training_step(batch)
        return self._shared_step(batch, stage="train")

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        del outputs, batch_idx
        if self.use_manual_optimization:
            return
        self.generator_update_step.add_(1)
        self._generator_update_step_int += 1
        batch_size: int | None = None
        if isinstance(batch, Mapping) and isinstance(batch.get("audio"), torch.Tensor):
            batch_size = int(batch["audio"].shape[0])
        self._update_ema_after_generator_step(batch_size=batch_size)

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        del batch_idx
        if self.ema is None or not self.ema.is_active or self.ema_eval_mode == "raw":
            return self._run_validation_pass(batch, prefix="val_epoch", prog_bar=True)

        if self.ema_eval_mode == "ema":
            with self.ema.average_parameters(self.model):
                return self._run_validation_pass(batch, prefix="val_epoch", prog_bar=True)

        # eval_mode == "both": log raw weights under val_epoch/* and EMA weights under val_epoch_ema/*
        raw_total = self._run_validation_pass(batch, prefix="val_epoch", prog_bar=True)
        with self.ema.average_parameters(self.model):
            self._run_validation_pass(batch, prefix="val_epoch_ema", prog_bar=False)
        return raw_total

    def _resolve_scheduler_max_steps(self) -> int | None:
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return None
        max_steps = int(getattr(trainer, "max_steps", -1))
        if max_steps > 0:
            return max_steps
        return None

    def _grad_norm_l2_tensor(self, params: list[torch.Tensor]) -> torch.Tensor:
        grads = [param.grad.detach() for param in params if getattr(param, "grad", None) is not None]
        if not grads:
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)
        return torch.nn.utils.get_total_norm(grads, norm_type=2.0).detach().to(dtype=torch.float32)

    def _optimizer_grad_norm_l2(self, optimizer: torch.optim.Optimizer) -> float:
        params = [
            param
            for param_group in optimizer.param_groups
            for param in param_group["params"]
            if getattr(param, "grad", None) is not None
        ]
        norm = self._grad_norm_l2_tensor(params)
        if not bool(torch.isfinite(norm).item()):
            return float("inf")
        return float(norm.item())

    def _optimizer_grad_stats(self, optimizer: torch.optim.Optimizer) -> dict[str, float]:
        total_sq = 0.0
        max_abs = 0.0
        nonfinite_count = 0

        for param_group in optimizer.param_groups:
            for param in param_group["params"]:
                grad = getattr(param, "grad", None)
                if grad is None:
                    continue

                grad_double = grad.detach().double()
                finite_mask = torch.isfinite(grad_double)
                local_nonfinite = int((~finite_mask).sum().item())
                nonfinite_count += local_nonfinite

                if not bool(finite_mask.any()):
                    continue

                finite_grad = grad_double[finite_mask]
                grad_norm = float(torch.linalg.vector_norm(finite_grad).item())
                total_sq += grad_norm * grad_norm
                local_max_abs = float(torch.max(torch.abs(finite_grad)).item())
                if local_max_abs > max_abs:
                    max_abs = local_max_abs

        norm_l2 = float("inf") if nonfinite_count > 0 else float(total_sq ** 0.5)
        return {
            "norm_l2": norm_l2,
            "max_abs": max_abs,
            "nonfinite_count": float(nonfinite_count),
        }

    def _parameter_grad_norm_l2_by_prefix(self, prefix: str) -> float | None:
        total_sq = 0.0
        matched = False
        for name, param in self.model.named_parameters():
            if not name.startswith(prefix):
                continue
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            matched = True
            grad_detached = grad.detach()
            if not torch.isfinite(grad_detached).all():
                return float("inf")
            grad_norm = float(torch.linalg.vector_norm(grad_detached.double()).item())
            total_sq += grad_norm * grad_norm
        if not matched:
            return None
        return float(total_sq ** 0.5)

    def _log_gradient_diagnostics(self) -> None:
        if not self.gradient_diagnostic_prefixes:
            return
        if self.gradient_diagnostic_log_every_n_steps <= 0:
            return
        if int(self.global_step) % self.gradient_diagnostic_log_every_n_steps != 0:
            return

        for metric_name, prefix in self.gradient_diagnostic_prefixes.items():
            grad_norm = self._parameter_grad_norm_l2_by_prefix(prefix)
            if grad_norm is None:
                continue
            self._log_metric(
                f"opt_step/grad_norm_diag/{metric_name}",
                grad_norm,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
            )

    def _resolve_raw_optimizer(self, optimizer: Any) -> torch.optim.Optimizer:
        if isinstance(optimizer, torch.optim.Optimizer):
            return optimizer

        candidate = getattr(optimizer, "optimizer", None)
        if isinstance(candidate, torch.optim.Optimizer):
            return candidate

        raise TypeError(f"Unsupported optimizer type for manual clipping: {type(optimizer)!r}")

    def _current_grad_scale(self) -> float | None:
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return None

        precision_plugin = getattr(trainer, "precision_plugin", None)
        if precision_plugin is None:
            return None

        scaler = getattr(precision_plugin, "scaler", None)
        if scaler is None:
            return None

        get_scale = getattr(scaler, "get_scale", None)
        if get_scale is None:
            return None

        try:
            scale = float(get_scale())
        except (TypeError, ValueError):
            return None

        if scale <= 0.0:
            return None
        return scale

    def _unscale_optimizer_gradients_for_manual_clipping(self, optimizer: torch.optim.Optimizer) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return

        precision_plugin = getattr(trainer, "precision_plugin", None)
        if precision_plugin is None:
            return

        scaler = getattr(precision_plugin, "scaler", None)
        if scaler is None:
            return

        try:
            scaler.unscale_(optimizer)
        except RuntimeError as exc:
            # GradScaler may report that unscale_ was already called for this
            # optimizer in the current step; this is safe to ignore.
            if "unscale_() has already been called" not in str(exc):
                raise

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        if self.use_manual_optimization:
            return

        raw_optimizer = self._resolve_raw_optimizer(optimizer)
        self._unscale_optimizer_gradients_for_manual_clipping(raw_optimizer)
        pre_clip_stats = self._optimizer_grad_stats(raw_optimizer)

        self._log_metric(
            "opt_step/grad_norm_pre_clip",
            pre_clip_stats["norm_l2"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_max_abs_pre_clip",
            pre_clip_stats["max_abs"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_nonfinite_count_pre_clip",
            pre_clip_stats["nonfinite_count"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )

        self.clip_gradients(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

        post_clip_stats = self._optimizer_grad_stats(raw_optimizer)
        self._auto_grad_stats_after_clip = post_clip_stats

        self._log_metric(
            "opt_step/grad_norm_post_clip",
            post_clip_stats["norm_l2"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_max_abs_post_clip",
            post_clip_stats["max_abs"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_nonfinite_count_post_clip",
            post_clip_stats["nonfinite_count"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_max_abs",
            post_clip_stats["max_abs"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )
        self._log_metric(
            "opt_step/grad_nonfinite_count",
            post_clip_stats["nonfinite_count"],
            prog_bar=False,
            on_step=True,
            on_epoch=False,
        )

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.use_manual_optimization:
            return

        raw_optimizer = self._resolve_raw_optimizer(optimizer)
        if self._auto_grad_stats_after_clip is None:
            grad_stats = self._optimizer_grad_stats(raw_optimizer)
        else:
            grad_stats = self._auto_grad_stats_after_clip
        self._auto_grad_stats_after_clip = None

        grad_norm = grad_stats["norm_l2"]
        self._log_metric("opt_step/grad_norm", grad_norm, prog_bar=False, on_step=True, on_epoch=False)
        self._log_gradient_diagnostics()

        if self.discriminator is None:
            self._log_metric("opt_step/grad_norm_generator", grad_norm, prog_bar=False, on_step=True, on_epoch=False)
            return

        discriminator_param_ids = {id(param) for param in self.discriminator.parameters()}
        optimizer_param_ids = {
            id(param)
            for param_group in raw_optimizer.param_groups
            for param in param_group["params"]
        }
        if bool(discriminator_param_ids & optimizer_param_ids):
            self._log_metric("opt_step/grad_norm_discriminator", grad_norm, prog_bar=False, on_step=True, on_epoch=False)
        else:
            self._log_metric("opt_step/grad_norm_generator", grad_norm, prog_bar=False, on_step=True, on_epoch=False)

    def configure_optimizers(self) -> Any:
        generator_optimizer = build_optimizer(self.model, self.optimizer_cfg)
        max_steps = self._resolve_scheduler_max_steps()
        generator_scheduler = build_scheduler(
            generator_optimizer,
            self.scheduler_cfg,
            max_steps=max_steps,
        )

        if not self.use_manual_optimization:
            if generator_scheduler is None:
                return generator_optimizer
            return {
                "optimizer": generator_optimizer,
                "lr_scheduler": {
                    "scheduler": generator_scheduler,
                    "interval": "step",
                    "frequency": 1,
                    "name": "lr/generator",
                },
            }

        if self.discriminator is None:
            raise RuntimeError("Discriminator missing for manual optimization setup.")
        discriminator_optimizer = build_optimizer(self.discriminator, self.discriminator_optimizer_cfg)
        discriminator_scheduler = build_scheduler(
            discriminator_optimizer,
            self.discriminator_scheduler_cfg,
            max_steps=max_steps,
        )

        if generator_scheduler is None and discriminator_scheduler is None:
            return [generator_optimizer, discriminator_optimizer]

        schedulers: list[dict[str, Any]] = []
        if generator_scheduler is not None:
            schedulers.append(
                {
                    "scheduler": generator_scheduler,
                    "interval": "step",
                    "frequency": 1,
                    "name": "lr/generator",
                }
            )
        if discriminator_scheduler is not None:
            schedulers.append(
                {
                    "scheduler": discriminator_scheduler,
                    "interval": "step",
                    "frequency": 1,
                    "name": "lr/discriminator",
                }
            )

        return [generator_optimizer, discriminator_optimizer], schedulers
