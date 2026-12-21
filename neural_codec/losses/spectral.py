"""Spectral-domain reconstruction losses."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchaudio import transforms as ta_transforms

from neural_codec.models.registry import register_loss

from .base import BaseLoss
from .sa2_local_reference import MultiResolutionSTFTLoss as SA2MultiResolutionSTFTLoss
from .sa2_local_reference import SumAndDifference


class _STFTMagnitude(torch.nn.Module):
    """Compute magnitude STFT for channel-explicit waveform batches [B, C, T]."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        if n_fft <= 0 or hop_length <= 0 or win_length <= 0:
            raise ValueError("n_fft, hop_length, and win_length must be positive.")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer(
            "window",
            torch.hann_window(self.win_length, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim != 3:
            raise ValueError("audio must have shape [B, C, T].")

        batch_size, channels, num_samples = audio.shape
        if channels <= 0:
            raise ValueError("audio channel dimension must be > 0.")

        original_dtype = audio.dtype

        # cuFFT/STFT does not support bf16 well, so use fp32 for STFT
        waveform = audio.reshape(batch_size * channels, num_samples).float()
        window = (
            self.window
            if (self.window.device == waveform.device and self.window.dtype == torch.float32)
            else self.window.to(device=waveform.device, dtype=torch.float32)
        )

        # Optional but recommended if using autocast/mixed precision
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            stft = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=window,
                center=True,
                return_complex=True,
            )

            magnitude = stft.abs().clamp_min(1e-7)

        magnitude = magnitude.reshape(
            batch_size,
            channels,
            magnitude.shape[-2],
            magnitude.shape[-1],
        )

        # Option 1: keep fp32 for numerical stability
        # return magnitude

        # Option 2: if the rest of your model expects bf16, use:
        return magnitude.to(original_dtype)


@register_loss("multi_scale_stft")
@register_loss("multi_resolution_stft")
class MultiScaleSTFTLoss(BaseLoss):
    """DAC-style multi-scale STFT loss in pure PyTorch.

    Objective per scale:
    - log-weighted L1 between log10(powered magnitude)
    - mag-weighted L1 between raw magnitude
    """

    def __init__(
        self,
        window_lengths: list[int] | None = None,
        hop_lengths: list[int] | None = None,
        n_ffts: list[int] | None = None,
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
    ) -> None:
        super().__init__()

        if window_lengths is None:
            window_lengths = [2048, 512]
        if len(window_lengths) == 0:
            raise ValueError("At least one STFT resolution must be provided.")

        if hop_lengths is None:
            hop_lengths = [w // 4 for w in window_lengths]
        if n_ffts is None:
            n_ffts = list(window_lengths)
        if not (len(window_lengths) == len(hop_lengths) == len(n_ffts)):
            raise ValueError("window_lengths, hop_lengths, and n_ffts must have the same length.")

        self.transforms = torch.nn.ModuleList(
            [
                _STFTMagnitude(n_fft=n_fft, hop_length=hop, win_length=win)
                for n_fft, hop, win in zip(n_ffts, hop_lengths, window_lengths)
            ]
        )
        self.clamp_eps = clamp_eps
        self.mag_weight = mag_weight
        self.log_weight = log_weight
        self.pow = pow
        self.loss_fn = nn.L1Loss()

    def _compute_stft_terms(
        self,
        audio_hat: torch.Tensor,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total = audio_hat.new_tensor(0.0)
        log_accum = audio_hat.new_tensor(0.0)
        mag_accum = audio_hat.new_tensor(0.0)

        for transform in self.transforms:
            spec_hat = transform(audio_hat)
            spec = transform(audio)

            log_term = self.loss_fn(
                spec_hat.clamp_min(self.clamp_eps).pow(self.pow).log10(),
                spec.clamp_min(self.clamp_eps).pow(self.pow).log10(),
            )
            mag_term = self.loss_fn(spec_hat, spec)

            total = total + self.log_weight * log_term + self.mag_weight * mag_term
            log_accum = log_accum + log_term
            mag_accum = mag_accum + mag_term

        return total, log_accum, mag_accum

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        if "audio_hat" not in outputs:
            raise KeyError("outputs must include 'audio_hat'.")
        if "audio" not in batch:
            raise KeyError("batch must include 'audio'.")

        audio_hat = outputs["audio_hat"]
        audio = batch["audio"]
        if not isinstance(audio_hat, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise TypeError("'audio_hat' and 'audio' must both be torch.Tensor values.")

        total, log_accum, mag_accum = self._compute_stft_terms(audio_hat=audio_hat, audio=audio)

        logs = {
            "stft_log_magnitude": log_accum.detach(),
            "stft_magnitude": mag_accum.detach(),
            "stft_total": total.detach(),
        }
        return total, logs


def _summarize_component_terms(terms: list[Any], reference: torch.Tensor) -> torch.Tensor:
    if not terms:
        return reference.new_tensor(0.0)

    reduced_terms: list[torch.Tensor] = []
    for term in terms:
        if isinstance(term, torch.Tensor):
            reduced_terms.append(term.mean())
        else:
            reduced_terms.append(reference.new_tensor(float(term)))

    return torch.stack(reduced_terms).mean()


@register_loss("mel_spectrogram")
class MelSpectrogramLoss(BaseLoss):
    """DAC-style mel spectrogram loss in pure PyTorch."""

    def __init__(
        self,
        sample_rate: int,
        n_mels: list[int] | None = None,
        window_lengths: list[int] | None = None,
        hop_lengths: list[int] | None = None,
        n_ffts: list[int] | None = None,
        mel_fmin: list[float] | None = None,
        mel_fmax: list[float | None] | None = None,
        mel_norm: str | None = "slaney",
        mel_scale: str = "slaney",
        mel_spectrogram_power: float = 1.0,
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
    ) -> None:
        super().__init__()

        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if n_mels is None:
            n_mels = [150, 80]
        if window_lengths is None:
            window_lengths = [2048, 512]
        if hop_lengths is None:
            hop_lengths = [w // 4 for w in window_lengths]
        if n_ffts is None:
            n_ffts = list(window_lengths)
        if mel_fmin is None:
            mel_fmin = [0.0 for _ in n_mels]
        if mel_fmax is None:
            mel_fmax = [None for _ in n_mels]
        if mel_norm not in {None, "slaney"}:
            raise ValueError("mel_norm must be None or 'slaney'.")
        if mel_scale not in {"htk", "slaney"}:
            raise ValueError("mel_scale must be 'htk' or 'slaney'.")
        if mel_spectrogram_power <= 0.0:
            raise ValueError("mel_spectrogram_power must be positive.")

        n_scales = len(n_mels)
        if not (
            len(window_lengths) == len(hop_lengths) == len(n_ffts) == len(mel_fmin) == len(mel_fmax) == n_scales
        ):
            raise ValueError("n_mels, window_lengths, hop_lengths, n_ffts, mel_fmin, mel_fmax must have same length.")

        self.sample_rate = sample_rate
        self.transforms = torch.nn.ModuleList(
            [
                ta_transforms.MelSpectrogram(
                    sample_rate=int(sample_rate),
                    n_fft=int(n_fft),
                    win_length=int(win),
                    hop_length=int(hop),
                    f_min=float(fmin),
                    f_max=(sample_rate / 2.0) if fmax is None else float(fmax),
                    n_mels=int(n_mel),
                    center=True,
                    power=mel_spectrogram_power,
                    norm=mel_norm,
                    mel_scale=mel_scale,
                )
                for n_mel, n_fft, hop, win, fmin, fmax in zip(
                    n_mels,
                    n_ffts,
                    hop_lengths,
                    window_lengths,
                    mel_fmin,
                    mel_fmax,
                )
            ]
        )
        self.clamp_eps = clamp_eps
        self.mag_weight = mag_weight
        self.log_weight = log_weight
        self.pow = pow
        self.loss_fn = nn.L1Loss()

    def _compute_mel_terms(
        self,
        audio_hat: torch.Tensor,
        audio: torch.Tensor,
        *,
        compute_diagnostic_terms: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        device_type = audio.device.type
        use_log_grad = self.log_weight != 0.0
        use_mag_grad = self.mag_weight != 0.0
        compute_log_diag = (not use_log_grad) and compute_diagnostic_terms
        compute_mag_diag = (not use_mag_grad) and compute_diagnostic_terms

        with torch.amp.autocast(device_type=device_type, enabled=False):
            audio_hat_fp32 = audio_hat.float()
            audio_fp32 = audio.float()

            total = audio_hat_fp32.new_tensor(0.0)
            log_accum: torch.Tensor | None = (
                audio_hat_fp32.new_tensor(0.0) if (use_log_grad or compute_log_diag) else None
            )
            mag_accum: torch.Tensor | None = (
                audio_hat_fp32.new_tensor(0.0) if (use_mag_grad or compute_mag_diag) else None
            )

            for transform in self.transforms:
                window = transform.spectrogram.window
                if window.device != audio_fp32.device or window.dtype != torch.float32:
                    transform.to(device=audio_fp32.device, dtype=torch.float32)

                mel_hat = transform(audio_hat_fp32)
                with torch.no_grad():
                    mel = transform(audio_fp32)

                if use_log_grad:
                    mel_hat_clamped = mel_hat.clamp_min(self.clamp_eps)
                    mel_clamped = mel.clamp_min(self.clamp_eps)
                    if self.pow != 1.0:
                        mel_hat_clamped = mel_hat_clamped.pow(self.pow)
                        mel_clamped = mel_clamped.pow(self.pow)
                    log_term = self.loss_fn(mel_hat_clamped.log10(), mel_clamped.log10())
                    total = total + self.log_weight * log_term
                    log_accum = log_accum + log_term.detach()
                elif compute_log_diag:
                    with torch.no_grad():
                        mel_hat_clamped = mel_hat.detach().clamp_min(self.clamp_eps)
                        mel_clamped = mel.clamp_min(self.clamp_eps)
                        if self.pow != 1.0:
                            mel_hat_clamped = mel_hat_clamped.pow(self.pow)
                            mel_clamped = mel_clamped.pow(self.pow)
                        log_accum = log_accum + self.loss_fn(mel_hat_clamped.log10(), mel_clamped.log10())

                if use_mag_grad:
                    mag_term = self.loss_fn(mel_hat, mel)
                    total = total + self.mag_weight * mag_term
                    mag_accum = mag_accum + mag_term.detach()
                elif compute_mag_diag:
                    with torch.no_grad():
                        mag_accum = mag_accum + self.loss_fn(mel_hat.detach(), mel)

        return total, log_accum, mag_accum

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "audio_hat" not in outputs:
            raise KeyError("outputs must include 'audio_hat'.")
        if "audio" not in batch:
            raise KeyError("batch must include 'audio'.")

        audio_hat = outputs["audio_hat"]
        audio = batch["audio"]
        if not isinstance(audio_hat, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise TypeError("'audio_hat' and 'audio' must both be torch.Tensor values.")
        if audio_hat.shape != audio.shape:
            raise ValueError(
                "audio_hat and audio must have the same shape. "
                f"Got audio_hat={tuple(audio_hat.shape)} audio={tuple(audio.shape)}"
            )
        if audio_hat.ndim != 3:
            raise ValueError("audio_hat and audio must have shape [B, C, T].")
        if audio_hat.shape[1] <= 0:
            raise ValueError("audio_hat and audio channel dimension must be > 0.")

        compute_diagnostic = bool((step_info or {}).get("compute_diagnostic_losses", True))
        total, log_accum, mag_accum = self._compute_mel_terms(
            audio_hat=audio_hat,
            audio=audio,
            compute_diagnostic_terms=compute_diagnostic,
        )

        logs: dict[str, torch.Tensor] = {"mel_total": total.detach()}
        if log_accum is not None:
            logs["mel_log_magnitude"] = log_accum.detach()
        if mag_accum is not None:
            logs["mel_magnitude"] = mag_accum.detach()
        return total, logs


@register_loss("mel_spectrogram_stereo_lr_ms")
@register_loss("mel_spectrogram_lr_ms")
class StereoLRMSMelSpectrogramLoss(MelSpectrogramLoss):
    """Stereo mel loss with optional L/R and Mid/Side branches.

    This loss is intentionally opt-in and stereo-only. Existing mono/stereo
    pipelines remain unchanged unless this type is selected in config.
    """

    def __init__(
        self,
        sample_rate: int,
        n_mels: list[int] | None = None,
        window_lengths: list[int] | None = None,
        hop_lengths: list[int] | None = None,
        n_ffts: list[int] | None = None,
        mel_fmin: list[float] | None = None,
        mel_fmax: list[float | None] | None = None,
        mel_norm: str | None = "slaney",
        mel_scale: str = "slaney",
        mel_spectrogram_power: float = 1.0,
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
        include_lr: bool = True,
        include_mid_side: bool = True,
        lr_weight: float = 1.0,
        mid_side_weight: float = 1.0,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            n_mels=n_mels,
            window_lengths=window_lengths,
            hop_lengths=hop_lengths,
            n_ffts=n_ffts,
            mel_fmin=mel_fmin,
            mel_fmax=mel_fmax,
            mel_norm=mel_norm,
            mel_scale=mel_scale,
            mel_spectrogram_power=mel_spectrogram_power,
            clamp_eps=clamp_eps,
            mag_weight=mag_weight,
            log_weight=log_weight,
            pow=pow,
        )

        self.include_lr = bool(include_lr)
        self.include_mid_side = bool(include_mid_side)
        self.lr_weight = float(lr_weight)
        self.mid_side_weight = float(mid_side_weight)

        if not self.include_lr and not self.include_mid_side:
            raise ValueError("At least one branch must be enabled: include_lr or include_mid_side.")
        if self.lr_weight < 0.0 or self.mid_side_weight < 0.0:
            raise ValueError("lr_weight and mid_side_weight must be >= 0.")

    @staticmethod
    def _to_mid_side(audio: torch.Tensor) -> torch.Tensor:
        left = audio[:, 0:1, :]
        right = audio[:, 1:2, :]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        return torch.cat([mid, side], dim=1)

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "audio_hat" not in outputs:
            raise KeyError("outputs must include 'audio_hat'.")
        if "audio" not in batch:
            raise KeyError("batch must include 'audio'.")

        audio_hat = outputs["audio_hat"]
        audio = batch["audio"]
        if not isinstance(audio_hat, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise TypeError("'audio_hat' and 'audio' must both be torch.Tensor values.")
        if audio_hat.shape != audio.shape:
            raise ValueError(
                "audio_hat and audio must have the same shape. "
                f"Got audio_hat={tuple(audio_hat.shape)} audio={tuple(audio.shape)}"
            )
        if audio_hat.ndim != 3:
            raise ValueError("audio_hat and audio must have shape [B, C, T].")
        if audio_hat.shape[1] != 2:
            raise ValueError("Stereo LR/MS mel loss requires exactly 2 channels (L/R).")

        compute_diagnostic = bool((step_info or {}).get("compute_diagnostic_losses", True))

        total = audio_hat.new_tensor(0.0, dtype=torch.float32)
        lr_total = audio_hat.new_tensor(0.0, dtype=torch.float32)
        lr_log: torch.Tensor | None = None
        lr_mag: torch.Tensor | None = None
        ms_total = audio_hat.new_tensor(0.0, dtype=torch.float32)
        ms_log: torch.Tensor | None = None
        ms_mag: torch.Tensor | None = None

        if self.include_lr:
            lr_total, lr_log, lr_mag = self._compute_mel_terms(
                audio_hat=audio_hat,
                audio=audio,
                compute_diagnostic_terms=compute_diagnostic,
            )
            total = total + self.lr_weight * lr_total

        if self.include_mid_side:
            audio_hat_ms = self._to_mid_side(audio_hat)
            audio_ms = self._to_mid_side(audio)
            ms_total, ms_log, ms_mag = self._compute_mel_terms(
                audio_hat=audio_hat_ms,
                audio=audio_ms,
                compute_diagnostic_terms=compute_diagnostic,
            )
            total = total + self.mid_side_weight * ms_total

        logs: dict[str, torch.Tensor] = {
            "mel_lr_total": lr_total.detach(),
            "mel_ms_total": ms_total.detach(),
            "mel_total": total.detach(),
        }
        if lr_log is not None:
            logs["mel_lr_log_magnitude"] = lr_log.detach()
        if lr_mag is not None:
            logs["mel_lr_magnitude"] = lr_mag.detach()
        if ms_log is not None:
            logs["mel_ms_log_magnitude"] = ms_log.detach()
        if ms_mag is not None:
            logs["mel_ms_magnitude"] = ms_mag.detach()
        return total, logs


@register_loss("multi_scale_stft_stereo_lr_sum_diff")
class StereoLRSumDiffMultiScaleSTFTLoss(MultiScaleSTFTLoss):
    """Stereo STFT loss with optional L/R and Sum/Diff branches.

    This loss is parity-oriented to the local vendored SA2 reference behavior.
    Existing DAC-style ``multi_scale_stft`` / ``multi_resolution_stft``
    behavior is unchanged.
    """

    def __init__(
        self,
        window_lengths: list[int] | None = None,
        hop_lengths: list[int] | None = None,
        n_ffts: list[int] | None = None,
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
        include_lr: bool = True,
        include_sum_diff: bool = True,
        lr_weight: float = 1.0,
        sum_diff_weight: float = 1.0,
        sum_weight: float = 1.0,
        diff_weight: float = 1.0,
        sample_rate: int | None = None,
        window: str = "hann_window",
        w_sc: float = 1.0,
        w_log_mag: float = 1.0,
        w_lin_mag: float = 0.0,
        w_phs: float = 0.0,
        w_cep: float = 0.0,
        perceptual_weighting: bool = False,
        weighting_type: str = "aw",
        scale_invariance: bool = False,
    ) -> None:
        super().__init__(
            window_lengths=window_lengths,
            hop_lengths=hop_lengths,
            n_ffts=n_ffts,
            clamp_eps=clamp_eps,
            mag_weight=mag_weight,
            log_weight=log_weight,
            pow=pow,
        )

        self.include_lr = bool(include_lr)
        self.include_sum_diff = bool(include_sum_diff)
        self.lr_weight = float(lr_weight)
        self.sum_diff_weight = float(sum_diff_weight)
        self.sum_weight = float(sum_weight)
        self.diff_weight = float(diff_weight)

        if not self.include_lr and not self.include_sum_diff:
            raise ValueError("At least one branch must be enabled: include_lr or include_sum_diff.")
        if any(w < 0.0 for w in (self.lr_weight, self.sum_diff_weight, self.sum_weight, self.diff_weight)):
            raise ValueError("lr_weight, sum_diff_weight, sum_weight, and diff_weight must be >= 0.")

        self._sa2_mrstft = SA2MultiResolutionSTFTLoss(
            fft_sizes=list(n_ffts if n_ffts is not None else (window_lengths if window_lengths is not None else [2048, 512])),
            hop_sizes=list(hop_lengths if hop_lengths is not None else [w // 4 for w in (window_lengths or [2048, 512])]),
            win_lengths=list(window_lengths if window_lengths is not None else [2048, 512]),
            window=window,
            w_sc=float(w_sc),
            w_log_mag=float(w_log_mag),
            w_lin_mag=float(w_lin_mag),
            w_phs=float(w_phs),
            sample_rate=None if sample_rate is None else float(sample_rate),
            perceptual_weighting=bool(perceptual_weighting),
            weighting_type=weighting_type,
            scale_invariance=bool(scale_invariance),
            w_cep=float(w_cep),
            output="full",
        )
        self._sum_diff = SumAndDifference()

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        if "audio_hat" not in outputs:
            raise KeyError("outputs must include 'audio_hat'.")
        if "audio" not in batch:
            raise KeyError("batch must include 'audio'.")

        audio_hat = outputs["audio_hat"]
        audio = batch["audio"]
        if not isinstance(audio_hat, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise TypeError("'audio_hat' and 'audio' must both be torch.Tensor values.")
        if audio_hat.shape != audio.shape:
            raise ValueError(
                "audio_hat and audio must have the same shape. "
                f"Got audio_hat={tuple(audio_hat.shape)} audio={tuple(audio.shape)}"
            )
        if audio_hat.ndim != 3:
            raise ValueError("audio_hat and audio must have shape [B, C, T].")
        if audio_hat.shape[1] != 2:
            raise ValueError("Stereo LR+SumDiff STFT loss requires exactly 2 channels (L/R).")

        total = audio_hat.new_tensor(0.0)
        lr_total = audio_hat.new_tensor(0.0)
        lr_log = audio_hat.new_tensor(0.0)
        lr_mag = audio_hat.new_tensor(0.0)
        sum_total = audio_hat.new_tensor(0.0)
        sum_log = audio_hat.new_tensor(0.0)
        sum_mag = audio_hat.new_tensor(0.0)
        diff_total = audio_hat.new_tensor(0.0)
        diff_log = audio_hat.new_tensor(0.0)
        diff_mag = audio_hat.new_tensor(0.0)
        sum_diff_total = audio_hat.new_tensor(0.0)
        sum_diff_log = audio_hat.new_tensor(0.0)
        sum_diff_mag = audio_hat.new_tensor(0.0)

        if self.include_lr:
            lr_total, lr_sc_terms, lr_log_terms, _, _ = self._sa2_mrstft(audio_hat, audio)
            lr_log = _summarize_component_terms(lr_log_terms, reference=audio_hat)
            lr_mag = _summarize_component_terms(lr_sc_terms, reference=audio_hat)
            total = total + self.lr_weight * lr_total

        if self.include_sum_diff:
            audio_hat_sum, audio_hat_diff = self._sum_diff(audio_hat)
            audio_sum, audio_diff = self._sum_diff(audio)

            sum_total, sum_sc_terms, sum_log_terms, _, _ = self._sa2_mrstft(audio_hat_sum, audio_sum)
            diff_total, diff_sc_terms, diff_log_terms, _, _ = self._sa2_mrstft(audio_hat_diff, audio_diff)

            sum_log = _summarize_component_terms(sum_log_terms, reference=audio_hat)
            sum_mag = _summarize_component_terms(sum_sc_terms, reference=audio_hat)
            diff_log = _summarize_component_terms(diff_log_terms, reference=audio_hat)
            diff_mag = _summarize_component_terms(diff_sc_terms, reference=audio_hat)

            sum_diff_log = 0.5 * (self.sum_weight * sum_log + self.diff_weight * diff_log)
            sum_diff_mag = 0.5 * (self.sum_weight * sum_mag + self.diff_weight * diff_mag)
            sum_diff_total = 0.5 * (self.sum_weight * sum_total + self.diff_weight * diff_total)
            total = total + self.sum_diff_weight * sum_diff_total

        logs = {
            "stft_lr_log_magnitude": lr_log.detach(),
            "stft_lr_magnitude": lr_mag.detach(),
            "stft_lr_total": lr_total.detach(),
            "stft_sum_log_magnitude": sum_log.detach(),
            "stft_sum_magnitude": sum_mag.detach(),
            "stft_sum_total": sum_total.detach(),
            "stft_diff_log_magnitude": diff_log.detach(),
            "stft_diff_magnitude": diff_mag.detach(),
            "stft_diff_total": diff_total.detach(),
            "stft_sum_diff_log_magnitude": sum_diff_log.detach(),
            "stft_sum_diff_magnitude": sum_diff_mag.detach(),
            "stft_sum_diff_total": sum_diff_total.detach(),
            "stft_total": total.detach(),
        }
        return total, logs


class MultiResolutionSTFTLoss(MultiScaleSTFTLoss):
    """Backward-compatible alias for existing API usage."""


__all__ = [
    "MelSpectrogramLoss",
    "StereoLRSumDiffMultiScaleSTFTLoss",
    "StereoLRMSMelSpectrogramLoss",
    "MultiScaleSTFTLoss",
    "MultiResolutionSTFTLoss",
]
