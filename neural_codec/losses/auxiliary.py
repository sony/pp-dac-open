"""Auxiliary prediction losses for optional head supervision."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torchaudio import transforms as ta_transforms

from neural_codec.models.registry import register_loss

from .base import BaseLoss


def _get_head_prediction(outputs: dict[str, Any], head_name: str) -> torch.Tensor:
    aux_outputs = outputs.get("aux_outputs")
    if not isinstance(aux_outputs, dict):
        raise KeyError("outputs must include mapping key 'aux_outputs' for auxiliary losses.")

    head_outputs = aux_outputs.get(head_name)
    if not isinstance(head_outputs, dict):
        raise KeyError(f"outputs['aux_outputs'] missing configured head '{head_name}'.")

    prediction = head_outputs.get("prediction")
    if not isinstance(prediction, torch.Tensor):
        raise TypeError(
            f"outputs['aux_outputs']['{head_name}']['prediction'] must be a torch.Tensor."
        )
    return prediction


@register_loss("aux_head_mel_l1")
class AuxiliaryHeadMelL1Loss(BaseLoss):
    """L1 loss between predicted mel frames and mel targets computed from audio."""

    def __init__(
        self,
        head_name: str,
        sample_rate: int,
        n_mels: int = 80,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
        f_min: float = 0.0,
        f_max: float | None = None,
        mel_scale: str = "slaney",
        mel_norm: str | None = "slaney",
        center: bool = True,
        use_log_mel: bool = True,
        log_eps: float = 1e-5,
        channel_reduce: str = "mean",
        target_representation: str = "channels",
    ) -> None:
        super().__init__()
        if not head_name:
            raise ValueError("head_name must be a non-empty string.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0.")
        if n_mels <= 0:
            raise ValueError("n_mels must be > 0.")
        if n_fft <= 0 or hop_length <= 0 or win_length <= 0:
            raise ValueError("n_fft, hop_length, and win_length must be > 0.")
        if channel_reduce not in {"mean", "first"}:
            raise ValueError("channel_reduce must be one of {'mean', 'first'}.")
        if target_representation not in {"channels", "mid_side"}:
            raise ValueError("target_representation must be one of {'channels', 'mid_side'}.")

        self.head_name = head_name
        self.use_log_mel = bool(use_log_mel)
        self.log_eps = float(log_eps)
        self.channel_reduce = channel_reduce
        self.target_representation = target_representation
        f_max_value = (sample_rate / 2.0) if f_max is None else float(f_max)

        self.mel_transform = ta_transforms.MelSpectrogram(
            sample_rate=int(sample_rate),
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            win_length=int(win_length),
            f_min=float(f_min),
            f_max=f_max_value,
            n_mels=int(n_mels),
            center=bool(center),
            power=1.0,
            mel_scale=mel_scale,
            norm=mel_norm,
        )

    @staticmethod
    def _to_mid_side(audio: torch.Tensor) -> torch.Tensor:
        if audio.shape[1] != 2:
            raise ValueError("mid_side mel-head target requires exactly 2 channels (L/R).")
        left = audio[:, 0:1, :]
        right = audio[:, 1:2, :]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        return torch.cat([mid, side], dim=1)

    def _compute_mel_target(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim != 3:
            raise ValueError("audio must have shape [B, C, T] for mel target.")
        if self.target_representation == "mid_side":
            audio = self._to_mid_side(audio)
        batch_size, channels, num_samples = audio.shape
        if channels <= 0:
            raise ValueError("audio channel dimension must be > 0.")
        waveform = audio.reshape(batch_size * channels, num_samples)

        transform = self.mel_transform.to(device=audio.device, dtype=audio.dtype)
        mel = transform(waveform)
        mel = mel.reshape(batch_size, channels, mel.shape[-2], mel.shape[-1])

        if self.channel_reduce == "mean":
            mel = mel.mean(dim=1)
        else:
            mel = mel[:, 0, :, :]

        if self.use_log_mel:
            mel = mel.clamp_min(self.log_eps).log10()
        return mel

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        prediction = _get_head_prediction(outputs=outputs, head_name=self.head_name)
        if prediction.ndim != 3:
            raise ValueError(
                "Aux mel prediction must have shape [B, n_mels, N]. "
                f"Got shape {tuple(prediction.shape)}"
            )
        if "audio" not in batch or not isinstance(batch["audio"], torch.Tensor):
            raise KeyError("batch must include tensor key 'audio' for mel auxiliary loss.")

        target = self._compute_mel_target(batch["audio"])

        pred_frames = int(prediction.shape[-1])
        target_frames = int(target.shape[-1])
        if target_frames != pred_frames:
            target = F.interpolate(target, size=pred_frames, mode="linear", align_corners=False)

        if target.shape != prediction.shape:
            raise ValueError(
                "Mel auxiliary prediction/target shape mismatch after alignment: "
                f"prediction={tuple(prediction.shape)} target={tuple(target.shape)}"
            )

        loss = F.l1_loss(prediction, target)
        return loss, {
            "aux_mel_l1": loss.detach(),
            "aux_mel_target_mode_channels": torch.tensor(
                1.0 if self.target_representation == "channels" else 0.0,
                device=loss.device,
            ),
            "aux_mel_target_mode_mid_side": torch.tensor(
                1.0 if self.target_representation == "mid_side" else 0.0,
                device=loss.device,
            ),
            "aux_mel_target_frames": torch.tensor(float(target_frames), device=loss.device),
            "aux_mel_pred_frames": torch.tensor(float(pred_frames), device=loss.device),
        }


@register_loss("aux_head_mel_ms_l1")
class AuxiliaryHeadMelMSL1Loss(BaseLoss):
    """True mid/side mel L1 loss for dual-output latent mel heads.

    Expects prediction shape [B, 2*n_mels, N] where the first n_mels channels
    are the mid prediction and the second n_mels channels are the side
    prediction.  Targets are computed independently for mid and side from the
    stereo audio so neither branch is collapsed before the loss.

    Use this with ``latent_mel_ms_head`` (output 2*n_mels) instead of the
    legacy ``aux_head_mel_l1`` + ``target_representation=mid_side`` which
    averaged the two channels together and discarded stereo information.
    """

    def __init__(
        self,
        head_name: str,
        n_mels: int,
        sample_rate: int,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
        f_min: float = 0.0,
        f_max: float | None = None,
        mel_scale: str = "slaney",
        mel_norm: str | None = "slaney",
        center: bool = True,
        use_log_mel: bool = True,
        log_eps: float = 1e-5,
        mid_weight: float = 1.0,
        side_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if not head_name:
            raise ValueError("head_name must be a non-empty string.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0.")
        if n_mels <= 0:
            raise ValueError("n_mels must be > 0.")
        if n_fft <= 0 or hop_length <= 0 or win_length <= 0:
            raise ValueError("n_fft, hop_length, and win_length must be > 0.")
        if mid_weight < 0.0 or side_weight < 0.0:
            raise ValueError("mid_weight and side_weight must be >= 0.")

        self.head_name = head_name
        self.n_mels = int(n_mels)
        self.use_log_mel = bool(use_log_mel)
        self.log_eps = float(log_eps)
        self.mid_weight = float(mid_weight)
        self.side_weight = float(side_weight)
        f_max_value = (sample_rate / 2.0) if f_max is None else float(f_max)

        self.mel_transform = ta_transforms.MelSpectrogram(
            sample_rate=int(sample_rate),
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            win_length=int(win_length),
            f_min=float(f_min),
            f_max=f_max_value,
            n_mels=int(n_mels),
            center=bool(center),
            power=1.0,
            mel_scale=mel_scale,
            norm=mel_norm,
        )

    def _compute_single_channel_mel(self, mono: torch.Tensor) -> torch.Tensor:
        """Compute log-mel for a [B, 1, T] mono signal -> [B, n_mels, N]."""
        batch_size, _, num_samples = mono.shape
        waveform = mono.reshape(batch_size, num_samples)
        transform = self.mel_transform.to(device=mono.device, dtype=mono.dtype)
        mel = transform(waveform)  # [B, n_mels, N]
        if self.use_log_mel:
            mel = mel.clamp_min(self.log_eps).log10()
        return mel

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        prediction = _get_head_prediction(outputs=outputs, head_name=self.head_name)

        if prediction.ndim != 3:
            raise ValueError(
                "Aux mel MS prediction must have shape [B, 2*n_mels, N]. "
                f"Got shape {tuple(prediction.shape)}"
            )
        expected_pred_channels = 2 * self.n_mels
        if prediction.shape[1] != expected_pred_channels:
            raise ValueError(
                f"Prediction channel dim must be 2*n_mels={expected_pred_channels} "
                f"for mid/side supervision. Got {prediction.shape[1]}. "
                "Use latent_mel_ms_head (not latent_mel_head) in the model config."
            )

        if "audio" not in batch or not isinstance(batch["audio"], torch.Tensor):
            raise KeyError("batch must include tensor key 'audio' for mel MS auxiliary loss.")
        audio = batch["audio"]
        if audio.ndim != 3:
            raise ValueError("audio must have shape [B, C, T].")
        if audio.shape[1] != 2:
            raise ValueError(
                "aux_head_mel_ms_l1 requires exactly 2 audio channels (L/R stereo). "
                f"Got {audio.shape[1]}."
            )

        # Split prediction into mid and side branches.
        pred_mid = prediction[:, : self.n_mels, :]   # [B, n_mels, N]
        pred_side = prediction[:, self.n_mels :, :]  # [B, n_mels, N]

        # Compute mid and side waveforms independently.
        left = audio[:, 0:1, :]
        right = audio[:, 1:2, :]
        mid_audio = 0.5 * (left + right)   # [B, 1, T]
        side_audio = 0.5 * (left - right)  # [B, 1, T]

        target_mid = self._compute_single_channel_mel(mid_audio)    # [B, n_mels, N]
        target_side = self._compute_single_channel_mel(side_audio)  # [B, n_mels, N]

        # Align time dimension if encoder stride and mel hop differ.
        pred_frames = int(pred_mid.shape[-1])
        target_mid_frames = int(target_mid.shape[-1])
        if target_mid_frames != pred_frames:
            target_mid = F.interpolate(
                target_mid, size=pred_frames, mode="linear", align_corners=False
            )
            target_side = F.interpolate(
                target_side, size=pred_frames, mode="linear", align_corners=False
            )

        if pred_mid.shape != target_mid.shape:
            raise ValueError(
                "Mid mel shape mismatch after alignment: "
                f"pred={tuple(pred_mid.shape)} target={tuple(target_mid.shape)}"
            )

        loss_mid = F.l1_loss(pred_mid, target_mid)
        loss_side = F.l1_loss(pred_side, target_side)
        loss = self.mid_weight * loss_mid + self.side_weight * loss_side

        return loss, {
            "aux_mel_ms_mid_l1": loss_mid.detach(),
            "aux_mel_ms_side_l1": loss_side.detach(),
            "aux_mel_ms_l1": loss.detach(),
            "aux_mel_ms_pred_frames": torch.tensor(float(pred_frames), device=loss.device),
            "aux_mel_ms_target_frames": torch.tensor(
                float(target_mid_frames), device=loss.device
            ),
        }
