"""Aria-AMT style frozen semantic teacher encoder for distillation targets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torchaudio
from safetensors.torch import load_file as load_safetensors_file
from torch import Tensor, nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        if n_state % n_head != 0:
            raise ValueError("n_head does not evenly divide n_state")

        self.n_head = n_head
        self.d_head = n_state // n_head
        self.query = nn.Linear(n_state, n_state, bias=False)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        batch_size, seq_len, _ = q.shape
        q = q.view(batch_size, seq_len, self.n_head, self.d_head)
        k = k.view(batch_size, seq_len, self.n_head, self.d_head)
        v = v.view(batch_size, seq_len, self.n_head, self.d_head)
        q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

        wv = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            is_causal=False,
        )
        wv = wv.transpose(1, 2).contiguous()
        wv = wv.view(batch_size, seq_len, self.n_head * self.d_head)

        return self.out(wv)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)

        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.GELU(),
            nn.Linear(n_mlp, n_state, bias=False),
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_ln(x))
        x = x + self.mlp(self.mlp_ln(x))
        return x


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    if channels % 2 != 0:
        raise ValueError(
            "Number of channels has to be divisible by 2 for sinusoidal positional embeddings."
        )

    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length).view(-1, 1) * inv_timescales.view(1, -1)
    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


class AmtAudioEncoder(nn.Module):
    def __init__(
        self,
        n_mels: int,
        n_state: int,
        n_head: int,
        n_layer: int,
        n_ctx: int,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = nn.LayerNorm(n_state)
        self.register_load_state_dict_pre_hook(self._load_amt_checkpoint_pre_hook)

    @staticmethod
    def _strip_wrapper_prefix(key: str) -> str:
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                return key[len(prefix) :]
        return key

    def _load_amt_checkpoint_pre_hook(
        self,
        _module,
        state_dict,
        prefix,
        *_args,
    ):
        rewritten = {}
        for key, value in list(state_dict.items()):
            clean_key = self._strip_wrapper_prefix(key)
            if clean_key.startswith("decoder."):
                continue
            if clean_key == "encoder.positional_embedding":
                continue
            if clean_key.startswith("audio_encoder.encoder."):
                rewritten[prefix + clean_key[len("audio_encoder.encoder.") :]] = value
                continue
            if clean_key.startswith("encoder."):
                rewritten[prefix + clean_key[len("encoder.") :]] = value

        if rewritten:
            state_dict.clear()
            state_dict.update(rewritten)

        pos_key = prefix + "positional_embedding"
        if pos_key not in state_dict:
            state_dict[pos_key] = self.positional_embedding

    def forward(self, x: Tensor) -> Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)  # [B, N, D]

        if x.shape[1:] != self.positional_embedding.shape:
            raise AssertionError(
                f"incorrect audio shape: {x.shape[1:]} != {self.positional_embedding.shape}"
            )
        x = (x + self.positional_embedding).to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return self.ln_post(x)


class AriaAmtSemanticTeacher(nn.Module):
    """Frozen aria-amt style teacher producing features [B, D, N]."""

    def __init__(
        self,
        *,
        input_sample_rate: int = 48000,
        teacher_sample_rate: int = 16000,
        mono_mode: str = "mean",
        large_n_fft: int = 2048,
        small_n_fft: int = 800,
        hop_length: int = 160,
        large_n_mels: int = 384,
        small_n_mels: int = 128,
        large_f_min: float = 30.0,
        large_f_max: float = 8000.0,
        small_f_min: float = 30.0,
        small_f_max: float = 4000.0,
        audio_state: int = 768,
        audio_head: int = 12,
        audio_layer: int = 6,
        audio_ctx: int = 750,
        checkpoint_path: str | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        if mono_mode not in {"mean", "first"}:
            raise ValueError("mono_mode must be one of {'mean', 'first'}.")

        self.input_sample_rate = int(input_sample_rate)
        self.teacher_sample_rate = int(teacher_sample_rate)
        self.mono_mode = mono_mode
        self.audio_state = int(audio_state)
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None
        self.checkpoint_load_report: dict[str, Any] = {
            "status": "not_requested",
            "checkpoint_path": self.checkpoint_path,
            "source_key_count": 0,
            "missing_key_count": 0,
            "unexpected_key_count": 0,
            "missing_keys": [],
            "unexpected_keys": [],
        }

        self.resample = torchaudio.transforms.Resample(
            orig_freq=self.input_sample_rate,
            new_freq=self.teacher_sample_rate,
        )
        self.large_spec = torchaudio.transforms.Spectrogram(
            n_fft=int(large_n_fft),
            hop_length=int(hop_length),
        )
        self.small_spec = torchaudio.transforms.Spectrogram(
            n_fft=int(small_n_fft),
            hop_length=int(hop_length),
        )
        self.large_mel = torchaudio.transforms.MelScale(
            n_mels=int(large_n_mels),
            sample_rate=self.teacher_sample_rate,
            n_stft=(int(large_n_fft) // 2) + 1,
            f_min=float(large_f_min),
            f_max=float(large_f_max),
        )
        self.small_mel = torchaudio.transforms.MelScale(
            n_mels=int(small_n_mels),
            sample_rate=self.teacher_sample_rate,
            n_stft=(int(small_n_fft) // 2) + 1,
            f_min=float(small_f_min),
            f_max=float(small_f_max),
        )

        n_mels = int(large_n_mels) + int(small_n_mels)
        self.encoder = AmtAudioEncoder(
            n_mels=n_mels,
            n_state=int(audio_state),
            n_head=int(audio_head),
            n_layer=int(audio_layer),
            n_ctx=int(audio_ctx),
        )

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

        if freeze:
            self.requires_grad_(False)
            self.eval()

    @staticmethod
    def _normalize_mel(mel_spec: torch.Tensor) -> torch.Tensor:
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        max_over_mels = log_spec.max(dim=1, keepdim=True)[0]
        max_log_spec = max_over_mels.max(dim=2, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, max_log_spec - 8.0)
        return (log_spec + 4.0) / 4.0

    def _to_mono(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim != 3:
            raise ValueError(f"Expected audio shape [B, C, T], got {tuple(audio.shape)}")
        if audio.shape[1] == 1:
            return audio
        if self.mono_mode == "mean":
            return audio.mean(dim=1, keepdim=True)
        return audio[:, :1, :]

    def _stacked_mel(self, mono_audio: torch.Tensor) -> torch.Tensor:
        wav = self.resample(mono_audio)
        wav = wav[:, 0, :]

        spec_large = self.large_spec(wav)[..., :-1]
        spec_small = self.small_spec(wav)[..., :-1]

        mel_large = self.large_mel(spec_large)
        mel_small = self.small_mel(spec_small)
        mel = torch.cat([mel_large, mel_small], dim=1)
        return self._normalize_mel(mel)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")

        state_dict: dict[str, Any]
        if path.suffix == ".safetensors":
            state_dict = load_safetensors_file(str(path), device="cpu")
        else:
            checkpoint = torch.load(path, map_location="cpu")
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif isinstance(checkpoint, dict):
                state_dict = checkpoint
            else:
                raise TypeError("Unsupported checkpoint format; expected a state_dict mapping.")

        incompatible = self.encoder.load_state_dict(state_dict, strict=False)
        missing_keys = sorted(str(key) for key in incompatible.missing_keys)
        unexpected_keys = sorted(str(key) for key in incompatible.unexpected_keys)
        self.checkpoint_load_report = {
            "status": "ok" if not missing_keys and not unexpected_keys else "error",
            "checkpoint_path": str(path),
            "source_key_count": len(state_dict),
            "missing_key_count": len(missing_keys),
            "unexpected_key_count": len(unexpected_keys),
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }
        if missing_keys or unexpected_keys:
            raise ValueError(
                "Strict encoder checkpoint load failed: "
                f"missing_keys={len(missing_keys)}, unexpected_keys={len(unexpected_keys)}."
            )

    def forward(
        self,
        audio: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del lengths
        self.eval()
        with torch.no_grad():
            mono = self._to_mono(audio)
            mel = self._stacked_mel(mono)
            hidden = self.encoder(mel)  # [B, N, D]
            features = hidden.transpose(1, 2).contiguous()  # [B, D, N]

            info: dict[str, Any] = {
                "input_shape": tuple(audio.shape),
                "mono_shape": tuple(mono.shape),
                "mel_shape": tuple(mel.shape),
                "feature_shape": tuple(features.shape),
                "input_sample_rate": self.input_sample_rate,
                "teacher_sample_rate": self.teacher_sample_rate,
                "mono_mode": self.mono_mode,
            }
            return features, info
