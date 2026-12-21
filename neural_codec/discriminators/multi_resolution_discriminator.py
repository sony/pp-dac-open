"""DAC-like multi-resolution band-split spectrogram discriminator."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torchaudio
from torch import nn
from torch.nn.utils import weight_norm

from neural_codec.models.registry import register_discriminator

from .base import BaseDiscriminator


class _WNConv2dAct(nn.Module):
    """Weight-normalized Conv2d followed by optional LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] | int = 1,
        padding: tuple[int, int] | int = 0,
        dilation: tuple[int, int] | int = 1,
        act: bool = True,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv = weight_norm(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
        self.act = nn.LeakyReLU(negative_slope) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class _MRDResolutionBranch(nn.Module):
    """Single-FFT MRD branch with frequency band splitting."""

    def __init__(
        self,
        n_fft: int,
        win_length: int,
        hop_length: int,
        stft_center: bool,
        stft_normalized: bool,
        stft_pad_mode: str | None,
        stft_backend: str,
        bands: Sequence[tuple[float, float]],
        input_channels: int,
        architecture_profile: str,
        filters: int,
        filters_scale: int,
        max_filters: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        dilations: Sequence[int],
        activation_negative_slope: float,
    ) -> None:
        super().__init__()
        if n_fft <= 0:
            raise ValueError("n_fft must be > 0")
        if win_length <= 0:
            raise ValueError("win_length must be > 0")
        if hop_length <= 0:
            raise ValueError("hop_length must be > 0")
        if not bands:
            raise ValueError("bands must contain at least one range")
        if input_channels <= 0:
            raise ValueError("input_channels must be > 0")
        if filters <= 0:
            raise ValueError("filters must be > 0")
        if filters_scale <= 0:
            raise ValueError("filters_scale must be > 0")
        if max_filters <= 0:
            raise ValueError("max_filters must be > 0")
        if not dilations:
            raise ValueError("dilations must contain at least one value")
        if architecture_profile not in {"dac", "sa2"}:
            raise ValueError("architecture_profile must be either 'dac' or 'sa2'")
        if stft_backend not in {"torch", "torchaudio"}:
            raise ValueError("stft_backend must be either 'torch' or 'torchaudio'")

        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.stft_center = bool(stft_center)
        self.stft_normalized = bool(stft_normalized)
        self.stft_pad_mode = stft_pad_mode
        self.stft_backend = stft_backend
        self.input_channels = int(input_channels)
        self.architecture_profile = architecture_profile

        self.spec_transform: torchaudio.transforms.Spectrogram | None = None
        if self.stft_backend == "torchaudio":
            self.spec_transform = torchaudio.transforms.Spectrogram(
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window_fn=torch.hann_window,
                normalized=self.stft_normalized,
                center=self.stft_center,
                pad_mode=self.stft_pad_mode,
                power=None,
            )
        else:
            self.register_buffer(
                "window",
                torch.hann_window(self.win_length, dtype=torch.float32),
                persistent=False,
            )

        n_fft_bins = self.n_fft // 2 + 1
        band_bins: list[tuple[int, int]] = []
        for low, high in bands:
            low_bin = int(low * n_fft_bins)
            high_bin = int(high * n_fft_bins)
            high_bin = max(low_bin + 1, high_bin)
            high_bin = min(high_bin, n_fft_bins)
            if low_bin < 0 or low_bin >= n_fft_bins:
                raise ValueError(f"Invalid band lower bound: {low}")
            if high_bin <= low_bin:
                raise ValueError(f"Invalid band range: {(low, high)}")
            band_bins.append((low_bin, high_bin))
        self.band_bins = band_bins

        spec_channels = 2 * self.input_channels

        def _dac_stack() -> nn.ModuleList:
            return nn.ModuleList(
                [
                    _WNConv2dAct(
                        spec_channels,
                        filters,
                        kernel_size,
                        (1, 1),
                        padding=(1, 4),
                        negative_slope=activation_negative_slope,
                    ),
                    _WNConv2dAct(
                        filters,
                        filters,
                        kernel_size,
                        (1, 2),
                        padding=(1, 4),
                        negative_slope=activation_negative_slope,
                    ),
                    _WNConv2dAct(
                        filters,
                        filters,
                        kernel_size,
                        (1, 2),
                        padding=(1, 4),
                        negative_slope=activation_negative_slope,
                    ),
                    _WNConv2dAct(
                        filters,
                        filters,
                        kernel_size,
                        (1, 2),
                        padding=(1, 4),
                        negative_slope=activation_negative_slope,
                    ),
                    _WNConv2dAct(
                        filters,
                        filters,
                        (kernel_size[0], kernel_size[0]),
                        (1, 1),
                        padding=(1, 1),
                        negative_slope=activation_negative_slope,
                    ),
                ]
            )

        def _same_padding(
            kernel: tuple[int, int],
            dilation: tuple[int, int],
        ) -> tuple[int, int]:
            return (
                ((kernel[0] - 1) * dilation[0]) // 2,
                ((kernel[1] - 1) * dilation[1]) // 2,
            )

        def _sa2_stack() -> tuple[nn.ModuleList, int]:
            layers: list[nn.Module] = []
            in_chs = spec_channels
            out_chs = int(min(filters_scale * filters, max_filters))
            layers.append(
                _WNConv2dAct(
                    in_chs,
                    out_chs,
                    kernel_size,
                    (1, 1),
                    padding=_same_padding(kernel_size, (1, 1)),
                    negative_slope=activation_negative_slope,
                )
            )
            in_chs = out_chs

            for i, dilation in enumerate(dilations):
                out_chs = int(min((filters_scale ** (i + 1)) * filters, max_filters))
                layers.append(
                    _WNConv2dAct(
                        in_chs,
                        out_chs,
                        kernel_size,
                        stride,
                        padding=_same_padding(kernel_size, (int(dilation), 1)),
                        dilation=(int(dilation), 1),
                        negative_slope=activation_negative_slope,
                    )
                )
                in_chs = out_chs

            out_chs = int(min((filters_scale ** (len(dilations) + 1)) * filters, max_filters))
            final_kernel = (kernel_size[0], kernel_size[0])
            layers.append(
                _WNConv2dAct(
                    in_chs,
                    out_chs,
                    final_kernel,
                    (1, 1),
                    padding=_same_padding(final_kernel, (1, 1)),
                    negative_slope=activation_negative_slope,
                )
            )
            return nn.ModuleList(layers), out_chs

        if self.architecture_profile == "dac":
            self.band_convs = nn.ModuleList([_dac_stack() for _ in self.band_bins])
            post_in_channels = filters
        else:
            self.band_convs = nn.ModuleList([])
            sa2_channels = 0
            for _ in self.band_bins:
                sa2_stack, sa2_channels = _sa2_stack()
                self.band_convs.append(sa2_stack)
            post_in_channels = sa2_channels

        self.conv_post = _WNConv2dAct(
            post_in_channels,
            1,
            (kernel_size[0], kernel_size[0]),
            (1, 1),
            padding=(kernel_size[0] // 2, kernel_size[0] // 2),
            act=False,
            negative_slope=activation_negative_slope,
        )

    def _spectrogram_bands(self, audio: torch.Tensor) -> list[torch.Tensor]:
        if audio.ndim != 3:
            raise ValueError(
                f"MRD expects audio with shape [B, C, T], got {tuple(audio.shape)}."
            )
        if audio.shape[1] != self.input_channels:
            raise ValueError(
                f"MRD expected {self.input_channels} channels, got {audio.shape[1]}."
            )

        batch_size, channels, num_samples = audio.shape

        # cuFFT does not support bf16. STFT should be computed in fp32.
        device_type = audio.device.type

        with torch.autocast(device_type=device_type, enabled=False):
            audio_fp32 = audio.float()

            if self.stft_backend == "torchaudio":
                if self.spec_transform is None:
                    raise RuntimeError(
                        "torchaudio STFT backend selected but spec_transform is not initialized."
                    )

                stft_complex = self.spec_transform(audio_fp32)
                stft_ri = torch.cat([stft_complex.real, stft_complex.imag], dim=1)
                stft_ri = stft_ri.permute(0, 1, 3, 2)

            else:
                waveform = audio_fp32.reshape(batch_size * channels, num_samples)
                window = (
                    self.window
                    if (self.window.device == waveform.device and self.window.dtype == torch.float32)
                    else self.window.to(device=waveform.device, dtype=torch.float32)
                )

                stft_kwargs: dict[str, object] = {
                    "n_fft": self.n_fft,
                    "hop_length": self.hop_length,
                    "win_length": self.win_length,
                    "window": window,
                    "center": self.stft_center,
                    "normalized": self.stft_normalized,
                    "return_complex": True,
                }

                if self.stft_center and self.stft_pad_mode is not None:
                    stft_kwargs["pad_mode"] = self.stft_pad_mode

                stft = torch.stft(waveform, **stft_kwargs)

                stft_ri = torch.view_as_real(stft).permute(0, 3, 2, 1)
                stft_ri = stft_ri.reshape(
                    batch_size,
                    channels,
                    2,
                    stft_ri.shape[-2],
                    stft_ri.shape[-1],
                )
                stft_ri = stft_ri.reshape(
                    batch_size,
                    channels * 2,
                    stft_ri.shape[-2],
                    stft_ri.shape[-1],
                )

        return [stft_ri[..., low:high] for low, high in self.band_bins]

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feature_maps: list[torch.Tensor] = []
        processed_bands: list[torch.Tensor] = []

        for band_input, layers in zip(self._spectrogram_bands(audio), self.band_convs):
            x = band_input
            for layer in layers:
                x = layer(x)
                feature_maps.append(x)
            processed_bands.append(x)

        merged = torch.cat(processed_bands, dim=-1)
        logits = self.conv_post(merged)
        return logits, feature_maps


@register_discriminator("dac_style_mrd")
class MultiResolutionDiscriminator(BaseDiscriminator):
    """DAC-like multi-resolution (band-split) spectrogram discriminator."""

    def __init__(
        self,
        fft_sizes: list[int] | tuple[int, ...] = (2048, 1024, 512),
        hop_factor: float = 0.25,
        hop_lengths: list[int] | tuple[int, ...] | None = None,
        win_lengths: list[int] | tuple[int, ...] | None = None,
        bands: list[list[float]] | tuple[tuple[float, float], ...] = (
            (0.0, 0.1),
            (0.1, 0.25),
            (0.25, 0.5),
            (0.5, 0.75),
            (0.75, 1.0),
        ),
        remove_dc: bool | None = None,
        peak_normalize: bool | None = None,
        peak_scale: float = 0.8,
        eps: float = 1e-6,
        input_channels: int = 1,
        architecture_profile: str = "dac",
        frontend_profile: str = "dac",
        preprocess_profile: str = "dac",
        filters: int | None = None,
        filters_scale: int | None = None,
        max_filters: int | None = None,
        kernel_size: list[int] | tuple[int, int] | None = None,
        stride: list[int] | tuple[int, int] | None = None,
        dilations: list[int] | tuple[int, ...] | None = None,
        stft_center: bool | None = None,
        stft_normalized: bool | None = None,
        stft_pad_mode: str | None = None,
        stft_backend: str | None = None,
        peak_normalize_mode: str | None = None,
        use_band_split: bool | None = None,
        activation_negative_slope: float | None = None,
    ) -> None:
        super().__init__()
        if not fft_sizes:
            raise ValueError("fft_sizes must contain at least one value")
        if input_channels <= 0:
            raise ValueError("input_channels must be > 0")
        if architecture_profile not in {"dac", "sa2"}:
            raise ValueError("architecture_profile must be either 'dac' or 'sa2'")
        if frontend_profile not in {"dac", "sa2"}:
            raise ValueError("frontend_profile must be either 'dac' or 'sa2'")
        if preprocess_profile not in {"dac", "sa2"}:
            raise ValueError("preprocess_profile must be either 'dac' or 'sa2'")

        fft_sizes_list = [int(v) for v in fft_sizes]
        if hop_lengths is None:
            hop_lengths_list = [max(1, int(round(v * hop_factor))) for v in fft_sizes_list]
        else:
            hop_lengths_list = [int(v) for v in hop_lengths]
            if len(hop_lengths_list) != len(fft_sizes_list):
                raise ValueError("hop_lengths must match fft_sizes length")
        if win_lengths is None:
            win_lengths_list = list(fft_sizes_list)
        else:
            win_lengths_list = [int(v) for v in win_lengths]
            if len(win_lengths_list) != len(fft_sizes_list):
                raise ValueError("win_lengths must match fft_sizes length")

        if any(v <= 0 for v in hop_lengths_list):
            raise ValueError("All hop_lengths must be > 0")
        if any(v <= 0 for v in win_lengths_list):
            raise ValueError("All win_lengths must be > 0")

        if use_band_split is None:
            use_band_split = architecture_profile == "dac"
        if use_band_split:
            parsed_bands = [(float(b[0]), float(b[1])) for b in bands]
        else:
            parsed_bands = [(0.0, 1.0)]

        if filters is None:
            filters = 32 if architecture_profile == "dac" else 64
        if filters_scale is None:
            filters_scale = 1
        if max_filters is None:
            max_filters = 1024
        if kernel_size is None:
            kernel_size = (3, 9)
        else:
            kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        if stride is None:
            stride = (1, 2) if architecture_profile == "dac" else (1, 1)
        else:
            stride = (int(stride[0]), int(stride[1]))
        if dilations is None:
            if architecture_profile == "dac":
                dilations = (1, 1, 1)
            else:
                dilations = (1, 2, 4)

        if stft_center is None:
            stft_center = frontend_profile == "dac"
        if stft_normalized is None:
            stft_normalized = frontend_profile == "sa2"
        if stft_pad_mode is None:
            stft_pad_mode = "reflect" if stft_center else None
        if stft_backend is None:
            stft_backend = "torchaudio" if frontend_profile == "sa2" else "torch"
        if stft_backend not in {"torch", "torchaudio"}:
            raise ValueError("stft_backend must be either 'torch' or 'torchaudio'")

        if activation_negative_slope is None:
            activation_negative_slope = 0.2 if architecture_profile == "sa2" else 0.1

        if remove_dc is None:
            remove_dc = preprocess_profile == "dac"
        if peak_normalize is None:
            peak_normalize = preprocess_profile == "dac"
        if peak_normalize_mode is None:
            peak_normalize_mode = "joint_channels" if input_channels > 1 else "per_channel"
        if peak_normalize_mode not in {"per_channel", "joint_channels"}:
            raise ValueError("peak_normalize_mode must be either 'per_channel' or 'joint_channels'")

        self.fft_sizes = fft_sizes_list
        self.hop_lengths = hop_lengths_list
        self.win_lengths = win_lengths_list
        self.hop_factor = float(hop_factor)
        self.bands = parsed_bands
        self.architecture_profile = architecture_profile
        self.frontend_profile = frontend_profile
        self.preprocess_profile = preprocess_profile
        self.stft_center = bool(stft_center)
        self.stft_normalized = bool(stft_normalized)
        self.stft_pad_mode = stft_pad_mode
        self.stft_backend = stft_backend
        self.activation_negative_slope = float(activation_negative_slope)
        self.filters = int(filters)
        self.filters_scale = int(filters_scale)
        self.max_filters = int(max_filters)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.stride = (int(stride[0]), int(stride[1]))
        self.dilations = [int(v) for v in dilations]
        self.use_band_split = bool(use_band_split)
        self.remove_dc = bool(remove_dc)
        self.peak_normalize = bool(peak_normalize)
        self.peak_normalize_mode = peak_normalize_mode
        self.peak_scale = float(peak_scale)
        self.eps = float(eps)
        self.input_channels = int(input_channels)

        self.branches = nn.ModuleList(
            [
                _MRDResolutionBranch(
                    n_fft=fft_size,
                    win_length=win_length,
                    hop_length=hop_length,
                    stft_center=self.stft_center,
                    stft_normalized=self.stft_normalized,
                    stft_pad_mode=self.stft_pad_mode,
                    stft_backend=self.stft_backend,
                    bands=self.bands,
                    input_channels=self.input_channels,
                    architecture_profile=self.architecture_profile,
                    filters=self.filters,
                    filters_scale=self.filters_scale,
                    max_filters=self.max_filters,
                    kernel_size=self.kernel_size,
                    stride=self.stride,
                    dilations=self.dilations,
                    activation_negative_slope=self.activation_negative_slope,
                )
                for fft_size, hop_length, win_length in zip(
                    self.fft_sizes,
                    self.hop_lengths,
                    self.win_lengths,
                )
            ]
        )

    def _preprocess(self, audio: torch.Tensor) -> torch.Tensor:
        x = audio
        if self.remove_dc:
            x = x - x.mean(dim=-1, keepdim=True)
        if self.peak_normalize:
            if self.peak_normalize_mode == "per_channel":
                peak = x.abs().amax(dim=-1, keepdim=True)
            else:
                peak = x.abs().amax(dim=(-2, -1), keepdim=True)
            x = self.peak_scale * x / (peak + self.eps)
        return x

    def forward(
        self,
        audio: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, object]]:
        if audio.ndim != 3:
            raise ValueError(
                f"Expected audio tensor with shape [B, C, T], got {tuple(audio.shape)}"
            )

        x = self._preprocess(audio)

        logits_per_branch: list[torch.Tensor] = []
        all_feature_maps: list[torch.Tensor] = []
        feature_maps_per_branch: list[int] = []

        for branch in self.branches:
            logits, feature_maps = branch(x)
            logits_per_branch.append(logits)
            all_feature_maps.extend(feature_maps)
            feature_maps_per_branch.append(len(feature_maps))

        info = {
            "fft_sizes": list(self.fft_sizes),
            "hop_lengths": list(self.hop_lengths),
            "win_lengths": list(self.win_lengths),
            "bands": [(float(a), float(b)) for a, b in self.bands],
            "input_channels": self.input_channels,
            "multichannel_mode": "joint_channel_conv",
            "peak_normalize_mode": self.peak_normalize_mode,
            "architecture_profile": self.architecture_profile,
            "frontend_profile": self.frontend_profile,
            "preprocess_profile": self.preprocess_profile,
            "stft_center": self.stft_center,
            "stft_normalized": self.stft_normalized,
            "stft_pad_mode": self.stft_pad_mode,
            "stft_backend": self.stft_backend,
            "activation_negative_slope": self.activation_negative_slope,
            "filters": self.filters,
            "filters_scale": self.filters_scale,
            "max_filters": self.max_filters,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "dilations": list(self.dilations),
            "num_branches": len(self.branches),
            "feature_maps_per_branch": feature_maps_per_branch,
        }
        return logits_per_branch, all_feature_maps, info
