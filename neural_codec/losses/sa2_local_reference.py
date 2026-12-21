"""Local SA2-compatible stereo STFT reference components.

Copied and adapted from:
- stable-audio-tools/stable_audio_tools/training/losses/auraloss.py
- stable-audio-tools/stable_audio_tools/models/transforms.py

These components are vendored to keep parity behavior in-repo without
runtime imports from the sibling stable-audio-tools project.
"""

from __future__ import annotations

import math
from math import comb
from typing import Any

import numpy as np
import scipy.signal
import torch
import torch.nn.functional as F
from torch import nn


def normalized_complex_distance_loss(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    numerator = (x - y).abs() ** 2
    return torch.log(numerator / numerator.std(dim=[-1, -2], keepdim=True).detach().clamp(min=eps) + 1).mean()


def if_gd_loss(Xp: torch.Tensor, Xr: torch.Tensor, eps: float = 1e-3, w_floor: float = 1e-3) -> torch.Tensor:
    Rt_p = Xp[..., :, 1:] * torch.conj(Xp[..., :, :-1])
    Rt_r = Xr[..., :, 1:] * torch.conj(Xr[..., :, :-1])
    denom_t_p = (Xp[..., :, 1:].abs() * Xp[..., :, :-1].abs()).clamp_min(eps)
    denom_t_r = (Xr[..., :, 1:].abs() * Xr[..., :, :-1].abs()).clamp_min(eps)
    Ut_p = Rt_p / denom_t_p
    Ut_r = Rt_r / denom_t_r
    wt = torch.sqrt(denom_t_p * denom_t_r).clamp_min(w_floor).detach()
    wt = wt / wt.mean().clamp_min(1e-7)
    Lt = (1.0 - (Ut_p * torch.conj(Ut_r)).real) * wt

    Rf_p = Xp[..., 1:, :] * torch.conj(Xp[..., :-1, :])
    Rf_r = Xr[..., 1:, :] * torch.conj(Xr[..., :-1, :])
    denom_f_p = (Xp[..., 1:, :].abs() * Xp[..., :-1, :].abs()).clamp_min(eps)
    denom_f_r = (Xr[..., 1:, :].abs() * Xr[..., :-1, :].abs()).clamp_min(eps)
    Uf_p = Rf_p / denom_f_p
    Uf_r = Rf_r / denom_f_r
    wf = torch.sqrt(denom_f_p * denom_f_r).clamp_min(w_floor).detach()
    wf = wf / wf.mean().clamp_min(1e-7)
    Lf = (1.0 - (Uf_p * torch.conj(Uf_r)).real) * wf

    return Lt.mean() + Lf.mean()


def apply_reduction(losses: torch.Tensor, reduction: str = "none", retain_batch_dim: bool = False) -> torch.Tensor:
    dim = [-1, -2] if retain_batch_dim and len(losses.shape) == 3 else None
    if reduction == "mean":
        losses = losses.mean(dim=dim)
    elif reduction == "sum":
        losses = losses.sum(dim=dim)
    return losses


def get_window(win_type: str, win_length: int) -> torch.Tensor:
    try:
        return getattr(torch, win_type)(win_length)
    except AttributeError:
        return torch.from_numpy(scipy.signal.windows.get_window(win_type, win_length))


def _power_sine_tight(n_fft: int, hop_length: int, device: Any = None, dtype: Any = None) -> torch.Tensor:
    R = n_fft // hop_length
    p = R - 1
    if R < 2 or p < 1 or p > (R - 1):
        raise ValueError(f"Invalid tight window params for n_fft={n_fft}, hop_length={hop_length}")
    n = torch.arange(n_fft, device=device, dtype=dtype)
    s = torch.sin(math.pi * n / n_fft)
    C0 = comb(2 * p, p) / (2.0 ** (2 * p))
    A = 1.0 / math.sqrt(R * C0)
    return (s**p) * A


def _hermitian_sqrt(n_fft: int, device: Any = None, dtype: Any = None) -> torch.Tensor:
    F1 = n_fft // 2 + 1
    s = torch.ones(F1, device=device, dtype=dtype)
    if n_fft % 2 == 0:
        if F1 > 2:
            s[1:-1] = math.sqrt(2.0)
    else:
        if F1 > 1:
            s[1:] = math.sqrt(2.0)
    return s


def tight_one_sided_complex_stft(
    x: torch.Tensor,
    n_fft: int,
    hop: int | None = None,
    center: bool = False,
    demod_mode: str | None = None,
) -> torch.Tensor:
    if n_fft % 2 != 0:
        raise ValueError("n_fft must be even")
    if hop is None:
        hop = n_fft // 2

    g = _power_sine_tight(n_fft, hop).to(x.device, x.dtype)
    X = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=g,
        center=center,
        pad_mode="reflect",
        normalized=True,
        onesided=True,
        return_complex=True,
    )

    herm = _hermitian_sqrt(n_fft).to(X.device, X.real.dtype)
    X = X * herm[:, None]

    F, M = X.shape[-2], X.shape[-1]
    if demod_mode == "sign":
        k_odd = (torch.arange(F, device=X.device, dtype=torch.int8) & 1).view(F, 1)
        m_odd = (torch.arange(M, device=X.device, dtype=torch.int8) & 1).view(1, M)
        parity = (k_odd & m_odd).to(X.real.dtype)
        sign = 1.0 - 2.0 * parity
        X = X * sign
    elif demod_mode == "rot":
        k = torch.arange(F, device=X.device, dtype=torch.float32).view(F, 1)
        m = torch.arange(M, device=X.device, dtype=torch.float32).view(1, M)
        phase = torch.remainder((2.0 * math.pi) * (k * (hop / float(n_fft))) * m, 2.0 * math.pi)
        rot = torch.complex(torch.cos(phase), -torch.sin(phase)).to(X.dtype)
        X = X * rot

    return X


class SumAndDifference(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.size(1) != 2:
            raise ValueError(f"Input must be stereo: {x.size(1)} channel(s).")
        return self.sum(x).unsqueeze(1), self.diff(x).unsqueeze(1)

    @staticmethod
    def sum(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0, :] + x[:, 1, :]

    @staticmethod
    def diff(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0, :] - x[:, 1, :]


class FIRFilter(nn.Module):
    """Psychoacoustic prefilter (A/K-weighting and simple pre-emphasis)."""

    def __init__(
        self,
        filter_type: str = "hp",
        coef: float = 0.85,
        fs: float = 44100.0,
        ntaps: int = 101,
        pad_mode: str = "reflect",
        ref_hz: float = 1000.0,
        normalize_ref: bool | None = None,
    ):
        super().__init__()
        if ntaps % 2 == 0:
            raise ValueError(f"ntaps must be odd (ntaps={ntaps}).")

        self.filter_type = filter_type
        self.coef = float(coef)
        self.fs = float(fs)
        self.ntaps = int(ntaps)
        self.pad_mode = pad_mode
        self.ref_hz = float(ref_hz)
        
        # Default normalize_ref behavior: False for both A-weighting and K-weighting
        # to match reference implementations (friendly-SA for "aw", SA2 for "kw").
        # Users can explicitly enable normalization if desired via normalize_ref parameter.
        if normalize_ref is None:
            self.normalize_ref = False
        else:
            self.normalize_ref = bool(normalize_ref)

        if filter_type == "hp":
            taps = np.array([1.0, -self.coef, 0.0], dtype=np.float64)
        elif filter_type == "fd":
            taps = np.array([1.0, 0.0, -self.coef], dtype=np.float64)
        elif filter_type in {"aw", "kw"}:
            taps = self._design_weighting_fir(filter_type)
        else:
            raise ValueError(f"Unsupported filter type: {filter_type}")

        if filter_type in {"aw", "kw"} and self.normalize_ref:
            w = 2 * np.pi * self.ref_hz / self.fs
            n = np.arange(len(taps))
            h_ref = np.abs(np.sum(taps * np.exp(-1j * w * n)))
            if h_ref > 0:
                taps = taps / h_ref

        kernel = torch.from_numpy(taps.astype(np.float32))[None, None, :]
        self.register_buffer("kernel", kernel, persistent=False)

    def _design_aw_fir(self) -> np.ndarray:
        """A-weighting FIR design using friendly-SA method (firls, 512 frequency points).
        
        This design method matches friendly-stable-audio-tools implementation
        for numerical parity with that codebase's A-weighting filter.
        
        Reference: IEC/CD 1672 standard
        """
        fs = self.fs
        ntaps = self.ntaps

        # IEC/CD 1672 A-weighting definition
        f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
        a1000 = 1.9997
        nums = [(2 * np.pi * f4) ** 2 * 10 ** (a1000 / 20), 0, 0, 0, 0]
        dens = np.polymul(
            [1, 4 * np.pi * f4, (2 * np.pi * f4) ** 2],
            [1, 4 * np.pi * f1, (2 * np.pi * f1) ** 2]
        )
        dens = np.polymul(np.polymul(dens, [1, 2 * np.pi * f3]), [1, 2 * np.pi * f2])

        # Bilinear analog-to-digital conversion
        b, a = scipy.signal.bilinear(nums, dens, fs=fs)

        # Friendly-SA approach: 512 frequency points + firls fitting
        w_iir, h_iir = scipy.signal.freqz(b, a, worN=512, fs=fs)
        taps = scipy.signal.firls(ntaps, w_iir, abs(h_iir), fs=fs)

        return taps

    def _design_kw_fir(self) -> np.ndarray:
        """K-weighting (ITU-R BS.1770-4) FIR design using firwin2 method.
        
        This design method matches the local K-weighting implementation
        for numerical parity and stability.
        
        Reference: ITU-R BS.1770-4 loudness measurement standard
        """
        fs = self.fs
        ntaps = self.ntaps

        # High-pass filter component
        f_hp, q_hp = 38.135, 0.5
        w_hp = 2 * np.pi * f_hp
        num_hp = [1, 0, 0]
        den_hp = [1, w_hp / q_hp, w_hp**2]

        # Peaking shelf boost
        f_shelf, q_shelf, g_shelf = 1681.974, 1.69, 4.0
        k = 10 ** (g_shelf / 20.0)
        w_s = 2 * np.pi * f_shelf
        num_shelf = [k, (k * w_s) / q_shelf, w_s**2]
        den_shelf = [1, w_s / q_shelf, w_s**2]

        # Cascade high-pass and shelf
        nums = np.polymul(num_hp, num_shelf)
        dens = np.polymul(den_hp, den_shelf)

        # Bilinear analog-to-digital conversion
        b, a = scipy.signal.bilinear(nums, dens, fs=fs)

        # 8193 frequency points + firwin2 fitting
        freq = np.linspace(0.0, fs / 2.0, num=8193, endpoint=True)
        _, h = scipy.signal.freqz(b, a, worN=freq, fs=fs)
        hmag = np.abs(h)
        return scipy.signal.firwin2(ntaps, freq, hmag, fs=fs)

    def _design_weighting_fir(self, which: str) -> np.ndarray:
        """Route to appropriate filter design method based on weighting type.
        
        Args:
            which: "aw" for A-weighting or "kw" for K-weighting
        
        Returns:
            FIR filter coefficients
        """
        if which == "aw":
            return self._design_aw_fir()
        elif which == "kw":
            return self._design_kw_fir()
        else:
            raise RuntimeError(f"Unsupported weighting filter type: {which}")

    def forward(self, input: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, chs, t = input.shape
        x = input.reshape(bsz * chs, 1, t)

        k = self.kernel.to(dtype=x.dtype, device=x.device)
        pad = self.ntaps // 2
        y = F.conv1d(x, k, padding=pad).reshape(bsz, chs, t)

        if target is None:
            return y

        t_bsz, t_chs, t_len = target.shape
        t_x = target.reshape(t_bsz * t_chs, 1, t_len)
        t_y = F.conv1d(t_x, k.to(dtype=t_x.dtype, device=t_x.device), padding=pad).reshape(t_bsz, t_chs, t_len)
        return y, t_y


class SpectralContrastLoss(torch.nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        x_mag = x_mag.float()
        y_mag = y_mag.float()
        numerator = torch.norm(y_mag - x_mag, p="fro", dim=[-1, -2])
        denominator = torch.norm(x_mag + y_mag, p="fro", dim=[-1, -2]).clamp_min(self.eps)
        return (numerator / denominator).mean()


SpectralConvergenceLoss = SpectralContrastLoss


class STFTMagnitudeLoss(torch.nn.Module):
    def __init__(
        self,
        log: bool = True,
        log_eps: float = 0.0,
        log_fac: float = 1.0,
        reduction: str = "mean",
        distance: str = "L1",
    ):
        super().__init__()
        self.log = log
        self.log_eps = log_eps
        self.log_fac = log_fac
        if distance == "L1":
            self.distance = torch.nn.L1Loss(reduction=reduction)
        elif distance == "L2":
            self.distance = torch.nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Invalid distance: '{distance}'.")

    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        if self.log:
            x_mag = torch.log(self.log_fac * x_mag + self.log_eps)
            y_mag = torch.log(self.log_fac * y_mag + self.log_eps)
        return self.distance(x_mag, y_mag)


class CepstralLoss(torch.nn.Module):
    def __init__(self, log_eps: float = 1e-6, log_fac: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.log_eps = log_eps
        self.log_fac = log_fac
        self.distance = torch.nn.L1Loss(reduction=reduction)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = torch.log(self.log_fac * x.abs() + self.log_eps)
        x_cep = torch.fft.irfft(x, dim=-2)
        if y.std().item() >= 1e-6:
            y = torch.log(self.log_fac * y.abs() + self.log_eps)
            y_cep = torch.fft.irfft(y, dim=-2)
        else:
            y_cep = torch.zeros_like(x_cep)
        return self.distance(x_cep, y_cep)


class STFTLoss(torch.nn.Module):
    def __init__(
        self,
        fft_size: int = 1024,
        hop_size: int = 256,
        win_length: int = 1024,
        window: str = "hann_window",
        w_sc: float = 1.0,
        w_log_mag: float = 1.0,
        w_lin_mag: float = 0.0,
        w_phs: float = 0.0,
        sample_rate: float | None = None,
        scale: str | None = None,
        n_bins: int | None = None,
        perceptual_weighting: bool = False,
        weighting_type: str = "aw",
        scale_invariance: bool = False,
        eps: float = 1e-8,
        output: str = "loss",
        reduction: str = "mean",
        mag_distance: str = "L1",
        retain_batch_dim: bool = False,
        w_cep: float = 0.0,
        residual_loss: bool = False,
        **kwargs: Any,
    ):
        super().__init__()
        if scale is not None:
            raise NotImplementedError("Local SA2 reference currently supports scale=None only.")
        if perceptual_weighting and sample_rate is None:
            raise ValueError("sample_rate must be supplied when perceptual_weighting=True.")
        if weighting_type not in {"aw", "kw"}:
            raise ValueError(f"weighting_type must be 'aw' or 'kw', got '{weighting_type}'.")

        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_length = win_length
        self.register_buffer("window", get_window(window, win_length), persistent=False)
        self.w_sc = w_sc
        self.w_log_mag = w_log_mag
        self.w_lin_mag = w_lin_mag
        self.w_phs = w_phs
        self.w_cep = w_cep
        self.perceptual_weighting = bool(perceptual_weighting)
        self.weighting_type = weighting_type
        self.scale_invariance = scale_invariance
        self.eps = eps
        self.output = output
        self.reduction = reduction
        self.retain_batch_dim = retain_batch_dim
        self.residual_loss = residual_loss

        self.phs_used = bool(self.w_phs)

        self.spectralconv = SpectralConvergenceLoss()
        red = reduction if not retain_batch_dim else "none"
        self.logstft = STFTMagnitudeLoss(log=True, log_eps=0.0, log_fac=1.0, reduction=red, distance=mag_distance)
        self.linstft = STFTMagnitudeLoss(log=False, log_eps=0.0, log_fac=1.0, reduction=red, distance=mag_distance)
        self.ceptstft = CepstralLoss(log_eps=1e-6, log_fac=1.0, reduction=red)
        self.prefilter = FIRFilter(filter_type=weighting_type, fs=float(sample_rate)) if self.perceptual_weighting else None

    def stft(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.window.to(device=x.device, dtype=x.dtype)
        x_stft = torch.stft(
            x,
            self.fft_size,
            self.hop_size,
            self.win_length,
            window,
            return_complex=True,
        )
        x_mag = torch.sqrt(torch.clamp((x_stft.real**2) + (x_stft.imag**2), min=self.eps))
        if self.phs_used:
            x_phs = torch.angle(x_stft)
        else:
            x_phs = None
        return x_mag, x_phs

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        input = input.float()
        target = target.float()
        bs, chs, _ = input.size()

        if self.perceptual_weighting:
            if self.prefilter is None:
                raise RuntimeError("Perceptual weighting enabled but prefilter is not initialized.")
            input = input.view(bs * chs, 1, -1)
            target = target.view(bs * chs, 1, -1)
            prefilter = self.prefilter.to(input.device)
            input, target = prefilter(input, target)
            input = input.view(bs, chs, -1)
            target = target.view(bs, chs, -1)

        if self.residual_loss:
            input = target - input
            x_mag, x_phs = self.stft(input.view(-1, input.size(-1)))
            y_mag = torch.zeros_like(x_mag)
            y_phs = torch.zeros_like(x_phs)
        else:
            x_mag, x_phs = self.stft(input.view(-1, input.size(-1)))
            y_mag, y_phs = self.stft(target.view(-1, target.size(-1)))

        if self.scale_invariance:
            alpha = (x_mag * y_mag).sum([-2, -1]) / ((y_mag**2).sum([-2, -1]))
            y_mag = y_mag * alpha.unsqueeze(-1)

        sc_mag_loss = self.spectralconv(x_mag, y_mag) if self.w_sc else 0.0
        log_mag_loss = self.logstft(x_mag, y_mag) if self.w_log_mag else 0.0
        lin_mag_loss = self.linstft(x_mag, y_mag) if self.w_lin_mag else 0.0
        phs_loss = (normalized_complex_distance_loss(x_phs, y_phs) + if_gd_loss(x_phs, y_phs)) if self.w_phs else 0.0
        cep_loss = self.ceptstft(x_phs, y_phs) if self.w_cep else 0.0

        loss = (
            (self.w_sc * sc_mag_loss)
            + (self.w_log_mag * log_mag_loss)
            + (self.w_lin_mag * lin_mag_loss)
            + (self.w_phs * phs_loss)
            + (self.w_cep * cep_loss)
        )
        loss = apply_reduction(loss, reduction=self.reduction, retain_batch_dim=self.retain_batch_dim)

        if self.output == "loss":
            return loss
        return loss, sc_mag_loss, log_mag_loss, lin_mag_loss, phs_loss


class MultiResolutionSTFTLoss(torch.nn.Module):
    def __init__(
        self,
        fft_sizes: list[int] = [1024, 2048, 512],
        hop_sizes: list[int] = [120, 240, 50],
        win_lengths: list[int] = [600, 1200, 240],
        window: str = "hann_window",
        w_sc: float = 1.0,
        w_log_mag: float = 1.0,
        w_lin_mag: float = 0.0,
        w_phs: float = 0.0,
        sample_rate: float | None = None,
        scale: str | None = None,
        n_bins: list[int] | None = None,
        perceptual_weighting: bool = False,
        weighting_type: str = "aw",
        scale_invariance: bool = False,
        w_cep: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__()
        if not (len(fft_sizes) == len(hop_sizes) == len(win_lengths)):
            raise ValueError("fft_sizes, hop_sizes, win_lengths must have equal lengths")

        self.stft_losses = torch.nn.ModuleList()
        for i, (fs, hs, wl) in enumerate(zip(fft_sizes, hop_sizes, win_lengths)):
            self.stft_losses.append(
                STFTLoss(
                    fs,
                    hs,
                    wl,
                    window,
                    w_sc,
                    w_log_mag,
                    w_lin_mag,
                    w_phs,
                    sample_rate,
                    scale,
                    n_bins[i] if scale == "mel" and n_bins is not None else None,
                    perceptual_weighting,
                    weighting_type,
                    scale_invariance,
                    w_cep=w_cep,
                    **kwargs,
                )
            )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        mrstft_loss: torch.Tensor | float = 0.0
        sc_mag_loss: list[Any] = []
        log_mag_loss: list[Any] = []
        lin_mag_loss: list[Any] = []
        phs_loss: list[Any] = []

        for f in self.stft_losses:
            if f.output == "full":
                tmp_loss = f(x, y)
                mrstft_loss += tmp_loss[0]
                sc_mag_loss.append(tmp_loss[1])
                log_mag_loss.append(tmp_loss[2])
                lin_mag_loss.append(tmp_loss[3])
                phs_loss.append(tmp_loss[4])
            else:
                mrstft_loss += f(x, y)

        mrstft_loss = mrstft_loss / len(self.stft_losses)

        if self.stft_losses[-1].output == "loss":
            return mrstft_loss
        return mrstft_loss, sc_mag_loss, log_mag_loss, lin_mag_loss, phs_loss


class SumAndDifferenceSTFTLoss(torch.nn.Module):
    def __init__(
        self,
        fft_sizes: list[int],
        hop_sizes: list[int],
        win_lengths: list[int],
        window: str = "hann_window",
        w_sum: float = 1.0,
        w_diff: float = 1.0,
        output: str = "loss",
        **kwargs: Any,
    ):
        super().__init__()
        self.sd = SumAndDifference()
        self.w_sum = w_sum
        self.w_diff = w_diff
        self.output = output
        self.mrstft = MultiResolutionSTFTLoss(fft_sizes, hop_sizes, win_lengths, window, **kwargs)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if input.shape != target.shape:
            raise ValueError("input and target must have the same shape")

        input_sum, input_diff = self.sd(input)
        target_sum, target_diff = self.sd(target)

        sum_loss = self.mrstft(input_sum, target_sum)
        diff_loss = self.mrstft(input_diff, target_diff)
        loss = ((self.w_sum * sum_loss) + (self.w_diff * diff_loss)) / 2

        if self.output == "loss":
            return loss
        return loss, sum_loss, diff_loss
