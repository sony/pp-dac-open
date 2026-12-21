"""Waveform dataset primitives for reconstruction training."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import soundfile as sf
import torchaudio

_SUPPORTED_PARTIAL_READ_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac"})
_RESAMPLE_MARGIN_FRAMES: int = 256


def list_audio_files(
    roots: list[str] | tuple[str, ...],
    extensions: tuple[str, ...] = (".wav", ".flac", ".mp3", ".ogg", ".m4a"),
) -> list[Path]:
    """Collect audio files recursively from the given root directories."""
    files: list[Path] = []
    ext_set = {ext.lower() for ext in extensions}
    for root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for path in root_path.rglob("*"):
            if path.is_file() and path.suffix.lower() in ext_set:
                files.append(path)
    return sorted(files)


def _resolve_manifest_audio_path(raw_path: str, *, dataset_root: Path | None) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if dataset_root is None:
        raise ValueError(
            "Relative audio path found in manifest but dataset_root is not set: "
            f"'{raw_path}'"
        )
    return (dataset_root / candidate).resolve()


def _parse_txt_manifest(manifest_path: Path, *, dataset_root: Path | None) -> list[Path]:
    resolved: list[Path] = []
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    for line_idx, raw in enumerate(lines, start=1):
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        path = _resolve_manifest_audio_path(item, dataset_root=dataset_root)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Manifest '{manifest_path}' line {line_idx} points to missing file: {path}"
            )
        resolved.append(path)
    return resolved


def _parse_csv_manifest(manifest_path: Path, *, dataset_root: Path | None) -> list[Path]:
    resolved: list[Path] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "path" not in reader.fieldnames:
            raise ValueError(
                f"CSV manifest '{manifest_path}' must include a 'path' column."
            )

        for row_idx, row in enumerate(reader, start=2):
            raw_path = str(row.get("path", "")).strip()
            if not raw_path:
                raise ValueError(
                    f"CSV manifest '{manifest_path}' row {row_idx} has empty 'path'."
                )
            path = _resolve_manifest_audio_path(raw_path, dataset_root=dataset_root)
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(
                    f"Manifest '{manifest_path}' row {row_idx} points to missing file: {path}"
                )
            resolved.append(path)
    return resolved


def load_audio_paths_from_manifests(
    manifest_paths: list[str] | list[Path],
    *,
    dataset_root: str | Path | None,
    deduplicate: bool = False,
) -> list[Path]:
    """Load and validate audio paths from .txt/.csv manifests.

    Relative entries are resolved against dataset_root.
    """
    if len(manifest_paths) == 0:
        raise ValueError("manifest_paths must include at least one path.")

    root = Path(dataset_root).resolve() if dataset_root is not None else None
    collected: list[Path] = []
    for manifest_like in manifest_paths:
        manifest_path = Path(manifest_like).resolve()
        if not manifest_path.exists() or not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        suffix = manifest_path.suffix.lower()
        if suffix == ".txt":
            items = _parse_txt_manifest(manifest_path, dataset_root=root)
        elif suffix == ".csv":
            items = _parse_csv_manifest(manifest_path, dataset_root=root)
        else:
            raise ValueError(
                f"Unsupported manifest extension '{suffix}' for '{manifest_path}'. "
                "Supported: .txt, .csv"
            )

        if len(items) == 0:
            raise ValueError(f"Manifest '{manifest_path}' produced no audio files.")
        collected.extend(items)

    if len(collected) == 0:
        raise ValueError("No audio files found from manifests.")

    if deduplicate:
        # Keep deterministic ordering while deduplicating across manifests.
        return sorted({p.resolve() for p in collected})

    # Preserve manifest order and duplicates to support intentional oversampling.
    return [p.resolve() for p in collected]


def preflight_validate_audio_file(
    file_path: str | Path,
    *,
    expected_sample_rate: int,
    resample_if_needed: bool,
    min_duration_samples: int | None = None,
    silence_threshold: float | None = None,
    max_silence_fraction: float | None = None,
    clipping_threshold: float | None = None,
    max_clipping_fraction: float | None = None,
) -> None:
    """Strictly validate an audio file before training.

    Raises an exception on any decode or configured quality violation.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode audio file '{path}' during preflight.") from exc

    audio = torch.from_numpy(waveform).transpose(0, 1).contiguous()
    if audio.ndim != 2:
        raise ValueError(f"Expected decoded audio shape [C, T], got {tuple(audio.shape)} for '{path}'.")
    if audio.shape[0] <= 0 or audio.shape[1] <= 0:
        raise ValueError(f"Decoded audio has invalid shape {tuple(audio.shape)} for '{path}'.")
    if not torch.isfinite(audio).all():
        raise ValueError(f"Decoded audio contains NaN/Inf values for '{path}'.")

    sample_rate_i = int(sample_rate)
    if sample_rate_i != int(expected_sample_rate) and not bool(resample_if_needed):
        raise ValueError(
            f"Unexpected sample rate {sample_rate_i} in '{path}'. Expected {int(expected_sample_rate)}."
        )

    if min_duration_samples is not None and int(audio.shape[-1]) < int(min_duration_samples):
        raise ValueError(
            f"Audio '{path}' shorter than required min_duration_samples: "
            f"{int(audio.shape[-1])} < {int(min_duration_samples)}"
        )

    if silence_threshold is not None and max_silence_fraction is not None:
        silence_mask = audio.abs() <= float(silence_threshold)
        silence_fraction = float(silence_mask.float().mean().item())
        if silence_fraction > float(max_silence_fraction):
            raise ValueError(
                f"Audio '{path}' exceeded max_silence_fraction: "
                f"{silence_fraction:.6f} > {float(max_silence_fraction):.6f}"
            )

    if clipping_threshold is not None and max_clipping_fraction is not None:
        clipping_mask = audio.abs() >= float(clipping_threshold)
        clipping_fraction = float(clipping_mask.float().mean().item())
        if clipping_fraction > float(max_clipping_fraction):
            raise ValueError(
                f"Audio '{path}' exceeded max_clipping_fraction: "
                f"{clipping_fraction:.6f} > {float(max_clipping_fraction):.6f}"
            )


class WaveformDataset(Dataset[dict[str, torch.Tensor | str]]):
    """Load fixed-length waveform segments via partial reading on .wav/.flac files."""

    def __init__(
        self,
        file_paths: list[str] | list[Path],
        sample_rate: int,
        segment_num_samples: int,
        random_crop: bool = True,
        resample_if_needed: bool = True,
        channel_mode: str = "mono",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if segment_num_samples <= 0:
            raise ValueError("segment_num_samples must be positive.")
        if len(file_paths) == 0:
            raise ValueError("WaveformDataset received no files.")

        self.file_paths = [Path(p) for p in file_paths]
        unsupported = [
            p for p in self.file_paths if p.suffix.lower() not in _SUPPORTED_PARTIAL_READ_EXTENSIONS
        ]
        if unsupported:
            preview = ", ".join(str(p) for p in unsupported[:5])
            raise AssertionError(
                "WaveformDataset partial reading only supports "
                f"{sorted(_SUPPORTED_PARTIAL_READ_EXTENSIONS)}; "
                f"found {len(unsupported)} unsupported file(s): {preview}"
            )

        self.sample_rate = int(sample_rate)
        self.segment_num_samples = int(segment_num_samples)
        self.random_crop = bool(random_crop)
        self.resample_if_needed = bool(resample_if_needed)
        normalized_channel_mode = str(channel_mode).strip().lower()
        if normalized_channel_mode not in {"mono", "stereo"}:
            raise ValueError(
                "channel_mode must be 'mono' or 'stereo'. "
                f"Got '{channel_mode}'."
            )
        self.channel_mode = normalized_channel_mode

    def __len__(self) -> int:
        return len(self.file_paths)

    def _load_segment(self, file_path: Path) -> tuple[torch.Tensor, int]:
        try:
            with sf.SoundFile(str(file_path), mode="r") as audio_file:
                orig_sr = int(audio_file.samplerate)
                total_frames = int(audio_file.frames)
                if orig_sr <= 0 or total_frames <= 0:
                    raise ValueError(
                        f"Audio file '{file_path}' has invalid metadata: "
                        f"samplerate={orig_sr}, frames={total_frames}."
                    )

                needs_resample = orig_sr != self.sample_rate
                if needs_resample and not self.resample_if_needed:
                    raise ValueError(
                        f"Unexpected sample rate {orig_sr} in {file_path}. "
                        f"Expected {self.sample_rate}."
                    )

                if needs_resample:
                    core_frames = math.ceil(self.segment_num_samples * orig_sr / self.sample_rate)
                else:
                    core_frames = self.segment_num_samples

                if total_frames > core_frames:
                    max_start = total_frames - core_frames
                    start = random.randint(0, max_start) if (self.random_crop and max_start > 0) else 0
                    if needs_resample:
                        left_pad = min(start, _RESAMPLE_MARGIN_FRAMES)
                        right_pad = min(total_frames - (start + core_frames), _RESAMPLE_MARGIN_FRAMES)
                    else:
                        left_pad = 0
                        right_pad = 0
                    read_start = start - left_pad
                    frames_to_read = left_pad + core_frames + right_pad
                else:
                    read_start = 0
                    left_pad = 0
                    frames_to_read = total_frames

                if read_start > 0:
                    audio_file.seek(read_start)
                waveform = audio_file.read(
                    frames=frames_to_read,
                    dtype="float32",
                    always_2d=True,
                )
        except (ValueError, AssertionError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load audio file '{file_path}' with soundfile. "
                "Please ensure soundfile/libsndfile is installed and working."
            ) from exc

        audio = torch.from_numpy(waveform).transpose(0, 1).contiguous()
        if audio.ndim != 2:
            raise ValueError(f"Expected audio shape [C, T], got {tuple(audio.shape)} from {file_path}")

        channel_count = int(audio.shape[0])
        if channel_count <= 0:
            raise ValueError(f"Decoded audio has invalid channel count {channel_count} for '{file_path}'.")
        if self.channel_mode == "stereo" and channel_count not in {1, 2}:
            raise ValueError(
                "Stereo channel_mode requires decoded audio with 1 or 2 channels; "
                f"got {channel_count} channels for '{file_path}'."
            )

        if self.channel_mode == "mono" and channel_count > 1:
            audio = audio.mean(dim=0, keepdim=True)

        if needs_resample:
            audio = torchaudio.functional.resample(
                audio,
                orig_freq=orig_sr,
                new_freq=self.sample_rate,
            )
            if left_pad > 0:
                left_out = int(round(left_pad * self.sample_rate / orig_sr))
                max_trim = max(int(audio.shape[-1]) - self.segment_num_samples, 0)
                trim = min(left_out, max_trim)
                if trim > 0:
                    audio = audio[:, trim:]

        if self.channel_mode == "stereo" and channel_count == 1:
            audio = audio.repeat(2, 1)

        total = int(audio.shape[-1])
        target = self.segment_num_samples
        if total >= target:
            segment = audio[:, :target].contiguous()
            valid = target
        else:
            segment = F.pad(audio, (0, target - total))
            valid = total

        return segment, valid

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        path = self.file_paths[idx]
        segment, valid = self._load_segment(path)
        return {
            "audio": segment,
            "lengths": torch.tensor(valid, dtype=torch.long),
            "path": str(path),
        }
