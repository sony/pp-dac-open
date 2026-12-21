"""Lightning datamodule for waveform codec training."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover - fallback for older environments
    import pytorch_lightning as pl

import torch
from torch.utils.data import DataLoader

from .dataset import WaveformDataset, list_audio_files, preflight_validate_audio_file


def _collate_waveform_batch(batch: list[dict]) -> dict:
    audio = torch.stack([item["audio"] for item in batch], dim=0)
    lengths = torch.stack([item["lengths"] for item in batch], dim=0)
    paths = [item["path"] for item in batch]
    return {"audio": audio, "lengths": lengths, "path": paths}


class WaveformDataModule(pl.LightningDataModule):
    """Minimal datamodule producing fixed-length waveform batches."""

    def __init__(
        self,
        train_roots: Sequence[str] | None,
        val_roots: Sequence[str] | None,
        sample_rate: int,
        segment_num_samples: int,
        batch_size: int,
        val_batch_size: int | None = None,
        val_segment_num_samples: int | None = None,
        train_files: Sequence[str] | None = None,
        val_files: Sequence[str] | None = None,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        val_split_ratio: float = 0.02,
        split_seed: int = 0,
        resample_if_needed: bool = True,
        channel_mode: str = "mono",
        preflight_check_audio: bool = True,
        preflight_min_duration_samples: int | None = None,
        preflight_silence_threshold: float | None = None,
        preflight_max_silence_fraction: float | None = None,
        preflight_clipping_threshold: float | None = None,
        preflight_max_clipping_fraction: float | None = None,
    ) -> None:
        super().__init__()
        has_train_roots = bool(train_roots)
        has_train_files = bool(train_files)
        if not (has_train_roots or has_train_files):
            raise ValueError("Provide either train_roots or train_files with at least one entry.")
        if not (0.0 <= val_split_ratio < 1.0):
            raise ValueError("val_split_ratio must be in [0.0, 1.0).")

        self.train_roots = list(train_roots) if train_roots is not None else []
        self.val_roots = list(val_roots) if val_roots is not None else None
        self.train_files = list(train_files) if train_files is not None else None
        self.val_files = list(val_files) if val_files is not None else None
        self.sample_rate = int(sample_rate)
        self.segment_num_samples = int(segment_num_samples)
        if self.segment_num_samples <= 0:
            raise ValueError("segment_num_samples must be > 0.")
        if val_segment_num_samples is not None and int(val_segment_num_samples) <= 0:
            raise ValueError("val_segment_num_samples must be > 0 when provided.")
        self.val_segment_num_samples = (
            int(val_segment_num_samples)
            if val_segment_num_samples is not None
            else self.segment_num_samples
        )
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0.")
        if val_batch_size is not None and int(val_batch_size) <= 0:
            raise ValueError("val_batch_size must be > 0 when provided.")
        self.val_batch_size = int(val_batch_size) if val_batch_size is not None else self.batch_size
        self.num_workers = int(num_workers)
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")
        self.prefetch_factor = int(prefetch_factor)
        if self.prefetch_factor <= 0:
            raise ValueError("prefetch_factor must be > 0.")
        self.val_split_ratio = float(val_split_ratio)
        self.split_seed = int(split_seed)
        self.resample_if_needed = bool(resample_if_needed)
        self.channel_mode = str(channel_mode).strip().lower()
        if self.channel_mode not in {"mono", "stereo"}:
            raise ValueError(
                "channel_mode must be 'mono' or 'stereo'. "
                f"Got '{channel_mode}'."
            )
        self.preflight_check_audio = bool(preflight_check_audio)
        self.preflight_min_duration_samples = (
            int(preflight_min_duration_samples)
            if preflight_min_duration_samples is not None
            else None
        )
        self.preflight_silence_threshold = (
            float(preflight_silence_threshold)
            if preflight_silence_threshold is not None
            else None
        )
        self.preflight_max_silence_fraction = (
            float(preflight_max_silence_fraction)
            if preflight_max_silence_fraction is not None
            else None
        )
        self.preflight_clipping_threshold = (
            float(preflight_clipping_threshold)
            if preflight_clipping_threshold is not None
            else None
        )
        self.preflight_max_clipping_fraction = (
            float(preflight_max_clipping_fraction)
            if preflight_max_clipping_fraction is not None
            else None
        )

        self.train_dataset: WaveformDataset | None = None
        self.val_dataset: WaveformDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self.train_files is not None:
            train_files = [Path(p) for p in self.train_files]
        else:
            missing_roots = [Path(root) for root in self.train_roots if not Path(root).exists()]
            if missing_roots:
                raise FileNotFoundError(
                    "train_roots contain missing directories: "
                    + ", ".join(str(p) for p in missing_roots)
                )
            train_files = list_audio_files(self.train_roots)
        if len(train_files) == 0:
            raise ValueError("No audio files found from train_files/train_roots.")

        if self.val_files is not None:
            val_files = [Path(p) for p in self.val_files]
        elif self.val_roots:
            missing_val_roots = [Path(root) for root in self.val_roots if not Path(root).exists()]
            if missing_val_roots:
                raise FileNotFoundError(
                    "val_roots contain missing directories: "
                    + ", ".join(str(p) for p in missing_val_roots)
                )
            val_files = list_audio_files(self.val_roots)
        else:
            val_count = int(round(len(train_files) * self.val_split_ratio))
            val_count = min(max(val_count, 1), max(len(train_files) - 1, 1))
            if len(train_files) == 1:
                val_count = 1

            generator = torch.Generator().manual_seed(self.split_seed)
            indices = torch.randperm(len(train_files), generator=generator).tolist()
            val_idx = set(indices[:val_count])
            val_files = [path for i, path in enumerate(train_files) if i in val_idx]
            train_files = [path for i, path in enumerate(train_files) if i not in val_idx]
            if len(train_files) == 0:
                train_files = val_files

        if self.preflight_check_audio:
            for idx, file_path in enumerate(train_files):
                try:
                    preflight_validate_audio_file(
                        file_path,
                        expected_sample_rate=self.sample_rate,
                        resample_if_needed=self.resample_if_needed,
                        min_duration_samples=self.preflight_min_duration_samples,
                        silence_threshold=self.preflight_silence_threshold,
                        max_silence_fraction=self.preflight_max_silence_fraction,
                        clipping_threshold=self.preflight_clipping_threshold,
                        max_clipping_fraction=self.preflight_max_clipping_fraction,
                    )
                except Exception as exc:
                    raise type(exc)(
                        f"Train preflight failed at index {idx} for '{file_path}': {exc}"
                    ) from exc

            for idx, file_path in enumerate(val_files):
                try:
                    preflight_validate_audio_file(
                        file_path,
                        expected_sample_rate=self.sample_rate,
                        resample_if_needed=self.resample_if_needed,
                        min_duration_samples=self.preflight_min_duration_samples,
                        silence_threshold=self.preflight_silence_threshold,
                        max_silence_fraction=self.preflight_max_silence_fraction,
                        clipping_threshold=self.preflight_clipping_threshold,
                        max_clipping_fraction=self.preflight_max_clipping_fraction,
                    )
                except Exception as exc:
                    raise type(exc)(
                        f"Validation preflight failed at index {idx} for '{file_path}': {exc}"
                    ) from exc

        self.train_dataset = WaveformDataset(
            file_paths=[str(p) for p in train_files],
            sample_rate=self.sample_rate,
            segment_num_samples=self.segment_num_samples,
            random_crop=True,
            resample_if_needed=self.resample_if_needed,
            channel_mode=self.channel_mode,
        )
        self.val_dataset = WaveformDataset(
            file_paths=[str(p) for p in val_files],
            sample_rate=self.sample_rate,
            segment_num_samples=self.val_segment_num_samples,
            random_crop=False,
            resample_if_needed=self.resample_if_needed,
            channel_mode=self.channel_mode,
        )

    def _loader_worker_kwargs(self) -> dict[str, object]:
        if self.num_workers <= 0:
            return {"num_workers": 0, "persistent_workers": False}
        return {
            "num_workers": self.num_workers,
            "persistent_workers": True,
            "prefetch_factor": self.prefetch_factor,
        }

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("DataModule.setup() must be called before train_dataloader().")

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            collate_fn=_collate_waveform_batch,
            **self._loader_worker_kwargs(),
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("DataModule.setup() must be called before val_dataloader().")

        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            collate_fn=_collate_waveform_batch,
            **self._loader_worker_kwargs(),
        )
