"""Reconstruct manifest audio with bounded-memory chunkwise codec inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neural_codec.inference import enforce_num_samples
from neural_codec.data import load_audio_paths_from_manifests
from neural_codec.models.builders import build_codec
from scripts.infer_manifest_reconstruct import (
    _choose_device,
    _load_audio_for_inference,
    _load_json,
    _load_model_weights,
    _load_yaml,
    _resolve_path,
    _resolve_runtime_train_cfg,
    _to_output_path,
    _write_audio,
)

BoundaryPadMode = Literal["constant", "reflect", "replicate"]
InferenceDtype = Literal["float32", "bfloat16"]
WindowType = Literal[
    "rectangular",
    "hann",
    "hamming",
    "bartlett",
    "blackman",
    "kaiser",
]
ChunkProcessor = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class CodecLengthGeometry:
    """Sample/frame relationship for a codec with a fixed output-length bias."""

    hop_num_samples: int
    output_bias_num_samples: int

    def native_num_samples(self, num_frames: int) -> int:
        if num_frames <= 0:
            raise ValueError("num_frames must be positive.")
        return num_frames * self.hop_num_samples - self.output_bias_num_samples

    def is_native_num_samples(self, num_samples: int) -> bool:
        return (
            num_samples > 0
            and (num_samples + self.output_bias_num_samples) % self.hop_num_samples == 0
        )

    def nearest_native_num_samples(self, num_samples: int) -> tuple[int | None, int]:
        adjusted = num_samples + self.output_bias_num_samples
        lower_frames = adjusted // self.hop_num_samples
        upper_frames = math.ceil(adjusted / self.hop_num_samples)
        lower = self.native_num_samples(lower_frames) if lower_frames > 0 else None
        upper = self.native_num_samples(max(1, upper_frames))
        return lower, upper

    def require_native_num_samples(self, num_samples: int, *, name: str) -> None:
        if self.is_native_num_samples(num_samples):
            return
        lower, upper = self.nearest_native_num_samples(num_samples)
        raise ValueError(
            f"{name}={num_samples} is not a native codec length; expected N * "
            f"{self.hop_num_samples} - {self.output_bias_num_samples}. "
            f"Nearest valid lengths: lower={lower}, upper={upper}."
        )


@dataclass(frozen=True)
class OverlapSaveConfig:
    core_num_samples: int
    left_context_num_samples: int
    right_context_num_samples: int
    boundary_pad_mode: BoundaryPadMode = "constant"
    chunk_batch_size: int = 1

    def validate(self, geometry: CodecLengthGeometry) -> None:
        _require_positive(self.core_num_samples, "core_num_samples")
        _require_nonnegative(self.left_context_num_samples, "left_context_num_samples")
        _require_nonnegative(self.right_context_num_samples, "right_context_num_samples")
        _require_positive(self.chunk_batch_size, "chunk_batch_size")
        _require_pad_mode(self.boundary_pad_mode)
        if self.core_num_samples % geometry.hop_num_samples != 0:
            raise ValueError("core_num_samples must be divisible by the codec hop size.")
        if self.left_context_num_samples % geometry.hop_num_samples != 0:
            raise ValueError(
                "left_context_num_samples must be divisible by the codec hop size "
                "to preserve the global encoder phase."
            )
        geometry.require_native_num_samples(
            self.processing_num_samples,
            name="overlap-save processing length",
        )

    @property
    def processing_num_samples(self) -> int:
        return (
            self.left_context_num_samples
            + self.core_num_samples
            + self.right_context_num_samples
        )


@dataclass(frozen=True)
class OverlapAddConfig:
    window_num_samples: int
    overlap_num_samples: int
    window_type: WindowType = "hann"
    window_beta: float = 14.0
    boundary_pad_mode: BoundaryPadMode = "constant"
    chunk_batch_size: int = 1

    def validate(self, geometry: CodecLengthGeometry) -> None:
        _require_positive(self.window_num_samples, "window_num_samples")
        _require_nonnegative(self.overlap_num_samples, "overlap_num_samples")
        _require_positive(self.chunk_batch_size, "chunk_batch_size")
        _require_pad_mode(self.boundary_pad_mode)
        geometry.require_native_num_samples(
            self.window_num_samples,
            name="window_num_samples",
        )
        if self.overlap_num_samples >= self.window_num_samples:
            raise ValueError("overlap_num_samples must be smaller than window_num_samples.")
        if self.advance_num_samples % geometry.hop_num_samples != 0:
            raise ValueError(
                "window_num_samples - overlap_num_samples must be divisible by "
                "the codec hop size to preserve the global encoder phase."
            )
        if self.window_type not in {
            "rectangular",
            "hann",
            "hamming",
            "bartlett",
            "blackman",
            "kaiser",
        }:
            raise ValueError(f"Unsupported window_type '{self.window_type}'.")
        if self.window_type != "rectangular" and self.overlap_num_samples == 0:
            raise ValueError("A tapered window requires overlap_num_samples > 0.")

    @property
    def advance_num_samples(self) -> int:
        return self.window_num_samples - self.overlap_num_samples


def _require_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _require_nonnegative(value: int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _require_pad_mode(mode: str) -> None:
    if mode not in {"constant", "reflect", "replicate"}:
        raise ValueError(f"Unsupported boundary_pad_mode '{mode}'.")


def _extract_with_padding(
    audio: torch.Tensor,
    *,
    start: int,
    num_samples: int,
    mode: BoundaryPadMode,
) -> torch.Tensor:
    if audio.ndim != 2:
        raise ValueError(f"Expected audio shape [C, T], got {tuple(audio.shape)}.")
    total_num_samples = int(audio.shape[-1])
    if total_num_samples <= 0:
        raise ValueError("Cannot chunk empty audio.")

    positions = torch.arange(start, start + num_samples, device=audio.device)
    if mode == "constant":
        valid = (positions >= 0) & (positions < total_num_samples)
        indices = positions.clamp(0, total_num_samples - 1)
        chunk = audio.index_select(-1, indices)
        return chunk * valid.to(dtype=audio.dtype).unsqueeze(0)
    if mode == "replicate" or total_num_samples == 1:
        indices = positions.clamp(0, total_num_samples - 1)
        return audio.index_select(-1, indices)

    period = 2 * (total_num_samples - 1)
    reflected = torch.remainder(positions, period)
    indices = torch.where(reflected < total_num_samples, reflected, period - reflected)
    return audio.index_select(-1, indices)


def _make_window(config: OverlapAddConfig, *, dtype: torch.dtype) -> torch.Tensor:
    length = config.window_num_samples
    if config.window_type == "rectangular":
        return torch.ones(length, dtype=dtype)
    if config.window_type == "hann":
        return torch.hann_window(length, periodic=False, dtype=dtype)
    if config.window_type == "hamming":
        return torch.hamming_window(length, periodic=False, dtype=dtype)
    if config.window_type == "bartlett":
        return torch.bartlett_window(length, periodic=False, dtype=dtype)
    if config.window_type == "blackman":
        return torch.blackman_window(length, periodic=False, dtype=dtype)
    return torch.kaiser_window(
        length,
        periodic=False,
        beta=config.window_beta,
        dtype=dtype,
    )


def _process_in_batches(
    chunks: list[torch.Tensor],
    *,
    process_batch: ChunkProcessor,
    chunk_batch_size: int,
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for offset in range(0, len(chunks), chunk_batch_size):
        batch = torch.stack(chunks[offset : offset + chunk_batch_size], dim=0)
        reconstructed = process_batch(batch)
        if reconstructed.shape != batch.shape:
            raise ValueError(
                "Chunk processor must preserve [B, C, T] shape; "
                f"got input={tuple(batch.shape)} output={tuple(reconstructed.shape)}."
            )
        outputs.extend(reconstructed.detach().cpu().unbind(dim=0))
    return outputs


def overlap_save(
    audio: torch.Tensor,
    *,
    process_batch: ChunkProcessor,
    geometry: CodecLengthGeometry,
    config: OverlapSaveConfig,
) -> torch.Tensor:
    """Reconstruct non-overlapping cores from chunks carrying boundary context."""
    config.validate(geometry)
    if audio.ndim != 2 or audio.shape[-1] <= 0:
        raise ValueError(f"Expected nonempty audio shape [C, T], got {tuple(audio.shape)}.")

    total_num_samples = int(audio.shape[-1])
    core_starts = list(range(0, total_num_samples, config.core_num_samples))
    chunks = [
        _extract_with_padding(
            audio,
            start=core_start - config.left_context_num_samples,
            num_samples=config.processing_num_samples,
            mode=config.boundary_pad_mode,
        )
        for core_start in core_starts
    ]
    reconstructed_chunks = _process_in_batches(
        chunks,
        process_batch=process_batch,
        chunk_batch_size=config.chunk_batch_size,
    )

    cores: list[torch.Tensor] = []
    for core_start, reconstructed in zip(core_starts, reconstructed_chunks, strict=True):
        retained_num_samples = min(
            config.core_num_samples,
            total_num_samples - core_start,
        )
        core_end = config.left_context_num_samples + retained_num_samples
        cores.append(reconstructed[:, config.left_context_num_samples : core_end])
    return torch.cat(cores, dim=-1)


def overlap_add(
    audio: torch.Tensor,
    *,
    process_batch: ChunkProcessor,
    geometry: CodecLengthGeometry,
    config: OverlapAddConfig,
) -> torch.Tensor:
    """Reconstruct overlapping chunks and combine them with normalized windows."""
    config.validate(geometry)
    if audio.ndim != 2 or audio.shape[-1] <= 0:
        raise ValueError(f"Expected nonempty audio shape [C, T], got {tuple(audio.shape)}.")

    total_num_samples = int(audio.shape[-1])
    chunk_starts = list(range(0, total_num_samples, config.advance_num_samples))
    chunks = [
        _extract_with_padding(
            audio,
            start=chunk_start,
            num_samples=config.window_num_samples,
            mode=config.boundary_pad_mode,
        )
        for chunk_start in chunk_starts
    ]
    reconstructed_chunks = _process_in_batches(
        chunks,
        process_batch=process_batch,
        chunk_batch_size=config.chunk_batch_size,
    )

    accumulator = torch.zeros_like(audio, dtype=torch.float32, device="cpu")
    weight_sum = torch.zeros(total_num_samples, dtype=torch.float32)
    base_window = _make_window(config, dtype=torch.float32)
    for index, (chunk_start, reconstructed) in enumerate(
        zip(chunk_starts, reconstructed_chunks, strict=True)
    ):
        retained_num_samples = min(
            config.window_num_samples,
            total_num_samples - chunk_start,
        )
        window = base_window[:retained_num_samples].clone()
        if index == 0:
            window[: min(config.advance_num_samples, retained_num_samples)] = 1.0
        if chunk_start + config.window_num_samples >= total_num_samples:
            window[min(config.overlap_num_samples, retained_num_samples) :] = 1.0

        output_slice = slice(chunk_start, chunk_start + retained_num_samples)
        accumulator[:, output_slice] += (
            reconstructed[:, :retained_num_samples].float() * window.unsqueeze(0)
        )
        weight_sum[output_slice] += window

    if not bool(torch.isfinite(weight_sum).all().item()):
        raise RuntimeError("Overlap-add produced non-finite normalization weights.")
    uncovered = weight_sum <= torch.finfo(weight_sum.dtype).eps
    if bool(uncovered.any().item()):
        first_uncovered = int(torch.nonzero(uncovered, as_tuple=False)[0].item())
        raise RuntimeError(
            "Window and overlap leave output samples uncovered; "
            f"first uncovered sample={first_uncovered}."
        )
    return accumulator / weight_sum.unsqueeze(0)


def _autocast_context(device: torch.device, inference_dtype: InferenceDtype):
    if inference_dtype == "float32":
        return nullcontext()
    if inference_dtype != "bfloat16":
        raise ValueError(f"Unsupported inference_dtype '{inference_dtype}'.")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def make_codec_chunk_processor(
    model: torch.nn.Module,
    *,
    device: torch.device,
    inference_dtype: InferenceDtype = "float32",
) -> ChunkProcessor:
    """Create a processor that performs codec encode/decode on fixed-size chunks."""

    def process_batch(batch: torch.Tensor) -> torch.Tensor:
        target_num_samples = int(batch.shape[-1])
        device_batch = batch.to(device=device, non_blocking=True)
        lengths = torch.full(
            (device_batch.shape[0],),
            target_num_samples,
            dtype=torch.long,
            device=device,
        )
        with torch.inference_mode(), _autocast_context(device, inference_dtype):
            codes, _ = model.encode_audio(device_batch, lengths=lengths)
            reconstructed, _ = model.decode_codes(codes, lengths=lengths)
        return enforce_num_samples(
            reconstructed,
            target_num_samples=target_num_samples,
            mode="crop_or_pad",
        ).detach().float().cpu()

    return process_batch


def probe_codec_length_geometry(
    model: torch.nn.Module,
    *,
    device: torch.device,
) -> CodecLengthGeometry:
    """Measure the codec's frame hop and decoded output-length bias."""
    encoder_hop = int(model.encoder.hop_size)
    decoder_hop = int(model.decoder.hop_size)
    if encoder_hop != decoder_hop:
        raise ValueError(
            f"Encoder/decoder hop mismatch: encoder={encoder_hop}, decoder={decoder_hop}."
        )
    input_channels = int(model.encoder.input_channels)
    probe = torch.zeros(1, input_channels, 2 * encoder_hop, device=device)
    lengths = torch.tensor([probe.shape[-1]], dtype=torch.long, device=device)
    with torch.inference_mode():
        codes, _ = model.encode_audio(probe, lengths=lengths)
        reconstructed, _ = model.decode_codes(codes, lengths=lengths)
    num_frames = int(codes.shape[-1])
    output_bias = num_frames * encoder_hop - int(reconstructed.shape[-1])
    geometry = CodecLengthGeometry(
        hop_num_samples=encoder_hop,
        output_bias_num_samples=output_bias,
    )
    if num_frames <= 0 or output_bias < 0 or output_bias >= encoder_hop:
        raise ValueError(
            "Could not infer a valid codec sample/frame geometry: "
            f"frames={num_frames}, output={reconstructed.shape[-1]}, geometry={asdict(geometry)}."
        )
    return geometry


def _build_strategy_config(
    args: argparse.Namespace,
    geometry: CodecLengthGeometry,
) -> OverlapSaveConfig | OverlapAddConfig:
    if args.strategy == "overlap-save":
        if any(
            value is not None
            for value in (
                args.window_num_samples,
                args.overlap_num_samples,
                args.window_type,
                args.window_beta,
            )
        ):
            raise ValueError("Overlap-add arguments cannot be used with --strategy overlap-save.")
        config = OverlapSaveConfig(
            core_num_samples=(
                args.core_num_samples if args.core_num_samples is not None else 480000
            ),
            left_context_num_samples=(
                args.left_context_num_samples
                if args.left_context_num_samples is not None
                else 48000
            ),
            right_context_num_samples=(
                args.right_context_num_samples
                if args.right_context_num_samples is not None
                else 47996
            ),
            boundary_pad_mode=args.boundary_pad_mode,
            chunk_batch_size=args.chunk_batch_size,
        )
    else:
        if any(
            value is not None
            for value in (
                args.core_num_samples,
                args.left_context_num_samples,
                args.right_context_num_samples,
            )
        ):
            raise ValueError("Overlap-save arguments cannot be used with --strategy overlap-add.")
        config = OverlapAddConfig(
            window_num_samples=(
                args.window_num_samples if args.window_num_samples is not None else 959996
            ),
            overlap_num_samples=(
                args.overlap_num_samples
                if args.overlap_num_samples is not None
                else 47996
            ),
            window_type=args.window_type or "hann",
            window_beta=args.window_beta if args.window_beta is not None else 14.0,
            boundary_pad_mode=args.boundary_pad_mode,
            chunk_batch_size=args.chunk_batch_size,
        )
    config.validate(geometry)
    return config


def _num_chunks(
    num_samples: int,
    config: OverlapSaveConfig | OverlapAddConfig,
) -> int:
    advance = (
        config.core_num_samples
        if isinstance(config, OverlapSaveConfig)
        else config.advance_num_samples
    )
    return math.ceil(num_samples / advance)


def _reconstruct_track(
    audio: torch.Tensor,
    *,
    process_batch: ChunkProcessor,
    geometry: CodecLengthGeometry,
    config: OverlapSaveConfig | OverlapAddConfig,
) -> torch.Tensor:
    if isinstance(config, OverlapSaveConfig):
        return overlap_save(
            audio,
            process_batch=process_batch,
            geometry=geometry,
            config=config,
        )
    return overlap_add(
        audio,
        process_batch=process_batch,
        geometry=geometry,
        config=config,
    )


def _assert_compatible_output_dir(
    output_dir: Path,
    *,
    expected_info: dict[str, Any],
    allow_mixed_configs: bool,
) -> None:
    info_path = output_dir / "chunkwise_inference_info.json"
    if allow_mixed_configs:
        return
    if info_path.exists():
        existing = _load_json(info_path)
        if existing != expected_info:
            raise RuntimeError(
                "Output directory contains a different chunkwise inference configuration. "
                "Choose another output directory or pass --allow-mixed-configs."
            )
        return

    contains_audio = any(output_dir.rglob("*.flac")) or any(output_dir.rglob("*.wav"))
    if contains_audio:
        raise RuntimeError(
            "Output directory already contains audio without chunkwise configuration metadata. "
            "Choose another output directory or pass --allow-mixed-configs."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct manifest audio with overlap-save or overlap-add chunking"
    )
    parser.add_argument("--manifest-path", type=str, required=True)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--resolved-config", type=str, default=None)
    parser.add_argument("--train-config", type=str, default=None)
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--output-format", type=str, default="flac", choices=["flac", "wav"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--inference-dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16"],
    )
    parser.add_argument("--chunk-batch-size", type=int, default=1)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument("--channel-mode", type=str, default=None, choices=["mono", "stereo"])
    parser.add_argument("--resample-if-needed", type=str, default=None, choices=["true", "false"])
    parser.add_argument("--append-ckpt-step-subdir", action="store_true")
    parser.add_argument("--allow-mixed-configs", action="store_true")
    parser.add_argument(
        "--weights",
        type=str,
        default="auto",
        choices=["auto", "ema", "raw"],
        help="Generator weights to load: 'auto' uses EMA if available, 'ema' requires EMA, 'raw' forces raw weights.",
    )
    parser.add_argument(
        "--boundary-pad-mode",
        type=str,
        default="constant",
        choices=["constant", "reflect", "replicate"],
    )
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=["overlap-save", "overlap-add"],
    )

    overlap_save_group = parser.add_argument_group("overlap-save")
    overlap_save_group.add_argument("--core-num-samples", type=int, default=None)
    overlap_save_group.add_argument("--left-context-num-samples", type=int, default=None)
    overlap_save_group.add_argument("--right-context-num-samples", type=int, default=None)

    overlap_add_group = parser.add_argument_group("overlap-add")
    overlap_add_group.add_argument("--window-num-samples", type=int, default=None)
    overlap_add_group.add_argument("--overlap-num-samples", type=int, default=None)
    overlap_add_group.add_argument(
        "--window-type",
        type=str,
        default=None,
        choices=["rectangular", "hann", "hamming", "bartlett", "blackman", "kaiser"],
    )
    overlap_add_group.add_argument("--window-beta", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_files is not None and args.max_files <= 0:
        raise ValueError("--max-files must be positive when provided.")

    train_cfg, cfg_source = _resolve_runtime_train_cfg(
        resolved_config_path=args.resolved_config,
        train_config_path=args.train_config,
    )
    data_cfg = dict(train_cfg.get("data", {}))
    model_config_rel = train_cfg.get("model_config")
    if not isinstance(model_config_rel, str):
        raise ValueError("Train config must include string key 'model_config'.")

    model_cfg = _load_yaml(_resolve_path(model_config_rel))
    model = build_codec(model_cfg)
    checkpoint_global_step, weights_used = _load_model_weights(
        model,
        args.checkpoint_path,
        weights=args.weights,
    )
    device = _choose_device(args.device)
    model = model.to(device)
    model.eval()

    geometry = probe_codec_length_geometry(model, device=device)
    strategy_config = _build_strategy_config(args, geometry)
    process_batch = make_codec_chunk_processor(
        model,
        device=device,
        inference_dtype=args.inference_dtype,
    )

    sample_rate = (
        int(args.sample_rate)
        if args.sample_rate is not None
        else int(data_cfg.get("sample_rate", 44100))
    )
    channel_mode = (
        str(args.channel_mode).strip().lower()
        if args.channel_mode is not None
        else str(data_cfg.get("channel_mode", "mono")).strip().lower()
    )
    if channel_mode not in {"mono", "stereo"}:
        raise ValueError(f"channel_mode must be mono/stereo, got '{channel_mode}'.")
    if args.resample_if_needed is not None:
        resample_if_needed = args.resample_if_needed.lower() == "true"
    else:
        resample_if_needed = bool(data_cfg.get("resample_if_needed", True))

    dataset_root = args.dataset_root if args.dataset_root is not None else data_cfg.get("dataset_root")
    dataset_root_path = _resolve_path(str(dataset_root)) if dataset_root is not None else None
    manifest_path = _resolve_path(args.manifest_path)
    all_inputs = load_audio_paths_from_manifests([manifest_path], dataset_root=dataset_root_path)
    if args.max_files is not None:
        all_inputs = all_inputs[: args.max_files]

    checkpoint_path = str(_resolve_path(args.checkpoint_path))
    base_output_dir = _resolve_path(args.output_dir)
    output_dir = base_output_dir
    if args.append_ckpt_step_subdir and checkpoint_global_step is not None:
        output_dir = base_output_dir / f"step{checkpoint_global_step:08d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    chunkwise_info = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_global_step": checkpoint_global_step,
        "weights_requested": args.weights,
        "weights_used": weights_used,
        "strategy": args.strategy,
        "strategy_config": asdict(strategy_config),
        "geometry": asdict(geometry),
        "inference_dtype": args.inference_dtype,
        "sample_rate": sample_rate,
        "channel_mode": channel_mode,
    }
    _assert_compatible_output_dir(
        output_dir,
        expected_info=chunkwise_info,
        allow_mixed_configs=args.allow_mixed_configs,
    )
    with (output_dir / "chunkwise_inference_info.json").open("w", encoding="utf-8") as file:
        json.dump(chunkwise_info, file, indent=2, sort_keys=True)

    start_payload = {
        "event": "start",
        "total_inputs": len(all_inputs),
        "device": str(device),
        "manifest": str(manifest_path),
        "dataset_root": str(dataset_root_path) if dataset_root_path is not None else None,
        "output_dir": str(output_dir),
        **chunkwise_info,
    }
    print(json.dumps(start_payload, indent=2, sort_keys=True))

    processed = 0
    skipped = 0
    total_chunks = 0
    failures: list[dict[str, str]] = []
    start_time = time.time()
    for index, input_path in enumerate(all_inputs, start=1):
        output_path = _to_output_path(
            input_path,
            output_dir,
            dataset_root=dataset_root_path,
            output_format=args.output_format,
        )
        if args.skip_existing and output_path.exists():
            skipped += 1
            continue

        try:
            audio, original_num_samples = _load_audio_for_inference(
                input_path,
                sample_rate=sample_rate,
                resample_if_needed=resample_if_needed,
                channel_mode=channel_mode,
            )
            reconstructed = _reconstruct_track(
                audio,
                process_batch=process_batch,
                geometry=geometry,
                config=strategy_config,
            )
            reconstructed = enforce_num_samples(
                reconstructed,
                target_num_samples=original_num_samples,
                mode="crop_or_pad",
            )
            _write_audio(output_path, reconstructed, sample_rate=sample_rate)
            processed += 1
            total_chunks += _num_chunks(original_num_samples, strategy_config)
        except Exception as exc:
            failures.append(
                {
                    "input": str(input_path),
                    "output": str(output_path),
                    "error": str(exc),
                }
            )

        if index % 25 == 0:
            print(
                f"progress {index}/{len(all_inputs)} processed={processed} "
                f"skipped={skipped} failed={len(failures)} chunks={total_chunks}"
            )

    summary = {
        "config_source": cfg_source,
        "manifest_path": str(manifest_path),
        "dataset_root": str(dataset_root_path) if dataset_root_path is not None else None,
        "base_output_dir": str(base_output_dir),
        "output_dir": str(output_dir),
        "output_format": args.output_format,
        "device": str(device),
        "resample_if_needed": resample_if_needed,
        "total_inputs": len(all_inputs),
        "processed": processed,
        "skipped": skipped,
        "failed": len(failures),
        "total_chunks": total_chunks,
        "elapsed_seconds": time.time() - start_time,
        "failures": failures,
        **chunkwise_info,
    }
    with (output_dir / "inference_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()