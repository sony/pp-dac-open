"""Run batch reconstruction over a manifest using a trained checkpoint.

Example:
    /usr/bin/python3 scripts/infer_manifest_reconstruct.py \
      --resolved-config runs/baseline_44khz_512x_mono/resolved_config.json \
      --checkpoint-path runs/baseline_44khz_512x_mono/checkpoints/latest.ckpt \
      --manifest-path configs/data/manifests/joint-train-chunk_inflated_smoke512.txt \
      --output-dir runs/baseline_44khz_512x_mono/inference/joint-train-chunk_inflated_smoke512_latest \
      --device cuda --batch-size 8 --output-format flac --skip-existing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neural_codec.data import load_audio_paths_from_manifests
from neural_codec.inference import enforce_num_samples
from neural_codec.models.builders import build_codec
from neural_codec.training.ema import apply_ema_shadow_to_state_dict


@dataclass
class LoadedItem:
    input_path: Path
    output_path: Path
    audio: torch.Tensor
    length: int


def _resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected mapping YAML at {path}, got {type(loaded)!r}")
    return loaded


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected mapping JSON at {path}, got {type(loaded)!r}")
    return loaded


def _extract_global_step(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None

    global_step = payload.get("global_step")
    if isinstance(global_step, bool):
        return None
    if isinstance(global_step, int):
        return int(global_step)
    if isinstance(global_step, torch.Tensor) and global_step.numel() == 1:
        return int(global_step.detach().cpu().item())
    return None


def _load_model_weights(
    model: torch.nn.Module,
    checkpoint_path: str | None,
    *,
    weights: str = "auto",
) -> tuple[int | None, str]:
    if not checkpoint_path:
        return None, "raw"

    normalized_weights = str(weights).strip().lower()
    if normalized_weights not in {"auto", "ema", "raw"}:
        raise ValueError(f"Unsupported weights mode '{weights}'. Expected: auto/ema/raw.")

    payload = torch.load(_resolve_path(checkpoint_path), map_location="cpu")
    ckpt_global_step = _extract_global_step(payload)
    state_dict: dict[str, torch.Tensor]

    if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], dict):
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload and isinstance(payload["state_dict"], dict):
        raw_state = payload["state_dict"]
        # Lightning checkpoints can include non-model entries in state_dict
        # (for example counters) alongside keys prefixed with "model.".
        model_prefixed = {
            k[len("model.") :]: v
            for k, v in raw_state.items()
            if isinstance(k, str) and k.startswith("model.")
        }
        if model_prefixed:
            state_dict = model_prefixed
        else:
            state_dict = raw_state
    elif isinstance(payload, dict) and all(isinstance(v, torch.Tensor) for v in payload.values()):
        state_dict = payload
    else:
        raise ValueError("Unsupported checkpoint format for model loading.")

    ema_state = payload.get("ema_state_dict") if isinstance(payload, dict) else None
    has_ema = isinstance(ema_state, dict) and isinstance(ema_state.get("shadow_params"), dict)
    ema_ready = has_ema and (
        bool(ema_state.get("started", False)) or int(ema_state.get("num_updates", 0)) > 0
    )

    weights_used = "raw"
    if normalized_weights == "ema":
        if not has_ema:
            raise ValueError(
                f"Requested --weights ema, but checkpoint '{checkpoint_path}' does not contain 'ema_state_dict'."
            )
        state_dict = apply_ema_shadow_to_state_dict(state_dict, ema_state)
        weights_used = "ema"
    elif normalized_weights == "auto" and ema_ready:
        state_dict = apply_ema_shadow_to_state_dict(state_dict, ema_state)
        weights_used = "ema"

    model.load_state_dict(state_dict, strict=True)
    return ckpt_global_step, weights_used


def _choose_device(device_arg: str) -> torch.device:
    normalized = device_arg.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device_arg}'. Expected: auto/cpu/cuda.")


def _resolve_runtime_train_cfg(
    *,
    resolved_config_path: str | None,
    train_config_path: str | None,
) -> tuple[dict[str, Any], str]:
    if resolved_config_path is None and train_config_path is None:
        raise ValueError("Provide at least one of --resolved-config or --train-config.")

    if train_config_path is not None:
        cfg_path = _resolve_path(train_config_path)
        return _load_yaml(cfg_path), str(cfg_path)

    resolved_payload = _load_json(_resolve_path(str(resolved_config_path)))
    cfg = resolved_payload.get("config")
    if not isinstance(cfg, dict):
        raise TypeError("resolved_config.json must contain object key 'config'.")

    source = resolved_payload.get("config_source")
    return cfg, str(source) if isinstance(source, str) else str(_resolve_path(str(resolved_config_path)))


def _load_audio_for_inference(
    file_path: Path,
    *,
    sample_rate: int,
    resample_if_needed: bool,
    channel_mode: str,
) -> tuple[torch.Tensor, int]:
    try:
        waveform, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode audio '{file_path}'") from exc

    audio = torch.from_numpy(waveform).transpose(0, 1).contiguous()
    if audio.ndim != 2:
        raise ValueError(f"Expected [C, T], got {tuple(audio.shape)} for '{file_path}'.")

    channel_count = int(audio.shape[0])
    if channel_mode == "mono":
        if channel_count > 1:
            audio = audio.mean(dim=0, keepdim=True)
    elif channel_mode == "stereo":
        if channel_count == 1:
            audio = audio.repeat(2, 1)
        elif channel_count != 2:
            raise ValueError(
                "Stereo mode expects decoded audio with 1 or 2 channels; "
                f"got {channel_count} for '{file_path}'."
            )
    else:
        raise ValueError(f"Unsupported channel_mode '{channel_mode}'.")

    if int(sr) != int(sample_rate):
        if not resample_if_needed:
            raise ValueError(
                f"Sample-rate mismatch for '{file_path}': got {sr}, expected {sample_rate}."
            )
        audio = torchaudio.functional.resample(audio, orig_freq=int(sr), new_freq=int(sample_rate))

    return audio, int(audio.shape[-1])


def _to_output_path(
    input_path: Path,
    output_dir: Path,
    *,
    dataset_root: Path | None,
    output_format: str,
) -> Path:
    suffix = output_format.lower().lstrip(".")
    if dataset_root is not None:
        try:
            rel = input_path.resolve().relative_to(dataset_root.resolve())
        except ValueError:
            rel = Path("unrooted") / input_path.name
    else:
        rel = Path(input_path.name)

    return (output_dir / rel).with_suffix(f".{suffix}")


def _write_audio(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = audio.detach().cpu().clamp(min=-1.0, max=1.0)
    if clipped.ndim != 2:
        raise ValueError(f"Expected [C, T], got {tuple(clipped.shape)} while writing '{path}'.")

    if clipped.shape[0] == 1:
        payload = clipped[0].numpy()
    else:
        payload = clipped.transpose(0, 1).numpy()

    sf.write(str(path), payload, samplerate=int(sample_rate))


def _run_inference_batch(
    *,
    items: list[LoadedItem],
    model: torch.nn.Module,
    device: torch.device,
    sample_rate: int,
    failures: list[dict[str, str]],
) -> int:
    if len(items) == 0:
        return 0

    max_len = max(item.length for item in items)
    padded: list[torch.Tensor] = []
    lengths: list[int] = []

    for item in items:
        pad_right = max_len - item.length
        padded.append(F.pad(item.audio, (0, pad_right)) if pad_right > 0 else item.audio)
        lengths.append(item.length)

    audio = torch.stack(padded, dim=0).to(device=device, non_blocking=True)
    lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)

    with torch.inference_mode():
        codes, _ = model.encode_audio(audio, lengths=lengths_t)
        reconstructed, _ = model.decode_codes(codes, lengths=lengths_t)

    reconstructed_cpu = reconstructed.detach().cpu()
    processed = 0
    for idx, item in enumerate(items):
        try:
            target_len = int(lengths[idx])
            adjusted = enforce_num_samples(
                reconstructed_cpu[idx : idx + 1],
                target_num_samples=target_len,
                mode="crop_or_pad",
            )[0]
            _write_audio(item.output_path, adjusted, sample_rate=sample_rate)
            processed += 1
        except Exception as exc:
            failures.append(
                {
                    "input": str(item.input_path),
                    "output": str(item.output_path),
                    "error": str(exc),
                }
            )

    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruct manifest audio from a trained checkpoint")
    parser.add_argument("--manifest-path", type=str, required=True)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--resolved-config", type=str, default=None)
    parser.add_argument("--train-config", type=str, default=None)
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--output-format", type=str, default="flac", choices=["flac", "wav"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument("--channel-mode", type=str, default=None, choices=["mono", "stereo"])
    parser.add_argument("--resample-if-needed", type=str, default=None, choices=["true", "false"])
    parser.add_argument("--append-ckpt-step-subdir", action="store_true")
    parser.add_argument("--allow-mixed-checkpoints", action="store_true")
    parser.add_argument(
        "--weights",
        type=str,
        default="auto",
        choices=["auto", "ema", "raw"],
        help="Generator weights to load: 'auto' uses EMA if available, 'ema' requires EMA, 'raw' forces raw weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")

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
    ckpt_global_step, weights_used = _load_model_weights(
        model,
        args.checkpoint_path,
        weights=args.weights,
    )

    device = _choose_device(args.device)
    model = model.to(device)
    model.eval()

    sample_rate = int(args.sample_rate) if args.sample_rate is not None else int(data_cfg.get("sample_rate", 44100))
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
        all_inputs = all_inputs[: int(args.max_files)]

    base_output_dir = _resolve_path(args.output_dir)
    output_dir = base_output_dir
    if args.append_ckpt_step_subdir and ckpt_global_step is not None:
        output_dir = base_output_dir / f"step{int(ckpt_global_step):08d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_info_path = output_dir / "checkpoint_info.json"
    checkpoint_path_resolved = str(_resolve_path(args.checkpoint_path))
    checkpoint_info = {
        "checkpoint_path": checkpoint_path_resolved,
        "checkpoint_global_step": ckpt_global_step,
        "weights_used": weights_used,
    }
    if checkpoint_info_path.exists() and not args.allow_mixed_checkpoints:
        existing_info = _load_json(checkpoint_info_path)
        existing_step = existing_info.get("checkpoint_global_step")
        existing_path = existing_info.get("checkpoint_path")
        existing_weights = existing_info.get("weights_used", "raw")
        if (
            existing_step != ckpt_global_step
            or existing_path != checkpoint_path_resolved
            or existing_weights != weights_used
        ):
            raise RuntimeError(
                "Output directory already contains inference artifacts for a different checkpoint. "
                "Use --append-ckpt-step-subdir or --allow-mixed-checkpoints. "
                f"dir={output_dir} existing_step={existing_step} new_step={ckpt_global_step} "
                f"existing_weights={existing_weights} new_weights={weights_used}"
            )

    with checkpoint_info_path.open("w", encoding="utf-8") as f:
        json.dump(checkpoint_info, f, indent=2, sort_keys=True)

    failures: list[dict[str, str]] = []
    loaded_batch: list[LoadedItem] = []
    processed = 0
    skipped = 0

    start_t = time.time()
    total = len(all_inputs)

    print(
        json.dumps(
            {
                "event": "start",
                "total_inputs": total,
                "device": str(device),
                "batch_size": int(args.batch_size),
                "sample_rate": sample_rate,
                "channel_mode": channel_mode,
                "resample_if_needed": resample_if_needed,
                "manifest": str(manifest_path),
                "dataset_root": str(dataset_root_path) if dataset_root_path is not None else None,
                "checkpoint": checkpoint_path_resolved,
                "checkpoint_global_step": ckpt_global_step,
                "weights_requested": args.weights,
                "weights_used": weights_used,
                "output_dir": str(output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )

    for idx, input_path in enumerate(all_inputs, start=1):
        out_path = _to_output_path(
            input_path,
            output_dir,
            dataset_root=dataset_root_path,
            output_format=args.output_format,
        )

        if args.skip_existing and out_path.exists():
            skipped += 1
            if idx % 25 == 0:
                print(f"progress {idx}/{total} processed={processed} skipped={skipped} failed={len(failures)}")
            continue

        try:
            audio, length = _load_audio_for_inference(
                input_path,
                sample_rate=sample_rate,
                resample_if_needed=resample_if_needed,
                channel_mode=channel_mode,
            )
            loaded_batch.append(
                LoadedItem(
                    input_path=input_path,
                    output_path=out_path,
                    audio=audio,
                    length=length,
                )
            )
        except Exception as exc:
            failures.append(
                {
                    "input": str(input_path),
                    "output": str(out_path),
                    "error": str(exc),
                }
            )

        if len(loaded_batch) >= args.batch_size:
            processed += _run_inference_batch(
                items=loaded_batch,
                model=model,
                device=device,
                sample_rate=sample_rate,
                failures=failures,
            )
            loaded_batch = []

        if idx % 25 == 0:
            print(f"progress {idx}/{total} processed={processed} skipped={skipped} failed={len(failures)}")

    if len(loaded_batch) > 0:
        processed += _run_inference_batch(
            items=loaded_batch,
            model=model,
            device=device,
            sample_rate=sample_rate,
            failures=failures,
        )

    elapsed = time.time() - start_t
    summary = {
        "config_source": cfg_source,
        "manifest_path": str(manifest_path),
        "dataset_root": str(dataset_root_path) if dataset_root_path is not None else None,
        "checkpoint_path": checkpoint_path_resolved,
        "checkpoint_global_step": ckpt_global_step,
        "weights_requested": args.weights,
        "weights_used": weights_used,
        "base_output_dir": str(base_output_dir),
        "output_dir": str(output_dir),
        "output_format": args.output_format,
        "device": str(device),
        "batch_size": int(args.batch_size),
        "sample_rate": sample_rate,
        "channel_mode": channel_mode,
        "resample_if_needed": resample_if_needed,
        "total_inputs": total,
        "processed": processed,
        "skipped": skipped,
        "failed": len(failures),
        "elapsed_seconds": elapsed,
        "failures": failures,
    }

    summary_path = output_dir / "inference_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
