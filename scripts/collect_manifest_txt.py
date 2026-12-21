"""Collect relative audio paths under a dataset root into a .txt manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neural_codec.data.dataset import list_audio_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively collect audio files and write a relative-path .txt manifest."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        required=True,
        help="Root directory to scan for audio files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output .txt manifest path.",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=".wav,.flac,.mp3,.ogg,.m4a",
        help="Comma-separated list of file extensions to include.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args()


def _parse_extensions(raw: str) -> tuple[str, ...]:
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError("At least one extension must be provided.")
    normalized = [item if item.startswith(".") else f".{item}" for item in items]
    return tuple(normalized)


def collect_relative_audio_paths(dataset_root: Path, *, extensions: tuple[str, ...]) -> list[str]:
    audio_files = list_audio_files([str(dataset_root)], extensions=extensions)
    if len(audio_files) == 0:
        raise ValueError(f"No audio files found under dataset root: {dataset_root}")

    rel_paths = [path.resolve().relative_to(dataset_root.resolve()).as_posix() for path in audio_files]
    return sorted(rel_paths)


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist or is not a directory: {dataset_root}")

    output_path = Path(args.output).resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output manifest already exists: {output_path}. Pass --overwrite to replace it."
        )
    if output_path.suffix.lower() != ".txt":
        raise ValueError(f"Output path must end with .txt: {output_path}")

    extensions = _parse_extensions(args.extensions)
    rel_paths = collect_relative_audio_paths(dataset_root, extensions=extensions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(rel_paths) + "\n", encoding="utf-8")

    print(f"Wrote {len(rel_paths)} entries to {output_path}")


if __name__ == "__main__":
    main()
