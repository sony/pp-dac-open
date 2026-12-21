"""Reproducibility helpers for training runs and regression tracking."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _safe_module_version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def get_git_commit_hash(project_root: Path) -> str | None:
    """Return git commit hash for project root, if available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            check=True,
            text=True,
        )
    except Exception:
        return None

    commit = result.stdout.strip()
    return commit or None


def collect_environment_summary() -> dict[str, Any]:
    """Collect a compact environment summary for reproducible runs."""

    return {
        "python_version": sys.version,
        "executable": sys.executable,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "libraries": {
            "torch": _safe_module_version("torch"),
            "torchaudio": _safe_module_version("torchaudio"),
            "lightning": _safe_module_version("lightning"),
            "pytorch_lightning": _safe_module_version("pytorch_lightning"),
            "wandb": _safe_module_version("wandb"),
            "yaml": _safe_module_version("yaml"),
        },
        "cuda": {
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }


def build_run_metadata(
    *,
    cfg_source: str,
    selected_profile: str | None,
    seed: int,
    project_root: Path,
) -> dict[str, Any]:
    """Create metadata payload required for Milestone F reproducibility."""

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_source": cfg_source,
        "selected_profile": selected_profile,
        "seed": int(seed),
        "git_commit_hash": get_git_commit_hash(project_root=project_root),
        "environment_summary": collect_environment_summary(),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
