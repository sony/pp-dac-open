"""Teacher load diagnostics helpers for training startup checks."""

from __future__ import annotations

from typing import Any


_RECONSTRUCTABLE_LOSS_BUFFER_SUFFIXES: tuple[str, ...] = (
    ".mel_transform.mel_scale.fb",
    ".mel_transform.spectrogram.window",
)


def collect_external_teacher_state_prefixes(module: Any) -> list[str]:
    """Return teacher subtrees that should be excluded from strict resume preflight."""
    if not hasattr(module, "state_dict"):
        return []

    prefixes = {
        f"{key.split('.teacher.', 1)[0]}.teacher."
        for key in module.state_dict().keys()
        if ".teacher." in key
    }
    return sorted(prefixes)


def collect_reconstructable_loss_state_prefixes(module: Any) -> list[str]:
    """Return known reconstructable loss-buffer keys to exclude from strict prefit.

    These buffers are deterministic frontend construction artifacts and should
    not be treated as persisted resume state requirements.
    """
    if not hasattr(module, "state_dict"):
        return []

    prefixes: set[str] = set()
    for key in module.state_dict().keys():
        for suffix in _RECONSTRUCTABLE_LOSS_BUFFER_SUFFIXES:
            if key.endswith(suffix):
                # Use exact-key prefix matching for narrow policy scope.
                prefixes.add(str(key))

    return sorted(prefixes)


def _iter_loss_modules(module: Any):
    for collection_name in ("losses", "generator_losses", "discriminator_losses"):
        collection = getattr(module, collection_name, None)
        if collection is None:
            continue
        losses = getattr(collection, "losses", None)
        if losses is None or not hasattr(losses, "items"):
            continue
        for loss_name, loss_module in losses.items():
            yield collection_name, str(loss_name), loss_module


def build_teacher_load_report(module: Any) -> dict[str, Any] | None:
    """Collect startup diagnostics for semantic teacher checkpoint loading."""
    teachers: list[dict[str, Any]] = []
    for collection_name, loss_name, loss_module in _iter_loss_modules(module):
        teacher = getattr(loss_module, "teacher", None)
        report = getattr(teacher, "checkpoint_load_report", None)
        if teacher is None or not isinstance(report, dict):
            continue
        teachers.append(
            {
                "collection": collection_name,
                "loss_name": loss_name,
                "teacher_state_prefix": f"{collection_name}.losses.{loss_name}.teacher.",
                **report,
            }
        )

    if not teachers:
        return None

    error_count = sum(1 for item in teachers if str(item.get("status", "")).lower() != "ok")
    return {
        "status": "ok" if error_count == 0 else "error",
        "teacher_count": len(teachers),
        "error_count": error_count,
        "teachers": teachers,
    }
