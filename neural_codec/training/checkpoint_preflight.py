"""Checkpoint resume preflight checks for strict continuation semantics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from neural_codec.utils import write_json


def _normalize_prefixes(prefixes: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for item in prefixes:
        prefix = str(item).strip()
        if prefix:
            normalized.append(prefix)
    return tuple(normalized)


def _matches_any_prefix(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(key.startswith(prefix) for prefix in prefixes)


def _filter_state_keys(keys: set[str], excluded_prefixes: tuple[str, ...]) -> tuple[set[str], list[str]]:
    filtered: set[str] = set()
    excluded: list[str] = []
    for key in keys:
        if _matches_any_prefix(key, excluded_prefixes):
            excluded.append(key)
            continue
        filtered.add(key)
    return filtered, sorted(excluded)


def _normalize_prefix_groups(prefix_groups: Mapping[str, Sequence[str]] | None) -> dict[str, tuple[str, ...]]:
    if not isinstance(prefix_groups, Mapping):
        return {}
    normalized: dict[str, tuple[str, ...]] = {}
    for raw_group_name, raw_prefixes in prefix_groups.items():
        group_name = str(raw_group_name).strip()
        if not group_name:
            continue
        prefixes = _normalize_prefixes(raw_prefixes)
        if prefixes:
            normalized[group_name] = prefixes
    return normalized


def _collect_excluded_keys_by_group(
    *,
    keys: set[str],
    prefix_groups: Mapping[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {group: [] for group in prefix_groups}
    for key in sorted(keys):
        for group_name, prefixes in prefix_groups.items():
            if _matches_any_prefix(key, prefixes):
                grouped[group_name].append(key)
                break
    return grouped


def _state_key_namespace_counts(keys: list[str], depth: int = 3) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key in keys:
        namespace = ".".join(key.split(".")[:depth]) if "." in key else key
        counts[namespace] = counts.get(namespace, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _extract_lightning_module_state_dict(payload: Any) -> dict[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            "Strict state restore preflight requires mapping checkpoint payload."
        )
    raw_state = payload.get("state_dict")
    if not isinstance(raw_state, Mapping):
        raise TypeError(
            "Strict state restore preflight requires checkpoint['state_dict'] mapping."
        )

    state_dict: dict[str, Tensor] = {}
    for key, value in raw_state.items():
        if not isinstance(key, str):
            raise TypeError(f"checkpoint['state_dict'] contains non-string key: {key!r}")
        if not isinstance(value, Tensor):
            raise TypeError(
                f"checkpoint['state_dict'][{key!r}] must be torch.Tensor, got {type(value)!r}."
            )
        state_dict[key] = value
    return state_dict


def validate_strict_resume_state_checkpoint(
    *,
    checkpoint_path: Path,
    expect_manual_optimization: bool,
) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(
            "Strict state restore requires a mapping checkpoint payload with optimizer/scheduler state."
        )

    optimizer_states = payload.get("optimizer_states")
    if not isinstance(optimizer_states, list) or len(optimizer_states) == 0:
        raise ValueError(
            "Strict state restore requires non-empty checkpoint 'optimizer_states'."
        )

    if expect_manual_optimization and len(optimizer_states) < 2:
        raise ValueError(
            "Strict state restore in manual optimization requires at least 2 optimizer states "
            "(generator + discriminator)."
        )

    lr_schedulers = payload.get("lr_schedulers")
    if not isinstance(lr_schedulers, list) or len(lr_schedulers) == 0:
        raise ValueError(
            "Strict state restore requires non-empty checkpoint 'lr_schedulers'."
        )


def preflight_strict_resume_state_restore(
    *,
    module: nn.Module,
    checkpoint_path: Path,
    allow_missing_target_prefixes: Sequence[str],
    exclude_state_prefixes: Sequence[str] = (),
    exclude_state_prefix_groups: Mapping[str, Sequence[str]] | None = None,
    output_dir: Path,
    report_filename: str,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    source_state = _extract_lightning_module_state_dict(payload)
    target_state = module.state_dict()

    source_keys_all = set(source_state.keys())
    target_keys_all = set(target_state.keys())

    raw_allow_missing_prefixes = _normalize_prefixes(allow_missing_target_prefixes)
    raw_exclude_prefix_groups = _normalize_prefix_groups(exclude_state_prefix_groups)
    raw_exclude_prefixes = _normalize_prefixes(
        tuple(exclude_state_prefixes)
        + tuple(prefix for prefixes in raw_exclude_prefix_groups.values() for prefix in prefixes)
    )
    effective_allow_missing_prefixes = set(raw_allow_missing_prefixes)
    for prefix in raw_allow_missing_prefixes:
        if not prefix.startswith("model."):
            effective_allow_missing_prefixes.add(f"model.{prefix}")
    effective_allow_missing_tuple = _normalize_prefixes(tuple(sorted(effective_allow_missing_prefixes)))

    source_keys, excluded_source_keys = _filter_state_keys(source_keys_all, raw_exclude_prefixes)
    target_keys, excluded_target_keys = _filter_state_keys(target_keys_all, raw_exclude_prefixes)
    excluded_source_keys_by_group = _collect_excluded_keys_by_group(
        keys=set(excluded_source_keys),
        prefix_groups=raw_exclude_prefix_groups,
    )
    excluded_target_keys_by_group = _collect_excluded_keys_by_group(
        keys=set(excluded_target_keys),
        prefix_groups=raw_exclude_prefix_groups,
    )

    shape_mismatches: list[dict[str, Any]] = []
    for key in sorted(source_keys.intersection(target_keys)):
        src_tensor = source_state[key]
        tgt_tensor = target_state[key]
        if tuple(src_tensor.shape) != tuple(tgt_tensor.shape):
            shape_mismatches.append(
                {
                    "key": key,
                    "source_shape": list(src_tensor.shape),
                    "target_shape": list(tgt_tensor.shape),
                }
            )

    missing_target_keys = sorted(target_keys.difference(source_keys))
    allowlisted_missing_target_keys = [
        key for key in missing_target_keys if _matches_any_prefix(key, effective_allow_missing_tuple)
    ]
    disallowed_missing_target_keys = [
        key for key in missing_target_keys if not _matches_any_prefix(key, effective_allow_missing_tuple)
    ]
    unexpected_source_keys = sorted(source_keys.difference(target_keys))

    report: dict[str, Any] = {
        "status": "ok",
        "checkpoint_path": str(checkpoint_path),
        "report_scope": "strict_resume_prefit_full_lightning_module",
        "allow_missing_target_prefixes_raw": list(raw_allow_missing_prefixes),
        "allow_missing_target_prefixes_effective": list(effective_allow_missing_tuple),
        "exclude_state_prefixes": list(raw_exclude_prefixes),
        "exclude_state_prefix_groups": {
            group_name: list(prefixes)
            for group_name, prefixes in raw_exclude_prefix_groups.items()
        },
        "source_key_count": len(source_keys),
        "target_key_count": len(target_keys),
        "overlap_key_count": len(source_keys.intersection(target_keys)),
        "excluded_source_key_count": len(excluded_source_keys),
        "excluded_target_key_count": len(excluded_target_keys),
        "excluded_source_key_count_by_group": {
            group_name: len(keys)
            for group_name, keys in excluded_source_keys_by_group.items()
        },
        "excluded_target_key_count_by_group": {
            group_name: len(keys)
            for group_name, keys in excluded_target_keys_by_group.items()
        },
        "shape_mismatch_count": len(shape_mismatches),
        "missing_target_key_count": len(missing_target_keys),
        "allowlisted_missing_target_key_count": len(allowlisted_missing_target_keys),
        "disallowed_missing_target_key_count": len(disallowed_missing_target_keys),
        "unexpected_source_key_count": len(unexpected_source_keys),
        "excluded_source_keys": excluded_source_keys,
        "excluded_target_keys": excluded_target_keys,
        "excluded_source_keys_by_group": excluded_source_keys_by_group,
        "excluded_target_keys_by_group": excluded_target_keys_by_group,
        "shape_mismatches": shape_mismatches,
        "allowlisted_missing_target_keys": allowlisted_missing_target_keys,
        "disallowed_missing_target_keys": disallowed_missing_target_keys,
        "unexpected_source_keys": unexpected_source_keys,
        "excluded_source_namespaces": _state_key_namespace_counts(excluded_source_keys),
        "excluded_target_namespaces": _state_key_namespace_counts(excluded_target_keys),
        "disallowed_missing_target_namespaces": _state_key_namespace_counts(disallowed_missing_target_keys),
        "unexpected_source_namespaces": _state_key_namespace_counts(unexpected_source_keys),
    }

    if shape_mismatches or disallowed_missing_target_keys or unexpected_source_keys:
        report["status"] = "error"

    write_json(output_dir / report_filename, report)
    return report
