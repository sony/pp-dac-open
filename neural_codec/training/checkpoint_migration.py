"""Checkpoint warm-start migration helpers for architecture-changed training."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


def _normalize_prefixes(prefixes: Sequence[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    for item in prefixes or []:
        prefix = str(item).strip()
        if prefix:
            normalized.append(prefix)
    return tuple(normalized)


def _matches_any_prefix(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(key.startswith(prefix) for prefix in prefixes)


def _ensure_tensor_mapping(mapping: Mapping[str, Any], *, name: str) -> dict[str, Tensor]:
    tensors: dict[str, Tensor] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} contains non-string key: {key!r}")
        if not isinstance(value, Tensor):
            raise TypeError(
                f"{name}[{key!r}] must be a torch.Tensor, got {type(value)!r}."
            )
        tensors[key] = value
    return tensors


def _extract_source_model_state_dict(payload: Any) -> tuple[dict[str, Tensor], list[str], str]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            "Unsupported checkpoint payload format for warm-start migration: "
            "expected mapping payload."
        )

    if "model" in payload and isinstance(payload["model"], Mapping):
        model_state = _ensure_tensor_mapping(payload["model"], name="payload['model']")
        return model_state, [], "model"

    if "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
        raw_state = payload["state_dict"]
        model_prefixed = {
            key[len("model.") :]: value
            for key, value in raw_state.items()
            if isinstance(key, str) and key.startswith("model.")
        }
        if model_prefixed:
            model_state = _ensure_tensor_mapping(model_prefixed, name="payload['state_dict'][model.*]")
            skipped = [str(key) for key in raw_state.keys() if not (isinstance(key, str) and key.startswith("model."))]
            return model_state, skipped, "state_dict:model_prefix"

        model_state = _ensure_tensor_mapping(raw_state, name="payload['state_dict']")
        return model_state, [], "state_dict"

    model_state = _ensure_tensor_mapping(payload, name="payload")
    return model_state, [], "raw_state_dict"


def migrate_checkpoint_into_model(
    *,
    model: nn.Module,
    checkpoint_path: Path,
    allow_missing_target_prefixes: Sequence[str] | None = None,
    allow_unexpected_source_prefixes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Warm-start model parameters from a source checkpoint with strict invariants.

    Migration rules:
    - Overlapping keys must match shape.
    - Source-missing target keys are only allowed when prefix-allowlisted.
    - Source-only unexpected keys are only allowed when prefix-allowlisted.
    - Final load is strict=True after explicit source->target merge.
    """

    source_payload = torch.load(checkpoint_path, map_location="cpu")
    source_state, source_skipped_non_model, source_format = _extract_source_model_state_dict(source_payload)

    target_state = model.state_dict()
    target_keys = set(target_state.keys())
    source_keys = set(source_state.keys())

    allow_missing_prefixes = _normalize_prefixes(allow_missing_target_prefixes)
    allow_unexpected_prefixes = _normalize_prefixes(allow_unexpected_source_prefixes)

    shape_mismatches: list[dict[str, Any]] = []
    loaded_keys: list[str] = []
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
            continue
        loaded_keys.append(key)

    missing_target_keys = sorted(target_keys.difference(source_keys))
    initialized_new_keys = [
        key for key in missing_target_keys if _matches_any_prefix(key, allow_missing_prefixes)
    ]
    disallowed_missing_target_keys = [
        key for key in missing_target_keys if not _matches_any_prefix(key, allow_missing_prefixes)
    ]

    unexpected_source_keys = sorted(source_keys.difference(target_keys))
    skipped_source_keys = [
        key for key in unexpected_source_keys if _matches_any_prefix(key, allow_unexpected_prefixes)
    ]
    disallowed_unexpected_source_keys = [
        key for key in unexpected_source_keys if not _matches_any_prefix(key, allow_unexpected_prefixes)
    ]

    if shape_mismatches or disallowed_missing_target_keys or disallowed_unexpected_source_keys:
        raise ValueError(
            "Warm-start migration invariant violation: "
            f"shape_mismatches={len(shape_mismatches)}, "
            f"missing_target_keys={len(disallowed_missing_target_keys)}, "
            f"unexpected_source_keys={len(disallowed_unexpected_source_keys)}."
        )

    merged_state = OrderedDict(target_state)
    for key in loaded_keys:
        merged_state[key] = source_state[key]

    model.load_state_dict(merged_state, strict=True)

    return {
        "status": "ok",
        "checkpoint_path": str(checkpoint_path),
        "source_format": source_format,
        "loaded_key_count": len(loaded_keys),
        "initialized_new_key_count": len(initialized_new_keys),
        "skipped_key_count": len(skipped_source_keys) + len(source_skipped_non_model),
        "shape_mismatch_count": len(shape_mismatches),
        "error_count": 0,
        "allow_missing_target_prefixes": list(allow_missing_prefixes),
        "allow_unexpected_source_prefixes": list(allow_unexpected_prefixes),
        "loaded_keys": loaded_keys,
        "initialized_new_keys": initialized_new_keys,
        "skipped_source_keys": skipped_source_keys,
        "skipped_non_model_payload_keys": source_skipped_non_model,
        "shape_mismatches": shape_mismatches,
    }


def migrate_checkpoint_for_strict_resume(
    *,
    module: nn.Module,
    checkpoint_path: Path,
    output_checkpoint_path: Path,
    allow_missing_target_prefixes: Sequence[str] | None = None,
    allow_unexpected_source_prefixes: Sequence[str] | None = None,
    exclude_target_prefixes: Sequence[str] | None = None,
    optimizer_state_templates: Sequence[Mapping[str, Any]] | None = None,
    optimizer_lr_overrides: Sequence[float | None] | None = None,
    reset_lr_schedulers: bool = False,
    lr_scheduler_state_templates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a strict-resume checkpoint with allowlisted missing target keys initialized.

    The output checkpoint preserves optimizer/scheduler/trainer states from the
    source payload, while replacing ``state_dict`` with a merged target-aware
    mapping that fills allowlisted missing target keys from current module
    initialization (e.g. newly introduced linear heads).
    """

    source_payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(source_payload, Mapping):
        raise TypeError("Strict resume migration requires mapping checkpoint payload.")

    raw_state = source_payload.get("state_dict")
    if not isinstance(raw_state, Mapping):
        raise TypeError("Strict resume migration requires checkpoint['state_dict'] mapping.")

    source_state = _ensure_tensor_mapping(raw_state, name="payload['state_dict']")
    target_state = module.state_dict()

    allow_missing_prefixes_raw = _normalize_prefixes(allow_missing_target_prefixes)
    allow_missing_prefixes_effective = set(allow_missing_prefixes_raw)
    for prefix in allow_missing_prefixes_raw:
        if not prefix.startswith("model."):
            allow_missing_prefixes_effective.add(f"model.{prefix}")
    allow_missing_prefixes = tuple(sorted(allow_missing_prefixes_effective))

    allow_unexpected_prefixes = _normalize_prefixes(allow_unexpected_source_prefixes)
    excluded_prefixes = _normalize_prefixes(exclude_target_prefixes)

    source_keys = set(source_state.keys())
    target_keys = set(target_state.keys())

    filtered_source_keys = {
        key for key in source_keys if not _matches_any_prefix(key, excluded_prefixes)
    }
    filtered_target_keys = {
        key for key in target_keys if not _matches_any_prefix(key, excluded_prefixes)
    }

    shape_mismatches: list[dict[str, Any]] = []
    loaded_keys: list[str] = []
    for key in sorted(filtered_source_keys.intersection(filtered_target_keys)):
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
            continue
        loaded_keys.append(key)

    missing_target_keys = sorted(filtered_target_keys.difference(filtered_source_keys))
    initialized_new_keys = [
        key for key in missing_target_keys if _matches_any_prefix(key, allow_missing_prefixes)
    ]
    disallowed_missing_target_keys = [
        key for key in missing_target_keys if not _matches_any_prefix(key, allow_missing_prefixes)
    ]

    unexpected_source_keys = sorted(filtered_source_keys.difference(filtered_target_keys))
    skipped_source_keys = [
        key for key in unexpected_source_keys if _matches_any_prefix(key, allow_unexpected_prefixes)
    ]
    disallowed_unexpected_source_keys = [
        key for key in unexpected_source_keys if not _matches_any_prefix(key, allow_unexpected_prefixes)
    ]

    if shape_mismatches or disallowed_missing_target_keys or disallowed_unexpected_source_keys:
        raise ValueError(
            "Strict resume checkpoint migration invariant violation: "
            f"shape_mismatches={len(shape_mismatches)}, "
            f"missing_target_keys={len(disallowed_missing_target_keys)}, "
            f"unexpected_source_keys={len(disallowed_unexpected_source_keys)}."
        )

    merged_state = OrderedDict(target_state)
    for key in loaded_keys:
        merged_state[key] = source_state[key]

    migrated_payload = dict(source_payload)
    migrated_payload["state_dict"] = merged_state

    optimizer_migration_report: dict[str, Any] = {
        "status": "not_requested",
        "source_optimizer_count": 0,
        "template_optimizer_count": 0,
        "migrated_optimizer_count": 0,
        "lr_override_count": 0,
    }
    if optimizer_state_templates is not None:
        source_optimizer_states = source_payload.get("optimizer_states")
        if not isinstance(source_optimizer_states, list) or len(source_optimizer_states) == 0:
            raise ValueError(
                "Strict resume checkpoint migration requires non-empty checkpoint 'optimizer_states'."
            )

        templates = [dict(item) for item in optimizer_state_templates]
        if len(source_optimizer_states) != len(templates):
            raise ValueError(
                "Strict resume checkpoint migration requires source/template optimizer count match: "
                f"source={len(source_optimizer_states)} template={len(templates)}."
            )

        normalized_lr_overrides: list[float | None]
        if optimizer_lr_overrides is None:
            normalized_lr_overrides = [None] * len(templates)
        else:
            normalized_lr_overrides = list(optimizer_lr_overrides)
            if len(normalized_lr_overrides) != len(templates):
                raise ValueError(
                    "Strict resume checkpoint migration requires optimizer LR override count to match "
                    f"optimizer count: overrides={len(normalized_lr_overrides)} "
                    f"optimizers={len(templates)}."
                )
            for idx, value in enumerate(normalized_lr_overrides):
                if value is None:
                    continue
                if float(value) <= 0.0:
                    raise ValueError(
                        "Strict resume checkpoint migration requires positive optimizer LR overrides. "
                        f"Invalid override at optimizer[{idx}]: {value}."
                    )

        migrated_optimizer_states: list[dict[str, Any]] = []
        migrated_new_param_count = 0
        migrated_lr_override_count = 0
        for idx, (source_opt_state, template_opt_state) in enumerate(
            zip(source_optimizer_states, templates, strict=True)
        ):
            if not isinstance(source_opt_state, Mapping):
                raise TypeError(f"optimizer_states[{idx}] must be a mapping.")
            if not isinstance(template_opt_state, Mapping):
                raise TypeError(f"optimizer_state_templates[{idx}] must be a mapping.")

            src_param_groups = source_opt_state.get("param_groups")
            tmpl_param_groups = template_opt_state.get("param_groups")
            src_state = source_opt_state.get("state")
            if not isinstance(src_param_groups, list) or not isinstance(tmpl_param_groups, list):
                raise TypeError("optimizer state migration requires list param_groups in source/template.")
            if not isinstance(src_state, Mapping):
                raise TypeError("optimizer state migration requires mapping source 'state'.")
            if len(src_param_groups) != len(tmpl_param_groups):
                raise ValueError(
                    f"optimizer[{idx}] param-group count mismatch: "
                    f"source={len(src_param_groups)} template={len(tmpl_param_groups)}."
                )

            migrated_state: dict[Any, Any] = {}
            migrated_param_groups: list[dict[str, Any]] = []
            for group_idx, (src_group, tmpl_group) in enumerate(
                zip(src_param_groups, tmpl_param_groups, strict=True)
            ):
                if not isinstance(src_group, Mapping) or not isinstance(tmpl_group, Mapping):
                    raise TypeError(
                        f"optimizer[{idx}] param_groups[{group_idx}] must be mapping in source/template."
                    )
                src_params = src_group.get("params")
                tmpl_params = tmpl_group.get("params")
                if not isinstance(src_params, list) or not isinstance(tmpl_params, list):
                    raise TypeError(
                        f"optimizer[{idx}] param_groups[{group_idx}] requires list 'params' in source/template."
                    )
                if len(src_params) > len(tmpl_params):
                    raise ValueError(
                        f"optimizer[{idx}] param_groups[{group_idx}] source params exceed template: "
                        f"source={len(src_params)} template={len(tmpl_params)}."
                    )

                migrated_new_param_count += max(0, len(tmpl_params) - len(src_params))

                for src_param_id, tmpl_param_id in zip(src_params, tmpl_params, strict=False):
                    if src_param_id in src_state:
                        migrated_state[tmpl_param_id] = src_state[src_param_id]

                migrated_group = dict(src_group)
                migrated_group["params"] = list(tmpl_params)
                override_lr = normalized_lr_overrides[idx]
                target_lr: float | None = None
                target_initial_lr: float | None = None
                if override_lr is not None:
                    target_lr = float(override_lr)
                    target_initial_lr = float(override_lr)
                elif reset_lr_schedulers:
                    if "lr" not in tmpl_group:
                        raise KeyError(
                            "optimizer state migration requires template param_groups to include 'lr' "
                            "when reset_lr_schedulers=true and no optimizer LR override is provided."
                        )
                    target_lr = float(tmpl_group["lr"])
                    template_initial_lr = tmpl_group.get("initial_lr")
                    if template_initial_lr is not None:
                        target_initial_lr = float(template_initial_lr)
                    else:
                        target_initial_lr = target_lr

                if target_lr is not None:
                    migrated_group["lr"] = target_lr
                    if "initial_lr" in migrated_group or target_initial_lr is not None:
                        migrated_group["initial_lr"] = (
                            target_lr if target_initial_lr is None else target_initial_lr
                        )

                if override_lr is not None:
                    migrated_lr_override_count += 1
                migrated_param_groups.append(migrated_group)

            migrated_optimizer_states.append(
                {
                    "state": migrated_state,
                    "param_groups": migrated_param_groups,
                }
            )

        migrated_payload["optimizer_states"] = migrated_optimizer_states
        optimizer_migration_report = {
            "status": "ok",
            "source_optimizer_count": len(source_optimizer_states),
            "template_optimizer_count": len(templates),
            "migrated_optimizer_count": len(migrated_optimizer_states),
            "migrated_new_param_count": int(migrated_new_param_count),
            "lr_override_count": int(migrated_lr_override_count),
        }

    scheduler_migration_report: dict[str, Any] = {
        "status": "not_requested",
        "source_scheduler_count": 0,
        "template_scheduler_count": 0,
        "migrated_scheduler_count": 0,
    }
    if reset_lr_schedulers:
        source_lr_schedulers = source_payload.get("lr_schedulers")
        if not isinstance(source_lr_schedulers, list) or len(source_lr_schedulers) == 0:
            raise ValueError(
                "Strict resume checkpoint migration requires non-empty checkpoint 'lr_schedulers' "
                "when reset_lr_schedulers=true."
            )

        if lr_scheduler_state_templates is None:
            raise ValueError(
                "Strict resume checkpoint migration requires 'lr_scheduler_state_templates' "
                "when reset_lr_schedulers=true."
            )

        templates = [dict(item) for item in lr_scheduler_state_templates]
        if len(templates) == 0:
            raise ValueError(
                "Strict resume checkpoint migration requires at least one lr scheduler template "
                "when reset_lr_schedulers=true."
            )

        migrated_payload["lr_schedulers"] = templates
        scheduler_migration_report = {
            "status": "ok",
            "source_scheduler_count": len(source_lr_schedulers),
            "template_scheduler_count": len(templates),
            "migrated_scheduler_count": len(templates),
        }

    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(migrated_payload, output_checkpoint_path)

    return {
        "status": "ok",
        "source_checkpoint_path": str(checkpoint_path),
        "migrated_checkpoint_path": str(output_checkpoint_path),
        "loaded_key_count": len(loaded_keys),
        "initialized_new_key_count": len(initialized_new_keys),
        "skipped_key_count": len(skipped_source_keys),
        "shape_mismatch_count": len(shape_mismatches),
        "error_count": 0,
        "allow_missing_target_prefixes": list(allow_missing_prefixes),
        "allow_unexpected_source_prefixes": list(allow_unexpected_prefixes),
        "exclude_target_prefixes": list(excluded_prefixes),
        "reset_lr_schedulers": bool(reset_lr_schedulers),
        "optimizer_state_migration": optimizer_migration_report,
        "lr_scheduler_state_migration": scheduler_migration_report,
        "loaded_keys": loaded_keys,
        "initialized_new_keys": initialized_new_keys,
        "skipped_source_keys": skipped_source_keys,
        "shape_mismatches": shape_mismatches,
    }