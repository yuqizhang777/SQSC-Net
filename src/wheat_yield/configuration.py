"""Configuration loading with deterministic inheritance and hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML and recursively merge an optional relative ``extends`` file."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        current = yaml.safe_load(handle) or {}
    if not isinstance(current, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")

    parent_name = current.pop("extends", None)
    if parent_name:
        parent = load_config(config_path.parent / str(parent_name))
        current = _deep_merge(parent, current)

    stage = current.get("data", {}).get("forecast_stage")
    cutoffs = current.get("data", {}).get("stage_cutoff_steps", {})
    if stage is not None and stage not in cutoffs:
        raise ValueError(
            f"forecast_stage={stage!r} has no entry in data.stage_cutoff_steps"
        )
    return current


def config_hash(config: Mapping[str, Any], length: int = 12) -> str:
    """Return a stable short SHA-256 hash for a resolved configuration."""

    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def save_resolved_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Write a reproducibility snapshot without mutating the input mapping."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False, allow_unicode=True)
    return target
