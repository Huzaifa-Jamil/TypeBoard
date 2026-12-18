"""Configuration and user-settings handling.

``config.json`` in the bundle holds immutable defaults. User-adjustable values
are persisted to ``%LOCALAPPDATA%\\TypeBoard\\settings.json`` while preserving
the immutable model hyperparameters from the bundled configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.paths import AppPaths


BUILTIN_DEFAULTS: dict[str, Any] = {
    "app_name": "TypeBoard",
    "version": "1.0.0",
    "model": {
        "context_length": 3,
        "embedding_dim": 32,
        "hidden_dim": 96,
        "batch_size": 64,
        "learning_rate": 0.001,
        "epochs": 20,
        "min_frequency": 2,
        "validation_fraction": 0.1,
        "seed": 42,
    },
    "prediction": {
        "top_k": 3,
        "context_length_min": 1,
        "context_length_max": 8,
        "top_k_min": 1,
        "top_k_max": 10,
    },
    "moderation": {"warn_min_severity": 1, "block_min_severity": 4},
    "paths": {
        "bundled_corpus": "corpus.txt",
        "bundled_dictionary": "dictionary.txt",
        "bundled_knowledge_base": "knowledge_base.json",
        "model_weights": "model_weights.txt",
        "model_npz": "model_weights.txt",
        "model_meta": "model_meta.json",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_default_config(paths: AppPaths) -> dict[str, Any]:
    """Load bundled config.json, falling back to built-in defaults if unreadable."""
    try:
        with paths.bundled_config.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("config root must be an object")
        return _deep_merge(BUILTIN_DEFAULTS, data)
    except (OSError, ValueError, json.JSONDecodeError):
        return json.loads(json.dumps(BUILTIN_DEFAULTS))


def validate_settings(settings: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Validate user-adjustable settings against supported ranges."""
    prediction = defaults.get("prediction", {})
    context_min = int(prediction.get("context_length_min", 1))
    context_max = int(prediction.get("context_length_max", 8))
    topk_min = int(prediction.get("top_k_min", 1))
    topk_max = int(prediction.get("top_k_max", 10))

    def as_int(name: str, value: Any, low: int, high: int) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{name} must be an integer")
        if number < low or number > high:
            raise ValueError(f"{name} must be between {low} and {high}")
        return number

    cleaned = {
        "context_length": as_int("context_length", settings.get("context_length", 3), context_min, context_max),
        "top_k": as_int("top_k", settings.get("top_k", 3), topk_min, topk_max),
        "warn_min_severity": as_int("warn_min_severity", settings.get("warn_min_severity", 1), 1, 5),
        "block_min_severity": as_int(
            "block_min_severity", settings.get("block_min_severity", 4), 1, 5
        ),
    }
    if cleaned["warn_min_severity"] > cleaned["block_min_severity"]:
        raise ValueError("warn_min_severity cannot be greater than block_min_severity")
    return cleaned


@dataclass
class Settings:
    """Merged view of default configuration and validated user settings."""

    defaults: dict[str, Any]
    context_length: int = 3
    top_k: int = 3
    warn_min_severity: int = 1
    block_min_severity: int = 4
    _paths: AppPaths | None = field(default=None, repr=False)

    @property
    def model_config(self) -> dict[str, Any]:
        """Return training hyperparameters using the current context length."""
        model_cfg = dict(self.defaults.get("model", {}))
        model_cfg["context_length"] = self.context_length
        return model_cfg

    def to_user_dict(self) -> dict[str, Any]:
        return {
            "context_length": self.context_length,
            "top_k": self.top_k,
            "warn_min_severity": self.warn_min_severity,
            "block_min_severity": self.block_min_severity,
        }

    def update(self, **values: Any) -> None:
        raw = self.to_user_dict()
        raw.update(values)
        cleaned = validate_settings(raw, self.defaults)
        for key, value in cleaned.items():
            setattr(self, key, value)

    def save(self) -> None:
        if self._paths is None:
            return
        self._paths.user.mkdir(parents=True, exist_ok=True)
        with self._paths.settings_file.open("w", encoding="utf-8") as handle:
            json.dump(self.to_user_dict(), handle, indent=2)
            handle.write("\n")


def load_settings(paths: AppPaths) -> Settings:
    defaults = load_default_config(paths)
    raw_user: dict[str, Any] = {}
    if paths.settings_file.exists():
        try:
            with paths.settings_file.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                raw_user = loaded
        except (OSError, ValueError, json.JSONDecodeError):
            raw_user = {}
    model_default = defaults.get("model", {})
    prediction_default = defaults.get("prediction", {})
    moderation_default = defaults.get("moderation", {})
    merged = {
        "context_length": raw_user.get("context_length", model_default.get("context_length", 3)),
        "top_k": raw_user.get("top_k", prediction_default.get("top_k", 3)),
        "warn_min_severity": raw_user.get(
            "warn_min_severity", moderation_default.get("warn_min_severity", 1)
        ),
        "block_min_severity": raw_user.get(
            "block_min_severity", moderation_default.get("block_min_severity", 4)
        ),
    }
    try:
        cleaned = validate_settings(merged, defaults)
    except ValueError:
        cleaned = validate_settings({}, defaults)
    return Settings(defaults=defaults, _paths=paths, **cleaned)
