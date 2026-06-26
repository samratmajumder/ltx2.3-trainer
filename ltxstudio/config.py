from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


DEFAULT_CONFIG: dict[str, Any] = {
    "server": {"host": "0.0.0.0", "port": 7860, "public_base_url": ""},
    "security": {"password": "change-me", "session_secret": "dev-secret-change-me"},
    "paths": {
        "data_dir": "./data",
        "models_dir": "./data/models",
        "uploads_dir": "./data/uploads",
        "outputs_dir": "./data/outputs",
        "loras_dir": "./data/loras",
        "ltx2_repo": "./vendor/LTX-2",
        "gemma_root": "./data/models/gemma-3",
    },
    "runtime": {
        "dry_run": True,
        "python_bin": "python",
        "uv_bin": "uv",
        "default_inference_backend": "ltx2_official",
        "default_training_backend": "ltx_trainer",
    },
    "defaults": {
        "model_variant": "ltx23_distilled_11",
        "quantization": "fp8-cast",
        "inference_preset": "rtx_3060_12gb",
        "training_preset": "a100_character",
    },
}


@dataclass(frozen=True)
class AppConfig:
    raw: dict[str, Any]
    config_path: Path

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    def path(self, name: str) -> Path:
        value = self.section("paths").get(name)
        if value is None:
            raise KeyError(f"Missing path setting: {name}")
        path = Path(str(value))
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        return path

    @property
    def data_dir(self) -> Path:
        return self.path("data_dir")

    @property
    def database_path(self) -> Path:
        return self.data_dir / "ltxstudio.sqlite3"

    @property
    def dry_run(self) -> bool:
        return bool(self.section("runtime").get("dry_run", True))

    @property
    def password(self) -> str:
        return str(self.section("security").get("password", "change-me"))

    @property
    def session_secret(self) -> str:
        return str(self.section("security").get("session_secret", "dev-secret-change-me"))


def load_config(config_path: str | None = None) -> AppConfig:
    selected = config_path or os.environ.get("LTXSTUDIO_CONFIG") or str(ROOT / "config.yaml")
    path = Path(selected)
    if not path.is_absolute():
        path = (ROOT / path).resolve()

    merged = yaml.safe_load(yaml.safe_dump(DEFAULT_CONFIG))
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {path}")
        merged = _deep_update(merged, loaded)

    config = AppConfig(raw=merged, config_path=path)
    ensure_dirs(config)
    return config


def ensure_dirs(config: AppConfig) -> None:
    for name in ["data_dir", "models_dir", "uploads_dir", "outputs_dir", "loras_dir"]:
        config.path(name).mkdir(parents=True, exist_ok=True)
