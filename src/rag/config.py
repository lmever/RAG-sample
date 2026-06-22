from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


class ConfigLoader:
    """Load YAML configuration with environment variable overrides."""

    _instance: "ConfigLoader | None" = None

    def __new__(cls, config_path: str | Path = "config.yaml") -> "ConfigLoader":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        if self._initialized:
            return
        load_dotenv()
        self.project_root = self._find_project_root(Path(config_path))
        self.config_path = self._resolve_config_path(config_path)
        self.config = self._load_yaml(self.config_path)
        self._apply_env_overrides()
        self._initialized = True

    def _find_project_root(self, config_path: Path) -> Path:
        if config_path.is_absolute() and config_path.exists():
            return config_path.parent
        current = Path.cwd()
        for candidate in [current, *current.parents]:
            if (candidate / config_path).exists():
                return candidate
        return current

    def _resolve_config_path(self, config_path: str | Path) -> Path:
        path = Path(config_path)
        if path.is_absolute():
            return path
        return self.project_root / path

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    def _apply_env_overrides(self) -> None:
        prefix = "RAG_"
        for key, value in os.environ.items():
            if not key.startswith(prefix) or "__" not in key:
                continue
            parts = key[len(prefix):].lower().split("__")
            cursor = self.config
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = self._parse_env_value(value)

    @staticmethod
    def _parse_env_value(value: str) -> Any:
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if lowered in {"none", "null"}:
            return None
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            return value

    def get(self, path: str, default: Any = None) -> Any:
        cursor: Any = self.config
        for part in path.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                return default
            cursor = cursor[part]
        return cursor

    def require(self, path: str) -> Any:
        value = self.get(path)
        if value is None:
            raise KeyError(f"Missing required config value: {path}")
        return value

    def get_path(self, path: str, default: str | None = None) -> Path:
        value = self.get(path, default)
        if value is None:
            raise KeyError(f"Missing required path config: {path}")
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        return self.project_root / candidate

    def get_secret(self, env_name_path: str) -> str:
        env_name = self.get(env_name_path)
        if not env_name:
            raise KeyError(f"Missing env var name at config path: {env_name_path}")
        value = os.getenv(str(env_name))
        if not value:
            raise RuntimeError(
                f"Environment variable {env_name!r} is required but not set. "
                "Copy .env.example to .env and fill it in."
            )
        return value

    def as_dict(self) -> dict[str, Any]:
        return deepcopy(self.config)


def get_config(config_path: str | Path = "config.yaml") -> ConfigLoader:
    return ConfigLoader(config_path)
