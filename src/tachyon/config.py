"""Configuration loading and path resolution for the Tachyon pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


@dataclass(frozen=True)
class ProjectConfig:
    """Typed wrapper around ``configs/config.yaml``."""

    raw: dict[str, Any]
    root_dir: Path

    @property
    def etfs(self) -> list[str]:
        return list(self.raw["universe"]["etfs"])

    @property
    def broad_etfs(self) -> list[str]:
        return list(self.raw["universe"]["broad_etfs"])

    @property
    def sector_etfs(self) -> list[str]:
        return list(self.raw["universe"]["sector_etfs"])

    @property
    def splits(self) -> dict[str, str]:
        return dict(self.raw["dates"]["splits"])

    @property
    def raw_dir(self) -> Path:
        return self.root_dir / self.raw["paths"]["raw_dir"]

    @property
    def interim_dir(self) -> Path:
        return self.root_dir / self.raw["paths"]["interim_dir"]

    @property
    def processed_dir(self) -> Path:
        return self.root_dir / self.raw["paths"]["processed_dir"]

    @property
    def models_dir(self) -> Path:
        return self.root_dir / self.raw["paths"]["models_dir"]

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / self.raw["paths"]["reports_dir"]


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    """Load YAML configuration relative to the project root."""
    path = Path(config_path).resolve()
    # Assume configs/config.yaml lives one level below repository root.
    root_dir = path.parent.parent if path.parent.name == "configs" else Path.cwd()
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return ProjectConfig(raw=data, root_dir=root_dir)
