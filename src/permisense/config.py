"""Settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _path("PERMISENSE_DATA_DIR", PROJECT_ROOT / "data"))
    results_dir: Path = field(default_factory=lambda: _path("PERMISENSE_RESULTS_DIR", PROJECT_ROOT / "results"))
    # "sqlite:///path.db" (default, no setup) or "postgresql://user:pass@host/db" (pgvector).
    database_url: str = field(
        default_factory=lambda: os.environ.get("DATABASE_URL")
        or f"sqlite:///{(_path('PERMISENSE_DATA_DIR', PROJECT_ROOT / 'data') / 'permisense.db').as_posix()}"
    )
    model: str = field(default_factory=lambda: os.environ.get("PERMISENSE_MODEL", "claude-opus-5-5"))
    effort: str = field(default_factory=lambda: os.environ.get("PERMISENSE_EFFORT", "low"))
    neighbors: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_NEIGHBORS", "5")))
    max_apk_mb: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_MAX_APK_MB", "100")))

    @property
    def raw_csv(self) -> Path:
        return self.data_dir / "raw" / "drebin-215.csv"

    @property
    def categories_csv(self) -> Path:
        return self.data_dir / "raw" / "feature-categories.csv"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


def get_settings() -> Settings:
    return Settings()
