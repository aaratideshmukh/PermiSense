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
    # Who gives the final verdict: "forest" (the tested model) or "claude". By default Claude only explains
    # and gives a second opinion, because its own test (`permisense eval-llm`) has not been run yet.
    decider: str = field(default_factory=lambda: os.environ.get("PERMISENSE_DECIDER", "forest"))
    model: str = field(default_factory=lambda: os.environ.get("PERMISENSE_MODEL", "claude-opus-5-6"))
    effort: str = field(default_factory=lambda: os.environ.get("PERMISENSE_EFFORT", "low"))
    llm_timeout: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_LLM_TIMEOUT", "60")))
    neighbors: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_NEIGHBORS", "5")))
    # Limits for uploaded APKs: file size, size once unpacked, and seconds spent reading.
    max_apk_mb: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_MAX_APK_MB", "100")))
    max_unpacked_mb: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_MAX_UNPACKED_MB", "400")))
    apk_timeout: int = field(default_factory=lambda: int(os.environ.get("PERMISENSE_APK_TIMEOUT", "60")))
    # Names this server answers to. Anything else is refused, so a website cannot reach it through your browser.
    allowed_hosts: tuple[str, ...] = field(default_factory=lambda: ("localhost", "127.0.0.1") + tuple(
        h.strip() for h in os.environ.get("PERMISENSE_ALLOWED_HOSTS", "").split(",") if h.strip()))

    def __post_init__(self):
        if self.decider not in ("forest", "claude"):
            raise ValueError(f"PERMISENSE_DECIDER must be 'forest' or 'claude', not {self.decider!r}")

    @property
    def raw_csv(self) -> Path:
        return self.data_dir / "raw" / "drebin-215.csv"

    @property
    def categories_csv(self) -> Path:
        return self.data_dir / "raw" / "feature-categories.csv"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def catalog_json(self) -> Path:
        return self.processed_dir / "catalog.json"

    @property
    def detector_file(self) -> Path:
        return self.processed_dir / "models" / "random_forest.joblib"


def get_settings() -> Settings:
    return Settings()
