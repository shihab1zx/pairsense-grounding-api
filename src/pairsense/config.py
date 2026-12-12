"""Runtime configuration (environment variables only)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SERVICE_VERSION = "1.0.0"
TASK = "SemEval-2027 Task 2 DiCo-NLI / Track 1 (English)"


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _csv(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    service_version: str = SERVICE_VERSION
    model_version: str = field(default_factory=lambda: os.getenv("MODEL_VERSION", "track1-cons-l1.0-2026-12"))

    # Directory that holds models/ and data/ (defaults to the repository root).
    root: Path = field(default_factory=lambda: Path(os.getenv("PAIRSENSE_ROOT", ".")).resolve())

    # The package ships the TF-IDF artifact, so the defaults must be runnable
    # without a DeBERTa checkpoint or a GPU.
    primary_kind: str = field(default_factory=lambda: os.getenv("PRIMARY_KIND", "tfidf"))
    primary_path: Path = field(default_factory=lambda: Path(os.getenv("PRIMARY_PATH", "models/tfidf_directional.joblib")))
    fallback_kind: str = field(default_factory=lambda: os.getenv("FALLBACK_KIND", "heuristic"))
    fallback_path: Path = field(default_factory=lambda: Path(os.getenv("FALLBACK_PATH", "models/tfidf_directional.joblib")))
    heuristic_enabled: bool = field(default_factory=lambda: _bool("HEURISTIC_ENABLED", True))

    device: str = field(default_factory=lambda: os.getenv("MODEL_DEVICE", "auto"))
    max_length: int = field(default_factory=lambda: _int("MAX_LENGTH", 64))
    inference_batch_size: int = field(default_factory=lambda: _int("INFERENCE_BATCH_SIZE", 32))
    max_batch_wait_ms: int = field(default_factory=lambda: _int("MAX_BATCH_WAIT_MS", 8))
    max_inflight: int = field(default_factory=lambda: _int("MAX_INFLIGHT", 256))
    request_timeout_ms: int = field(default_factory=lambda: _int("REQUEST_TIMEOUT_MS", 2500))
    primary_timeout_ms: int = field(default_factory=lambda: _int("PRIMARY_TIMEOUT_MS", 1500))
    max_batch_items: int = field(default_factory=lambda: _int("MAX_BATCH_ITEMS", 64))
    max_text_chars: int = field(default_factory=lambda: _int("MAX_TEXT_CHARS", 512))

    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", ""))
    cache_ttl_s: int = field(default_factory=lambda: _int("CACHE_TTL_S", 3600))
    cache_max_items: int = field(default_factory=lambda: _int("CACHE_MAX_ITEMS", 20000))
    cache_enabled: bool = field(default_factory=lambda: _bool("CACHE_ENABLED", True))

    api_keys: tuple[str, ...] = field(default_factory=lambda: _csv("API_KEYS"))
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", ""))
    rate_limit_per_min: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MIN", 12000))
    enable_docs: bool = field(default_factory=lambda: _bool("ENABLE_DOCS", True))
    metrics_token: str = field(default_factory=lambda: os.getenv("METRICS_TOKEN", ""))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    access_log: bool = field(default_factory=lambda: _bool("ACCESS_LOG", False))
    decoding: str = field(default_factory=lambda: os.getenv("PAIR_DECODING", "reversible_only"))

    # Circuit breaker
    breaker_threshold: int = field(default_factory=lambda: _int("BREAKER_THRESHOLD", 3))
    breaker_cooldown_s: int = field(default_factory=lambda: _int("BREAKER_COOLDOWN_S", 30))

    @property
    def primary_enabled(self) -> bool:
        return _bool("PRIMARY_ENABLED", True)

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.root / path)


def get_settings() -> Settings:
    return Settings()
