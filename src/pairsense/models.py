"""Model tiers, circuit breakers and the fallback ladder.

Tiers, from strongest to weakest:
  1. primary   - fine-tuned DeBERTa-v3-base (GPU/CPU) or the TF-IDF model
  2. fallback  - TF-IDF directional classifier (CPU, always warm)
  3. heuristic - lexical containment rules (no artifact, never fails)

Any tier can be disabled at runtime through ``/admin/model`` for the failure
demo.  A tier that raises or times out three times in a row opens its circuit
breaker for 30 s, and traffic moves to the next tier immediately.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .features import bundle_predict_proba, clean_text, tokens
from .labels import ID2LABEL, LABELS
from .metrics import CIRCUIT_OPEN, FALLBACKS, INFERENCE_LATENCY, MODEL_ERRORS, MODEL_TIER
from .schemas import Prediction

logger = logging.getLogger(__name__)


class AllModelsFailed(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self, name: str, threshold: int = 3, cooldown_s: float = 30.0):
        self.name = name
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.failures = 0
        self.opened_at: float | None = None
        self.state = "closed"
        self._lock = threading.Lock()
        CIRCUIT_OPEN.labels(name).set(0)

    def allow(self) -> bool:
        with self._lock:
            if self.state == "open":
                if self.opened_at is not None and time.monotonic() - self.opened_at >= self.cooldown_s:
                    self.state = "half_open"
                    CIRCUIT_OPEN.labels(self.name).set(0)
                    return True
                return False
            return True

    def success(self) -> None:
        with self._lock:
            self.failures = 0
            self.state = "closed"
            self.opened_at = None
            CIRCUIT_OPEN.labels(self.name).set(0)

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold or self.state == "half_open":
                self.state = "open"
                self.opened_at = time.monotonic()
                CIRCUIT_OPEN.labels(self.name).set(1)
                logger.warning("circuit breaker OPEN for tier=%s", self.name)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state,
                "failures": self.failures,
                "cool_remaining_s": (
                    round(max(0.0, self.cooldown_s - (time.monotonic() - self.opened_at)), 1)
                    if self.state == "open" and self.opened_at
                    else 0.0
                ),
            }


class Tier:
    name = "tier"
    model_id = "unknown"

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        return None


class TfidfTier(Tier):
    name = "tfidf"

    def __init__(self, path: Path):
        import joblib

        if not path.exists():
            raise FileNotFoundError(path)
        self.bundle = joblib.load(path)
        if "clf" not in self.bundle:
            raise ValueError(f"{path} does not contain a fitted classifier")
        self.model_id = f"tfidf-directional@{path.stem}"
        self.path = path

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:
        return bundle_predict_proba(self.bundle, list(text1), list(text2))


class DebertaTier(Tier):
    name = "deberta"

    def __init__(self, path: Path, *, device: str = "auto", max_length: int = 64, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not path.exists():
            raise FileNotFoundError(path)
        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device).eval()
        if int(self.model.config.num_labels) != len(LABELS):
            raise ValueError(f"checkpoint has {self.model.config.num_labels} labels, expected {len(LABELS)}")
        self.model_id = f"deberta-sequence-classifier@{path.name}"
        self.path = path
        self._amp = self.device.type == "cuda" and os.getenv("AMP", "1") != "0"

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:
        torch = self._torch
        out: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(text1), self.batch_size):
                batch = self.tokenizer(
                    list(text1[start : start + self.batch_size]),
                    list(text2[start : start + self.batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                with torch.autocast(device_type=self.device.type, enabled=self._amp):
                    logits = self.model(**batch).logits
                out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, len(LABELS)))

    def close(self) -> None:
        del self.model


class HeuristicTier(Tier):
    """Last-resort lexical containment model. It cannot fail and preserves the
    reversal algebra: swapping the phrases swaps FORWARD and BACKWARD.
    """

    name = "heuristic"
    model_id = "lexical-containment-rules@1"

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:
        rows = []
        for a, b in zip(text1, text2):
            sa, sb = set(tokens(a)), set(tokens(b))
            if sa == sb:
                label = "EQUIVALENCE"
            elif sb and sb <= sa:
                label = "FORWARD_ENTAILMENT"
            elif sa and sa <= sb:
                label = "BACKWARD_ENTAILMENT"
            else:
                label = "NEGATIVE_OTHER"
            probs = np.full(len(LABELS), 0.10, dtype=float)
            probs[LABELS.index(label)] = 0.70
            rows.append(probs / probs.sum())
        return np.asarray(rows, dtype=float)


@dataclass
class BatchResult:
    probs: np.ndarray
    tier: str
    model_id: str
    degraded: bool


class Ladder:
    def __init__(
        self,
        tiers: list[Tier],
        *,
        primary_enabled: bool = True,
        breaker_threshold: int = 3,
        breaker_cooldown_s: float = 30.0,
        primary_timeout_s: float = 1.5,
        primary_loaded: bool = True,
    ):
        self.tiers = tiers
        self.primary_enabled = primary_enabled
        self.primary_loaded = primary_loaded
        self.breakers = {
            tier.name: CircuitBreaker(tier.name, breaker_threshold, breaker_cooldown_s) for tier in tiers
        }
        self.primary_timeout_s = primary_timeout_s
        self._primary_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="primary")

    def set_primary(self, enabled: bool) -> None:
        self.primary_enabled = enabled
        if enabled:
            self.breakers.get(self.tiers[0].name, CircuitBreaker("primary")).success()

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> BatchResult:
        errors: list[str] = []
        primary_name = self.tiers[0].name if self.tiers else None
        for index, tier in enumerate(self.tiers):
            # The first tier is only the *primary* if the configured primary
            # artifact actually loaded.  When it is missing, the first tier is
            # the fallback and must be reported as such.
            is_primary = index == 0 and self.primary_loaded
            if is_primary and not self.primary_enabled:
                continue
            breaker = self.breakers[tier.name]
            if not breaker.allow():
                errors.append(f"{tier.name}: circuit open")
                continue
            started = time.perf_counter()
            try:
                if is_primary:
                    future = self._primary_executor.submit(tier.predict_proba, list(text1), list(text2))
                    probs = future.result(timeout=self.primary_timeout_s)
                else:
                    probs = tier.predict_proba(list(text1), list(text2))
                probs = np.asarray(probs, dtype=float)
                if probs.shape != (len(text1), len(LABELS)) or not np.isfinite(probs).all():
                    raise ValueError(f"invalid probability matrix from {tier.name}: {probs.shape}")
                breaker.success()
                INFERENCE_LATENCY.labels(tier.name).observe(time.perf_counter() - started)
                MODEL_TIER.labels(tier.name).inc(len(text1))
                if not is_primary and primary_name:
                    FALLBACKS.labels(primary_name, tier.name).inc(len(text1))
                api_tier = "primary" if is_primary else ("heuristic" if tier.name == "heuristic" else "fallback")
                return BatchResult(probs, api_tier, tier.model_id, degraded=not is_primary)
            except FutureTimeout:
                breaker.failure()
                MODEL_ERRORS.labels(tier.name).inc()
                errors.append(f"{tier.name}: timeout after {self.primary_timeout_s * 1000:.0f} ms")
                logger.error("tier=%s timed out", tier.name)
            except Exception as exc:  # noqa: BLE001 - fallback must catch everything
                breaker.failure()
                MODEL_ERRORS.labels(tier.name).inc()
                errors.append(f"{tier.name}: {type(exc).__name__}: {exc}")
                logger.exception("tier=%s failed", tier.name)
        raise AllModelsFailed("; ".join(errors) or "no model tiers configured")

    def snapshot(self) -> dict[str, dict]:
        return {name: breaker.snapshot() for name, breaker in self.breakers.items()}

    def close(self) -> None:
        self._primary_executor.shutdown(wait=False, cancel_futures=True)
        for tier in self.tiers:
            tier.close()


def _load_primary(settings, model_id: str | None = None) -> Tier:
    path = settings.resolve(settings.primary_path)
    kind = settings.primary_kind.lower()
    if kind == "ensemble":
        from .ensemble import EnsembleTier

        return EnsembleTier(path, device=settings.device, batch_size=settings.inference_batch_size)
    if kind == "deberta":
        return DebertaTier(
            path,
            device=settings.device,
            max_length=settings.max_length,
            batch_size=settings.inference_batch_size,
        )
    if kind == "tfidf":
        return TfidfTier(path)
    if kind == "none":
        raise RuntimeError("primary disabled by configuration")
    raise ValueError(f"unknown PRIMARY_KIND={kind!r}")


def _load_fallback(settings) -> Tier:
    kind = settings.fallback_kind.lower()
    if kind == "tfidf":
        return TfidfTier(settings.resolve(settings.fallback_path))
    if kind == "heuristic":
        return HeuristicTier()
    raise ValueError(f"unknown FALLBACK_KIND={kind!r}")


def build_ladder(settings) -> tuple[Ladder, dict]:
    """Load the primary if possible and always load a fallback.

    Returns the ladder plus a metadata dict used by /version and /readyz.
    """
    tiers: list[Tier] = []
    meta: dict = {
        "primary_loaded": False,
        "primary_error": None,
        "primary_model": None,
        "fallback_model": None,
        "fallback_error": None,
    }
    try:
        primary = _load_primary(settings)
        tiers.append(primary)
        meta["primary_loaded"] = True
        meta["primary_model"] = primary.model_id
        logger.info("loaded primary tier: %s (%s)", primary.model_id, primary.name)
    except Exception as exc:  # noqa: BLE001
        meta["primary_error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("primary model unavailable: %s", meta["primary_error"])

    if settings.fallback_kind.lower() != "none":
        try:
            fallback = _load_fallback(settings)
            if not tiers or fallback.model_id != tiers[0].model_id:
                tiers.append(fallback)
            meta["fallback_model"] = fallback.model_id
            logger.info("loaded fallback tier: %s (%s)", fallback.model_id, fallback.name)
        except Exception as exc:  # noqa: BLE001
            meta["fallback_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("fallback model unavailable: %s", meta["fallback_error"])

    if settings.heuristic_enabled and all(tier.name != "heuristic" for tier in tiers):
        tiers.append(HeuristicTier())
        logger.info("loaded heuristic last-resort tier")

    if not tiers:
        raise RuntimeError(
            f"No model tier could be loaded (primary={meta['primary_error']}, fallback={meta['fallback_error']})"
        )

    ladder = Ladder(
        tiers,
        primary_enabled=settings.primary_enabled,
        breaker_threshold=settings.breaker_threshold,
        breaker_cooldown_s=settings.breaker_cooldown_s,
        primary_timeout_s=settings.primary_timeout_ms / 1000.0,
        primary_loaded=meta["primary_loaded"],
    )
    return ladder, meta


def result_to_prediction(
    result: BatchResult,
    row: int,
    *,
    cached: bool,
    request_id: str,
    latency_ms: float,
    model_version: str,
) -> Prediction:
    probs = result.probs[row]
    label = ID2LABEL[int(np.argmax(probs))]
    return Prediction(
        label=label,
        confidence=float(np.max(probs)),
        probs={LABELS[i]: float(probs[i]) for i in range(len(LABELS))},
        model=result.model_id,
        model_version=model_version,
        model_tier=result.tier,  # type: ignore[arg-type]
        cached=cached,
        degraded=result.degraded,
        latency_ms=round(latency_ms, 3),
        request_id=request_id,
    )


def normalize_pair(text1: str, text2: str) -> tuple[str, str]:
    return clean_text(text1), clean_text(text2)
