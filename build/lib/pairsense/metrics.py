"""Prometheus metrics for the PairSense inference API."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "pairsense_requests_total",
    "HTTP requests handled, by endpoint and status code.",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "pairsense_request_duration_seconds",
    "End-to-end HTTP request latency.",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0),
)
INFERENCE_LATENCY = Histogram(
    "pairsense_inference_duration_seconds",
    "Model inference latency per batch.",
    ["tier"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0, 2.0),
)
BATCH_SIZE = Histogram(
    "pairsense_batch_size",
    "Number of pairs coalesced into one inference call.",
    buckets=(1, 2, 4, 8, 16, 24, 32, 48, 64),
)
CACHE_EVENTS = Counter(
    "pairsense_cache_events_total",
    "Cache hits, misses and errors.",
    ["event"],
)
MODEL_TIER = Counter(
    "pairsense_model_tier_total",
    "Predictions served by each tier.",
    ["tier"],
)
FALLBACKS = Counter(
    "pairsense_fallback_total",
    "Fallback transitions, by failing tier.",
    ["from_tier", "to_tier"],
)
MODEL_ERRORS = Counter(
    "pairsense_model_errors_total",
    "Model inference failures.",
    ["tier"],
)
REJECTED = Counter(
    "pairsense_rejected_total",
    "Rejected requests, by reason.",
    ["reason"],
)
PAIRS = Counter(
    "pairsense_pairs_total",
    "Paired requests, by consistency outcome.",
    ["consistent"],
)
QUEUE_DEPTH = Gauge("pairsense_queue_depth", "Pairs waiting for an inference batch.")
INFLIGHT = Gauge("pairsense_inflight", "Pairs currently in the batching pipeline.")
CIRCUIT_OPEN = Gauge("pairsense_circuit_open", "1 when a model tier circuit breaker is open.", ["tier"])
PRIMARY_ENABLED = Gauge("pairsense_primary_enabled", "1 when the primary model is enabled.")
PRIMARY_LOADED = Gauge(
    "pairsense_primary_loaded",
    "1 when the configured primary model artifact is loaded.",
)
CACHE_ITEMS = Gauge("pairsense_cache_items", "In-process cache entries (Redis-backed caches report locally).")
MODEL_INFO = Gauge(
    "pairsense_model_info",
    "Static model metadata (value is always 1).",
    ["version", "primary_model", "fallback_model"],
)
