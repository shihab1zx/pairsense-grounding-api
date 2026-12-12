"""PairSense inference API.

Endpoints
---------
POST /v1/nli          one ordered phrase pair -> one official label
POST /v1/nli:batch    up to 64 ordered pairs
POST /v1/pairs        both directions + reversal-consistency decoding
GET  /healthz         liveness
GET  /readyz          readiness (degraded if the primary model is down)
GET  /metrics         Prometheus exposition
GET  /version         model + build metadata
POST /admin/model     enable/disable the primary tier (failure demo)
POST /admin/cache/clear
GET  /admin/state     circuit-breaker and cache state
"""

import asyncio
import hashlib
import json
import logging
import os
import secrets
import sys
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .batching import Batcher, QueueFull
from .cache import NullCache, build_cache
from .config import SERVICE_VERSION, Settings, get_settings
from .labels import LABELS, REV_PERM, REVERSIBLE_LABELS, reverse_label
from .metrics import (
    CACHE_EVENTS,
    MODEL_INFO,
    PAIRS,
    PRIMARY_ENABLED,
    PRIMARY_LOADED,
    REJECTED,
    REQUESTS,
    REQUEST_LATENCY,
)
from .models import AllModelsFailed, build_ladder
from .schemas import (
    BatchRequest,
    BatchResponse,
    Health,
    ModelState,
    ModelToggle,
    PairRequest,
    PairResponse,
    PairSide,
    Prediction,
    probs_dict,
)

logger = logging.getLogger("pairsense.api")


# ----------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for noisy in ("uvicorn.access", "httpx", "urllib3"):
        logging.getLogger(noisy).setLevel("WARNING")


# ----------------------------------------------------------------------------- helpers
class RateLimiter:
    def __init__(self, limit_per_min: int):
        self.limit = limit_per_min
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, identity: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        async with self._lock:
            bucket = self._events[identity]
            while bucket and now - bucket[0] > 60.0:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry_after = max(1, int(60.0 - (now - bucket[0])))
                return False, retry_after
            bucket.append(now)
        return True, 0


def symmetrize(p: np.ndarray, q: np.ndarray, mode: str) -> np.ndarray:
    """p = probs(t1,t2); q = probs(t2,t1). See the notebook for the ablation."""
    if mode == "none":
        return p
    q_rev = q[list(REV_PERM)]
    if mode == "symmetric_neg":
        return 0.5 * (p + q_rev)
    if mode == "reversible_only":
        out = p.copy()
        rev_ids = [LABELS.index(label) for label in REVERSIBLE_LABELS]
        out[rev_ids] = 0.5 * (p[rev_ids] + q_rev[rev_ids])
        return out / out.sum(keepdims=True)
    raise ValueError(f"unknown decoding mode {mode!r}")


def _cache_key(version: str, model_identity: str, text1: str, text2: str) -> str:
    digest = hashlib.sha256(f"{version}|{model_identity}|{text1}|{text2}".encode("utf-8")).hexdigest()
    return f"pairsense:v1:{digest}"


# ----------------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started_at = time.time()
        ladder, meta = build_ladder(settings)
        cache = (
            await build_cache(settings.redis_url, ttl_s=settings.cache_ttl_s, max_items=settings.cache_max_items)
            if settings.cache_enabled
            else NullCache()
        )
        batcher = Batcher(
            ladder,
            max_batch=settings.inference_batch_size,
            max_wait_ms=settings.max_batch_wait_ms,
            max_inflight=settings.max_inflight,
            workers=max(1, int(os.getenv("INFERENCE_WORKERS", "1"))),
            request_timeout_s=settings.request_timeout_ms / 1000.0,
        )
        await batcher.start()
        app.state.settings = settings
        app.state.ladder = ladder
        app.state.model_meta = meta
        app.state.cache = cache
        app.state.batcher = batcher
        app.state.limiter = RateLimiter(settings.rate_limit_per_min)
        PRIMARY_ENABLED.set(1 if settings.primary_enabled else 0)
        PRIMARY_LOADED.set(1 if meta.get("primary_loaded") else 0)
        MODEL_INFO.labels(
            settings.model_version,
            meta.get("primary_model") or "unavailable",
            meta.get("fallback_model") or "unavailable",
        ).set(1)
        logger.info(
            "service ready",
            extra={"extra_fields": {"version": SERVICE_VERSION, "tiers": [t.name for t in ladder.tiers], **meta}},
        )
        try:
            yield
        finally:
            await batcher.stop()
            ladder.close()
            await cache.close()

    docs_url = "/docs" if settings.enable_docs else None
    openapi_url = "/openapi.json" if settings.enable_docs else None
    app = FastAPI(
        title="PairSense Grounding API",
        description=(
            "Directional phrase-level NLI for claim verification. "
            "Model: SemEval-2027 Task 2 DiCo-NLI Track 1 (English)."
        ),
        version=SERVICE_VERSION,
        lifespan=lifespan,
        docs_url=docs_url,
        openapi_url=openapi_url,
        redoc_url=None,
    )

    # ---------------------------------------------------------------- auth
    def authenticate(x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
        if not settings.api_keys:
            return "anonymous"
        if not x_api_key:
            raise HTTPException(status_code=401, detail="missing X-API-Key")
        for candidate in settings.api_keys:
            if secrets.compare_digest(candidate, x_api_key):
                return x_api_key
        raise HTTPException(status_code=403, detail="invalid API key")

    async def rate_limited(identity: Annotated[str, Depends(authenticate)]) -> str:
        allowed, retry_after = await app.state.limiter.check(identity)
        if not allowed:
            REJECTED.labels("rate_limit").inc()
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )
        return identity

    def require_admin(x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None) -> None:
        if not settings.admin_token:
            raise HTTPException(status_code=403, detail="admin API disabled (ADMIN_TOKEN unset)")
        if not x_admin_token or not secrets.compare_digest(settings.admin_token, x_admin_token):
            raise HTTPException(status_code=403, detail="invalid admin token")

    # ---------------------------------------------------------------- middleware
    @app.middleware("http")
    async def observability(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        if len(request_id) > 64:
            request_id = request_id[:64]
        request.state.request_id = request_id
        request.state.started = time.perf_counter()

        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > 2_000_000:
            return JSONResponse({"detail": "payload too large", "request_id": request_id}, status_code=413)

        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - started
            route = request.scope.get("route")
            endpoint = getattr(route, "path", request.url.path)
            REQUESTS.labels(endpoint, request.method, str(status)).inc()
            REQUEST_LATENCY.labels(endpoint).observe(elapsed)
            response_headers = {
                "X-Request-ID": request_id,
                "X-Response-Time-Ms": f"{elapsed * 1000:.1f}",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            }
            # The response object is created inside call_next; set headers if possible.
            if "response" in locals():
                for key, value in response_headers.items():
                    response.headers[key] = value
            if settings.access_log or status >= 500:
                logger.log(
                    logging.INFO if status < 500 else logging.ERROR,
                    "request",
                    extra={
                        "extra_fields": {
                            "request_id": request_id,
                            "method": request.method,
                            "path": request.url.path,
                            "status": status,
                            "ms": round(elapsed * 1000, 2),
                            "api_key": (request.headers.get("X-API-Key") or "-")[:6],
                        }
                    },
                )

    @app.exception_handler(AllModelsFailed)
    async def all_models_failed_handler(request: Request, exc: AllModelsFailed):
        REJECTED.labels("all_models_failed").inc()
        return JSONResponse(
            status_code=503,
            content={"detail": "all model tiers failed", "error": str(exc), "request_id": getattr(request.state, "request_id", "")},
            headers={"Retry-After": "2"},
        )

    @app.exception_handler(QueueFull)
    async def queue_full_handler(request: Request, exc: QueueFull):
        return JSONResponse(
            status_code=503,
            content={"detail": "inference queue full", "request_id": getattr(request.state, "request_id", "")},
            headers={"Retry-After": "1"},
        )

    # ---------------------------------------------------------------- prediction core
    def active_model_identity() -> str:
        """Identity of the model that actually serves this process.

        If the configured primary failed to load, the fallback is the active
        model.  Including this in the cache key prevents probabilities produced
        by a different artifact from being served after a config change.
        """
        meta = app.state.model_meta
        loaded = bool(meta.get("primary_loaded"))
        model = meta.get("primary_model") if loaded else meta.get("fallback_model")
        # The kill switch changes which tier serves traffic without restarting.
        # Including it also prevents stale primary hits after a distributed
        # cache flush leaves another replica's local cache warm.  The loaded
        # flag separates a cached fallback response from a later healthy
        # primary process sharing the same Redis instance.
        return (
            f"{settings.primary_kind}:{model or 'none'}:loaded={int(loaded)}:"
            f"enabled={int(app.state.ladder.primary_enabled)}"
        )

    async def predict_one(text1: str, text2: str) -> tuple[np.ndarray, str, str, bool]:
        from .features import clean_text

        t1, t2 = clean_text(text1), clean_text(text2)
        key = _cache_key(settings.model_version, active_model_identity(), t1, t2)
        cached = await app.state.cache.get(key)
        if cached is not None:
            CACHE_EVENTS.labels("hit").inc()
            return (
                np.asarray(cached["probs"], dtype=float),
                cached["tier"],
                cached["model"],
                True,
            )
        CACHE_EVENTS.labels("miss").inc()
        result = await app.state.batcher.submit(t1, t2)
        await app.state.cache.set(
            key,
            {"probs": [float(x) for x in result.probs[0]], "tier": result.tier, "model": result.model_id},
        )
        return result.probs[0], result.tier, result.model_id, False

    def build_prediction(probs, tier, model, cached, request: Request, started: float) -> Prediction:
        label_idx = int(np.argmax(probs))
        return Prediction(
            label=LABELS[label_idx],
            confidence=float(np.max(probs)),
            probs=probs_dict(probs),
            model=model,
            model_version=settings.model_version,
            model_tier=tier,
            cached=cached,
            degraded=tier != "primary",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            request_id=request.state.request_id,
        )

    # ---------------------------------------------------------------- routes
    @app.post("/v1/nli", response_model=Prediction, response_model_exclude_none=True)
    async def nli(payload: PairRequest, request: Request, _: Annotated[str, Depends(rate_limited)]):
        started = time.perf_counter()
        probs, tier, model, cached = await predict_one(payload.text1, payload.text2)
        prediction = build_prediction(probs, tier, model, cached, request, started)
        if prediction.model_tier == "primary":
            request.state.tier = tier
        return prediction

    @app.post("/v1/nli:batch", response_model=BatchResponse)
    async def nli_batch(payload: BatchRequest, request: Request, _: Annotated[str, Depends(rate_limited)]):
        started = time.perf_counter()
        if len(payload.pairs) > settings.max_batch_items:
            REJECTED.labels("batch_too_large").inc()
            raise HTTPException(status_code=413, detail=f"max {settings.max_batch_items} pairs per batch")
        outcomes = await asyncio.gather(
            *(predict_one(pair.text1, pair.text2) for pair in payload.pairs)
        )
        results = [
            build_prediction(probs, tier, model, cached, request, started)
            for probs, tier, model, cached in outcomes
        ]
        return BatchResponse(
            results=results,
            count=len(results),
            request_id=request.state.request_id,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    @app.post("/v1/pairs", response_model=PairResponse)
    async def pairs(payload: PairRequest, request: Request, _: Annotated[str, Depends(rate_limited)]):
        started = time.perf_counter()
        from .features import clean_text

        forward_task = predict_one(payload.text1, payload.text2)
        reverse_task = predict_one(payload.text2, payload.text1)
        (p, tier, model, cached_p), (q, q_tier, q_model, cached_q) = await asyncio.gather(forward_task, reverse_task)
        if settings.decoding == "none":
            forward_probs, reverse_probs = p, q
        else:
            forward_probs = symmetrize(p, q, settings.decoding)
            reverse_probs = forward_probs[list(REV_PERM)]
        f_idx, r_idx = int(np.argmax(forward_probs)), int(np.argmax(reverse_probs))
        f_label, r_label = LABELS[f_idx], LABELS[r_idx]
        consistent = f_label in REVERSIBLE_LABELS and r_label == reverse_label(f_label)
        PAIRS.labels("true" if consistent else "false").inc()
        rank = {"primary": 0, "fallback": 1, "heuristic": 2}
        tier = tier if rank[tier] >= rank[q_tier] else q_tier
        model = model if model == q_model else f"{model}+{q_model}"
        return PairResponse(
            forward=PairSide(
                label=f_label, confidence=float(forward_probs[f_idx]), probs=probs_dict(forward_probs)
            ),
            reverse=PairSide(
                label=r_label, confidence=float(reverse_probs[r_idx]), probs=probs_dict(reverse_probs)
            ),
            consistent=consistent,
            decoding=settings.decoding,  # type: ignore[arg-type]
            model=model,
            model_version=settings.model_version,
            model_tier=tier,  # type: ignore[arg-type]
            cached=cached_p and cached_q,
            degraded=tier != "primary",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            request_id=request.state.request_id,
        )

    # ---------------------------------------------------------------- health / meta
    @app.get("/healthz", response_model=Health)
    async def healthz():
        meta = app.state.model_meta
        degraded = not (app.state.ladder.primary_enabled and meta.get("primary_loaded"))
        return Health(
            status="degraded" if degraded else "ok",
            service_version=SERVICE_VERSION,
            model_version=settings.model_version,
            primary_loaded=bool(meta.get("primary_loaded")),
            primary_enabled=bool(app.state.ladder.primary_enabled),
            redis=app.state.cache.backend == "redis",
            labels=list(LABELS),
        )

    @app.get("/readyz")
    async def readyz(response: Response):
        if not app.state.ladder.tiers:
            raise HTTPException(status_code=503, detail="no model tiers")
        meta = app.state.model_meta
        degraded = not (app.state.ladder.primary_enabled and meta.get("primary_loaded"))
        if degraded:
            response.status_code = 200
            response.headers["X-Model-Degraded"] = "1"
        return {
            "status": "degraded" if degraded else "ok",
            "primary_loaded": bool(meta.get("primary_loaded")),
            "primary_enabled": bool(app.state.ladder.primary_enabled),
            "tiers": [tier.name for tier in app.state.ladder.tiers],
            "cache": app.state.cache.backend,
        }

    @app.get("/metrics")
    async def metrics(x_metrics_token: Annotated[str | None, Header(alias="X-Metrics-Token")] = None):
        if settings.metrics_token and (
            not x_metrics_token or not secrets.compare_digest(settings.metrics_token, x_metrics_token)
        ):
            raise HTTPException(status_code=403, detail="invalid metrics token")
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/version")
    async def version():
        meta = app.state.model_meta
        return {
            "service": "pairsense-grounding-api",
            "service_version": SERVICE_VERSION,
            "model_version": settings.model_version,
            "task": "SemEval-2027 Task 2 DiCo-NLI (Track 1, English)",
            "labels": list(LABELS),
            "tiers": [
                {"name": tier.name, "model": tier.model_id} for tier in app.state.ladder.tiers
            ],
            "primary_loaded": bool(meta.get("primary_loaded")),
            "primary_error": meta.get("primary_error"),
            "decoding": settings.decoding,
            "cache_backend": app.state.cache.backend,
            "git_sha": os.getenv("GIT_SHA", "unknown"),
            "started_at": app.state.started_at,
        }

    # ---------------------------------------------------------------- admin / demo
    @app.get("/admin/state", response_model=ModelState, dependencies=[Depends(require_admin)])
    async def admin_state():
        meta = app.state.model_meta
        return ModelState(
            primary_enabled=bool(app.state.ladder.primary_enabled),
            primary_loaded=bool(meta.get("primary_loaded")),
            primary_model=meta.get("primary_model"),
            fallback_loaded=bool(meta.get("fallback_model")),
            fallback_model=meta.get("fallback_model"),
            breakers=app.state.ladder.snapshot(),
            cache_backend=app.state.cache.backend,
        )

    @app.post("/admin/model", response_model=ModelState, dependencies=[Depends(require_admin)])
    async def admin_model(toggle: ModelToggle):
        app.state.ladder.set_primary(toggle.primary_enabled)
        PRIMARY_ENABLED.set(1 if toggle.primary_enabled else 0)
        # Cached probabilities carry the tier that produced them.  Flush them on
        # every toggle so a kill switch can never be bypassed by a stale hit.
        await app.state.cache.clear()
        meta = app.state.model_meta
        return ModelState(
            primary_enabled=bool(app.state.ladder.primary_enabled),
            primary_loaded=bool(meta.get("primary_loaded")),
            primary_model=meta.get("primary_model"),
            fallback_loaded=bool(meta.get("fallback_model")),
            fallback_model=meta.get("fallback_model"),
            breakers=app.state.ladder.snapshot(),
            cache_backend=app.state.cache.backend,
        )

    @app.post("/admin/cache/clear", dependencies=[Depends(require_admin)])
    async def admin_cache_clear():
        await app.state.cache.clear()
        return {"cleared": True, "backend": app.state.cache.backend}

    @app.get("/", include_in_schema=False)
    async def root():
        return PlainTextResponse(
            "PairSense Grounding API\n"
            f"version {SERVICE_VERSION} | model {settings.model_version}\n"
            "POST /v1/nli | POST /v1/nli:batch | POST /v1/pairs | GET /healthz /readyz /version\n"
        )

    return app


app = create_app()
