"""Two-level cache: Redis when available, bounded in-process LRU otherwise.

The cache stores *raw directional probabilities* keyed by
``model_version | model_identity | text1 | text2``.  ``model_identity`` covers
the primary kind, loaded artifact, load status and kill-switch state. Pair-level
consistency decoding is applied after the cache, so cached and fresh requests
are bit-identical.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from typing import Any

from .metrics import CACHE_EVENTS, CACHE_ITEMS

logger = logging.getLogger(__name__)


class NullCache:
    """Explicit no-op cache used when ``CACHE_ENABLED=false``.

    Disabling the cache must bypass it at runtime (every request runs the model)
    rather than silently falling back to the in-process LRU.
    """

    backend = "none"

    async def get(self, key: str) -> None:
        return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        return None

    async def clear(self) -> None:
        return None

    async def close(self) -> None:
        return None


class MemoryCache:
    backend = "memory"

    def __init__(self, max_items: int, ttl_s: int):
        self._data: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._max_items = max_items
        self._ttl = ttl_s
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> dict[str, Any] | None:
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < time.time():
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        async with self._lock:
            self._data[key] = (time.time() + self._ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self._max_items:
                self._data.popitem(last=False)
            CACHE_ITEMS.set(len(self._data))

    async def clear(self) -> None:
        async with self._lock:
            self._data.clear()
            CACHE_ITEMS.set(0)

    async def close(self) -> None:
        return None


class RedisCache:
    backend = "redis"

    def __init__(self, client, ttl_s: int, max_items: int):
        self._client = client
        self._ttl = ttl_s
        self._local = MemoryCache(max_items=max_items, ttl_s=ttl_s)

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._client.get(key)
        except Exception as exc:  # pragma: no cover - depends on Redis health
            CACHE_EVENTS.labels("error").inc()
            logger.warning("redis get failed: %s", exc)
            return await self._local.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        try:
            await self._client.set(key, json.dumps(value, separators=(",", ":")), ex=self._ttl)
        except Exception as exc:  # pragma: no cover
            CACHE_EVENTS.labels("error").inc()
            logger.warning("redis set failed: %s", exc)
        await self._local.set(key, value)

    async def clear(self) -> None:
        try:
            await self._client.flushdb()
        except Exception as exc:  # pragma: no cover
            logger.warning("redis flush failed: %s", exc)
        await self._local.clear()

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except Exception:  # pragma: no cover
            pass


async def build_cache(redis_url: str, *, ttl_s: int, max_items: int):
    if not redis_url:
        return MemoryCache(max_items=max_items, ttl_s=ttl_s)
    try:
        from redis.asyncio import Redis

        client = Redis.from_url(redis_url, socket_connect_timeout=1.0, socket_timeout=1.0)
        await asyncio.wait_for(client.ping(), timeout=1.5)
        logger.info("connected to Redis cache at %s", redis_url)
        return RedisCache(client, ttl_s=ttl_s, max_items=max_items)
    except Exception as exc:
        logger.warning("Redis unavailable (%s); using in-process LRU cache", exc)
        return MemoryCache(max_items=max_items, ttl_s=ttl_s)
