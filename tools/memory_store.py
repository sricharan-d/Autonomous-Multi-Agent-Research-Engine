"""
tools/memory_store.py
Shared in-memory store with optional Redis backend and TTL support.
"""
from __future__ import annotations

import time
import threading
from typing import Any, Dict, Optional
import structlog

log = structlog.get_logger(__name__)


class InMemoryStore:
    """Thread-safe in-memory key-value store with optional TTL."""

    def __init__(self) -> None:
        self._store: Dict[str, tuple[Any, float | None]] = {}
        self._lock = threading.RLock()

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        expires_at = time.monotonic() + ttl if ttl else None
        with self._lock:
            self._store[key] = (value, expires_at)
        log.debug("memory_store.set", key=key, ttl=ttl)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return default
            value, expires_at = entry
            if expires_at and time.monotonic() > expires_at:
                del self._store[key]
                return default
            return value

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def exists(self, key: str) -> bool:
        return self.get(key) is not None

    def keys(self) -> list[str]:
        with self._lock:
            now = time.monotonic()
            return [
                k for k, (_, exp) in self._store.items()
                if exp is None or now <= exp
            ]

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RedisStore:
    """Redis-backed store with the same interface as InMemoryStore."""

    def __init__(self, url: str) -> None:
        import redis  # type: ignore
        self._client = redis.from_url(url, decode_responses=False)
        log.info("redis_store.connected", url=url)

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        import pickle
        data = pickle.dumps(value)
        if ttl:
            self._client.setex(key, int(ttl), data)
        else:
            self._client.set(key, data)

    def get(self, key: str, default: Any = None) -> Any:
        import pickle
        data = self._client.get(key)
        if data is None:
            return default
        return pickle.loads(data)

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def exists(self, key: str) -> bool:
        return bool(self._client.exists(key))

    def keys(self) -> list[str]:
        return [k.decode() for k in self._client.keys("*")]

    def clear(self) -> None:
        self._client.flushdb()


def get_store(use_redis: bool = False, redis_url: str = "") -> InMemoryStore | RedisStore:
    if use_redis and redis_url:
        try:
            return RedisStore(redis_url)
        except Exception as e:
            log.warning("redis_store.fallback", error=str(e))
    return InMemoryStore()


# Module-level singleton
from config.settings import settings as _settings

shared_store = get_store(
    use_redis=_settings.use_redis,
    redis_url=_settings.redis_url,
)
