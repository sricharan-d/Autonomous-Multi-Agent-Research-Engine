"""
agents/base.py
Abstract base class for all research-engine agents.
Provides: retry logic, rate limiting, structured logging, error propagation.
"""
from __future__ import annotations

import asyncio
import time
import threading
from abc import ABC, abstractmethod
from typing import Any

import structlog
from tenacity import (
    AsyncRetrying,
    RetryError,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
)

from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)


# ── Token-bucket rate limiter ─────────────────────────────────────────────────

class RateLimiter:
    """Thread-safe token-bucket rate limiter."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self._rate = rate                        # tokens / second
        self._capacity = capacity or rate * 2   # burst capacity
        self._tokens = self._capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now

    def acquire(self, tokens: float = 1.0) -> None:
        """Block until a token is available."""
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
            time.sleep(1.0 / self._rate)


# ── Base Agent ────────────────────────────────────────────────────────────────

class BaseAgent(ABC):
    """
    Abstract base for all pipeline agents.

    Subclasses must implement `_run(state)` which returns a partial
    state update dict.  `run()` wraps it with retry + rate limiting.
    """

    name: str = "base_agent"
    max_retries: int = settings.agent_max_retries
    rate_limiter: RateLimiter | None = None

    def __init__(self) -> None:
        self._log = structlog.get_logger(self.__class__.__name__)

    @abstractmethod
    def _run(self, state: ResearchState) -> dict[str, Any]:
        """Core agent logic. Return partial state update dict."""
        ...

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Public entry point. Applies rate limiting and retry with backoff.
        On repeated failure, appends to state['errors'] rather than crashing.
        """
        if self.rate_limiter:
            self.rate_limiter.acquire()

        self._log.info(f"{self.name}.start", iteration=state.get("iteration_count", 0))

        for attempt in range(1, self.max_retries + 1):
            try:
                result = self._run(state)
                self._log.info(f"{self.name}.done", attempt=attempt)
                # Append agent log entry
                log_entry = {"agent": self.name, "status": "success", "attempt": attempt}
                return {**result, "agent_logs": [log_entry]}
            except Exception as exc:
                self._log.warning(
                    f"{self.name}.retry",
                    attempt=attempt,
                    max_retries=self.max_retries,
                    error=str(exc),
                )
                if attempt == self.max_retries:
                    self._log.error(f"{self.name}.failed", error=str(exc))
                    log_entry = {"agent": self.name, "status": "failed", "error": str(exc)}
                    return {
                        "errors": [f"{self.name}: {exc}"],
                        "agent_logs": [log_entry],
                    }
                _backoff = min(2 ** attempt, 30)
                time.sleep(_backoff)

        return {}  # unreachable
