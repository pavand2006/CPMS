"""Bounded in-memory sliding-window rate limiter for authentication endpoints.

Note: Single-process in-memory storage is suitable for local development and
single-worker evaluation only. Multi-instance production deployments require a
shared rate-limit store (e.g., Redis) or edge/WAF throttling.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Deque


class BoundedSlidingWindowLimiter:
    """Thread-safe sliding-window counter with bounded key capacity."""

    def __init__(self, *, max_keys: int = 10_000) -> None:
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: dict[str, Deque[float]] = {}

    def _prune_key(self, dq: Deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _evict_if_needed(self) -> None:
        if len(self._buckets) < self._max_keys:
            return
        # Remove empty buckets first, then oldest keys
        empty = [k for k, dq in self._buckets.items() if not dq]
        for k in empty:
            del self._buckets[k]
        while len(self._buckets) >= self._max_keys:
            oldest_key = next(iter(self._buckets))
            del self._buckets[oldest_key]

    def check(self, key: str, *, limit: int, window_seconds: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) without recording an event."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._buckets.get(key)
            if not dq:
                return True, 0
            self._prune_key(dq, cutoff)
            if not dq:
                del self._buckets[key]
                return True, 0
            if len(dq) >= limit:
                retry_after = max(1, math.ceil(dq[0] + window_seconds - now))
                return False, retry_after
            return True, 0

    def record(self, key: str, *, window_seconds: int) -> None:
        """Record an event timestamp under `key`."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if key not in self._buckets:
                self._evict_if_needed()
                self._buckets[key] = deque()
            dq = self._buckets[key]
            self._prune_key(dq, cutoff)
            dq.append(now)

    def reset_key(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


# Shared auth rate limiters (resettable in tests)
login_limiter = BoundedSlidingWindowLimiter(max_keys=10_000)
register_limiter = BoundedSlidingWindowLimiter(max_keys=10_000)

LOGIN_WINDOW_SECONDS = 300
LOGIN_MAX_IP_EMAIL = 5
LOGIN_MAX_EMAIL = 10
LOGIN_MAX_IP = 20

REGISTER_WINDOW_SECONDS = 300
REGISTER_MAX_IP = 10

predict_limiter = BoundedSlidingWindowLimiter(max_keys=10_000)
mutation_limiter = BoundedSlidingWindowLimiter(max_keys=10_000)

PREDICT_WINDOW_SECONDS = 60
PREDICT_MAX_PER_USER = 60

MUTATION_WINDOW_SECONDS = 60
MUTATION_MAX_PER_USER = 30
