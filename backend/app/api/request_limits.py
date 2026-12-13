"""Small per-process fixed-window limits for model-backed API routes."""

import threading
import time


class FixedWindowRateLimiter:
    def __init__(
        self,
        limits: dict[str, int],
        *,
        window_seconds: float = 60,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero.")
        if any(limit <= 0 for limit in limits.values()):
            raise ValueError("Request limits must be greater than zero.")
        self._limits = dict(limits)
        self._window_seconds = window_seconds
        self._windows: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        limit = self._limits.get(key)
        if limit is None:
            return None

        now = time.monotonic()
        with self._lock:
            window_start, count = self._windows.get(key, (now, 0))
            if now - window_start >= self._window_seconds:
                window_start, count = now, 0
            if count >= limit:
                return max(1.0, self._window_seconds - (now - window_start))
            self._windows[key] = (window_start, count + 1)
        return None
