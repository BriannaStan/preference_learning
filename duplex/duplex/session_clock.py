import time


class SessionClock:

    def __init__(self, *, time_limit_minutes=0.0, restored=None):
        restored = restored or {}
        self._elapsed = restored.get('elapsed_seconds', 0.0)
        self._limit = time_limit_minutes * 60 or restored.get('time_limit_seconds') or None
        self._started_at = None

    def start(self):
        if self._started_at is None:
            self._started_at = time.monotonic()

    def snapshot(self):
        elapsed = self._elapsed
        if self._started_at is not None:
            elapsed += time.monotonic() - self._started_at
        remaining = None if self._limit is None else max(0.0, self._limit - elapsed)
        return {
            'elapsed_seconds': elapsed,
            'time_limit_seconds': self._limit,
            'remaining_seconds': remaining,
        }
