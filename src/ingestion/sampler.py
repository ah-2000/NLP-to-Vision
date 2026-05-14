"""Down-sample a frame stream to a target fps for indexing."""
from __future__ import annotations


class FrameSampler:
    def __init__(self, target_fps: float = 2.0):
        if target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        self._interval = 1.0 / target_fps
        self._last_ts: float | None = None

    def should_sample(self, timestamp: float) -> bool:
        if self._last_ts is None or (timestamp - self._last_ts) >= self._interval:
            self._last_ts = timestamp
            return True
        return False
