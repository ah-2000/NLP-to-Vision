"""Rolling on-disk buffer of recent frames per camera. When a frame is
indexed, we slice out a short clip around it for playback."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Dict, Tuple

import cv2
import numpy as np


class ClipBuffer:
    def __init__(self, out_dir: str | Path, buffer_seconds: int = 5, fps_hint: float = 15.0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_seconds = buffer_seconds
        self.fps_hint = fps_hint
        # camera_id -> deque of (timestamp, frame)
        self._buffers: Dict[str, Deque[Tuple[float, np.ndarray]]] = {}

    def push(self, camera_id: str, timestamp: float, frame: np.ndarray) -> None:
        buf = self._buffers.setdefault(camera_id, deque())
        buf.append((timestamp, frame))
        cutoff = timestamp - self.buffer_seconds
        while buf and buf[0][0] < cutoff:
            buf.popleft()

    def save_clip(self, camera_id: str, anchor_ts: float, record_id: str) -> str:
        """Persist whatever is currently buffered for `camera_id` as a .mp4."""
        buf = self._buffers.get(camera_id)
        if not buf:
            return ""
        frames = [f for _, f in buf]
        if not frames:
            return ""
        h, w = frames[0].shape[:2]
        path = self.out_dir / f"{camera_id}_{record_id}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, self.fps_hint, (w, h))
        try:
            for f in frames:
                writer.write(f)
        finally:
            writer.release()
        return str(path)
