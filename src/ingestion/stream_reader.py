"""Unified stream reader: RTSP, video file, webcam, HTTP/MJPEG."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, Union

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float          # unix epoch seconds
    frame_index: int
    camera_id: str


def open_stream(source: Union[str, int]) -> cv2.VideoCapture:
    """Open any supported source. Integers become webcam indices; strings are
    passed directly to OpenCV (which handles RTSP / HTTP / file paths)."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        cap = cv2.VideoCapture(int(source))
    elif isinstance(source, str) and source.startswith("rtsp://"):
        # Force TCP transport — UDP over WiFi drops packets and corrupts frames.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream: {source}")
    return cap


class StreamReader:
    """Iterates frames from a single source."""

    def __init__(self, camera_id: str, source: Union[str, int]):
        self.camera_id = camera_id
        self.source = source
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> "StreamReader":
        self._cap = open_stream(self.source)
        return self

    def __exit__(self, *_exc) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self) -> Iterator[Frame]:
        import time
        assert self._cap is not None, "StreamReader must be used as a context manager"
        # For finite files we prefer the video's intrinsic timestamp so the
        # sampler can downsample to N fps. For live streams (webcam, RTSP) the
        # POS_MSEC clock is unreliable, so fall back to wall-clock.
        is_live = isinstance(self.source, int) or (
            isinstance(self.source, str) and self.source.startswith(("rtsp://", "http://", "https://"))
        )
        idx = 0
        while True:
            ok, img = self._cap.read()
            if not ok:
                break
            if is_live:
                ts = time.time()
            else:
                ts_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                ts = ts_ms / 1000.0 if ts_ms > 0 else float(idx) / 30.0
            yield Frame(
                image=img,
                timestamp=ts,
                frame_index=idx,
                camera_id=self.camera_id,
            )
            idx += 1
