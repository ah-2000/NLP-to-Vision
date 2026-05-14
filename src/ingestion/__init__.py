"""Phase 1 — stream ingestion and pre-processing."""
from .stream_reader import StreamReader, open_stream
from .motion_filter import MotionFilter
from .detector import ObjectDetector, Detection
from .sampler import FrameSampler

__all__ = [
    "StreamReader",
    "open_stream",
    "MotionFilter",
    "ObjectDetector",
    "Detection",
    "FrameSampler",
]
