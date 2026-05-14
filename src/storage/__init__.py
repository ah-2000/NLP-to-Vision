"""Phase 3 — vector storage and clip buffer."""
from .base import VectorRecord, VectorStore, SearchHit
from .factory import build_vector_store
from .clip_buffer import ClipBuffer

__all__ = [
    "VectorRecord",
    "VectorStore",
    "SearchHit",
    "build_vector_store",
    "ClipBuffer",
]
