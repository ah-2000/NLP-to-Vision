"""Abstract vector-store interface so Chroma and Milvus are interchangeable."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    camera_id: str
    timestamp: float
    clip_path: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    id: str
    score: float
    camera_id: str
    timestamp: float
    clip_path: str
    metadata: Dict[str, Any]


class VectorStore(ABC):
    @abstractmethod
    def ensure_collection(self, dim: int) -> None: ...

    @abstractmethod
    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, top_k: int = 10) -> List[SearchHit]: ...

    @abstractmethod
    def count(self) -> int: ...
