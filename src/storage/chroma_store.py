"""ChromaDB adapter."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import SearchHit, VectorRecord, VectorStore


class ChromaStore(VectorStore):
    def __init__(self, persist_dir: str, collection: str):
        import chromadb

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection_name = collection
        self._collection = None  # created in ensure_collection

    def ensure_collection(self, dim: int) -> None:
        # Chroma is dim-agnostic, but we still create the collection idempotently.
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine", "embedding_dim": dim},
        )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        assert self._collection is not None, "ensure_collection() first"
        if not records:
            return
        self._collection.upsert(
            ids=[r.id for r in records],
            embeddings=[r.vector.astype("float32").tolist() for r in records],
            metadatas=[
                {
                    "camera_id": r.camera_id,
                    "timestamp": r.timestamp,
                    "clip_path": r.clip_path,
                    **r.metadata,
                }
                for r in records
            ],
        )

    def search(self, query: np.ndarray, top_k: int = 10) -> List[SearchHit]:
        assert self._collection is not None, "ensure_collection() first"
        result = self._collection.query(
            query_embeddings=[query.astype("float32").tolist()],
            n_results=top_k,
        )
        hits: List[SearchHit] = []
        ids = result.get("ids", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for hit_id, meta, dist in zip(ids, metas, dists):
            # Chroma cosine returns 1 - cosine_similarity as "distance".
            score = 1.0 - float(dist)
            extra = {k: v for k, v in (meta or {}).items()
                     if k not in {"camera_id", "timestamp", "clip_path"}}
            hits.append(
                SearchHit(
                    id=hit_id,
                    score=score,
                    camera_id=str(meta.get("camera_id", "")),
                    timestamp=float(meta.get("timestamp", 0.0)),
                    clip_path=str(meta.get("clip_path", "")),
                    metadata=extra,
                )
            )
        return hits

    def count(self) -> int:
        assert self._collection is not None, "ensure_collection() first"
        return int(self._collection.count())
