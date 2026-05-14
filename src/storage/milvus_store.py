"""Milvus adapter."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import SearchHit, VectorRecord, VectorStore


class MilvusStore(VectorStore):
    def __init__(
        self,
        host: str,
        port: int,
        collection: str,
        index_type: str = "IVF_FLAT",
        metric_type: str = "COSINE",
    ):
        from pymilvus import connections

        self._collection_name = collection
        self._index_type = index_type
        self._metric_type = metric_type
        connections.connect(alias="default", host=host, port=str(port))
        self._collection = None

    def ensure_collection(self, dim: int) -> None:
        from pymilvus import (
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            utility,
        )

        if utility.has_collection(self._collection_name):
            self._collection = Collection(self._collection_name)
        else:
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
                FieldSchema(name="camera_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="timestamp", dtype=DataType.DOUBLE),
                FieldSchema(name="clip_path", dtype=DataType.VARCHAR, max_length=512),
            ]
            schema = CollectionSchema(fields, description="CLIP embeddings of surveillance frames")
            self._collection = Collection(self._collection_name, schema=schema)
            self._collection.create_index(
                field_name="vector",
                index_params={
                    "index_type": self._index_type,
                    "metric_type": self._metric_type,
                    "params": {"nlist": 1024},
                },
            )
        self._collection.load()

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        assert self._collection is not None, "ensure_collection() first"
        if not records:
            return
        data = [
            [r.id for r in records],
            [r.vector.astype("float32").tolist() for r in records],
            [r.camera_id for r in records],
            [float(r.timestamp) for r in records],
            [r.clip_path for r in records],
        ]
        self._collection.upsert(data)
        self._collection.flush()

    def search(self, query: np.ndarray, top_k: int = 10) -> List[SearchHit]:
        assert self._collection is not None, "ensure_collection() first"
        results = self._collection.search(
            data=[query.astype("float32").tolist()],
            anns_field="vector",
            param={"metric_type": self._metric_type, "params": {"nprobe": 16}},
            limit=top_k,
            output_fields=["camera_id", "timestamp", "clip_path"],
        )
        hits: List[SearchHit] = []
        if not results:
            return hits
        for hit in results[0]:
            entity = hit.entity
            hits.append(
                SearchHit(
                    id=str(hit.id),
                    score=float(hit.score),
                    camera_id=str(entity.get("camera_id")),
                    timestamp=float(entity.get("timestamp") or 0.0),
                    clip_path=str(entity.get("clip_path") or ""),
                    metadata={},
                )
            )
        return hits

    def count(self) -> int:
        assert self._collection is not None, "ensure_collection() first"
        return int(self._collection.num_entities)
