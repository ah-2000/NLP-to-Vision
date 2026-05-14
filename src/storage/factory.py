"""Build the configured vector store."""
from __future__ import annotations

from config.settings import StorageConfig

from .base import VectorStore


def build_vector_store(cfg: StorageConfig) -> VectorStore:
    if cfg.backend == "chroma":
        from .chroma_store import ChromaStore
        store: VectorStore = ChromaStore(cfg.chroma.persist_dir, cfg.collection)
    elif cfg.backend == "milvus":
        from .milvus_store import MilvusStore
        store = MilvusStore(
            cfg.milvus.host,
            cfg.milvus.port,
            cfg.collection,
            index_type=cfg.milvus.index_type,
            metric_type=cfg.milvus.metric_type,
        )
    else:
        raise ValueError(f"Unsupported storage backend: {cfg.backend}")

    store.ensure_collection(cfg.dim)
    return store
