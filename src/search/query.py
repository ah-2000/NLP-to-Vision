"""Text-to-video search. Encodes the user's prompt with CLIP and runs
cosine-similarity search against the vector store."""
from __future__ import annotations

from typing import List

from src.embeddings import ClipEncoder
from src.storage import SearchHit, VectorStore


class SemanticSearcher:
    def __init__(
        self,
        encoder: ClipEncoder,
        store: VectorStore,
        top_k: int = 10,
        score_threshold: float = 0.0,
    ):
        self.encoder = encoder
        self.store = store
        self.top_k = top_k
        self.score_threshold = score_threshold

    def query(self, text: str, top_k: int | None = None) -> List[SearchHit]:
        vec = self.encoder.encode_text([text])[0]
        hits = self.store.search(vec, top_k=top_k or self.top_k)
        return [h for h in hits if h.score >= self.score_threshold]
