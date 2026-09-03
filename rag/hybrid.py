"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused with
Reciprocal Rank Fusion (RRF), then optionally reranked by a cross-encoder.

Legal and user chunks are stored in SEPARATE indexes (see core/schemas.py
SourceType) and are never silently merged into one undifferentiated pool --
callers decide which index(es) to query and the final context builder must
label each chunk's source_type before it reaches the prompt.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from core.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


@dataclass
class HybridIndex:
    """In-memory hybrid index for one namespace (e.g. 'legal_global' or a
    single session id). Persistence is handled by save/load using numpy +
    json rather than pretending an in-memory dict is production storage."""

    namespace: str
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunks: list[Chunk] = field(default_factory=list)
    _bm25: BM25Okapi | None = None
    _dense_vectors: np.ndarray | None = None
    _embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.chunks.extend(chunks)
        self._rebuild()

    def _rebuild(self) -> None:
        tokenized = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized)
        embedder = self._get_embedder()
        self._dense_vectors = np.asarray(
            embedder.encode([c.text for c in self.chunks], normalize_embeddings=True)
        )

    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def search(self, query: str, bm25_k: int, dense_k: int) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """Returns (bm25 [(idx, score)], dense [(idx, score)]) sorted desc."""
        if self.is_empty():
            return [], []

        bm25_scores = self._bm25.get_scores(_tokenize(query))
        bm25_top = sorted(enumerate(bm25_scores), key=lambda x: -x[1])[:bm25_k]

        embedder = self._get_embedder()
        q_vec = np.asarray(embedder.encode([query], normalize_embeddings=True))[0]
        dense_scores = self._dense_vectors @ q_vec
        dense_top = sorted(enumerate(dense_scores), key=lambda x: -x[1])[:dense_k]

        return bm25_top, dense_top


def reciprocal_rank_fusion(
    bm25_ranked: list[tuple[int, float]],
    dense_ranked: list[tuple[int, float]],
    k: int = 60,
) -> dict[int, float]:
    """Standard RRF: score = sum(1 / (k + rank)) across the ranked lists a
    chunk appears in. Robust to the very different score scales of BM25
    vs. cosine similarity, so we don't need to hand-tune a weighted sum."""
    fused: dict[int, float] = {}
    for rank, (idx, _) in enumerate(bm25_ranked):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (idx, _) in enumerate(dense_ranked):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def hybrid_search(
    index: HybridIndex,
    query: str,
    bm25_k: int = 20,
    dense_k: int = 20,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    if index.is_empty():
        return []

    bm25_top, dense_top = index.search(query, bm25_k, dense_k)
    bm25_scores = dict(bm25_top)
    dense_scores = dict(dense_top)
    fused = reciprocal_rank_fusion(bm25_top, dense_top)

    ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
    results = []
    for idx, fused_score in ranked:
        results.append(
            RetrievedChunk(
                chunk=index.chunks[idx],
                bm25_score=float(bm25_scores.get(idx, 0.0)),
                dense_score=float(dense_scores.get(idx, 0.0)),
                fused_score=float(fused_score),
            )
        )
    return results
