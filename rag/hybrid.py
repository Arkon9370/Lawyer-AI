"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused with
Reciprocal Rank Fusion (RRF), then optionally reranked by a cross-encoder.

Legal and user chunks are stored in SEPARATE indexes (see core/schemas.py
SourceType) and are never silently merged into one undifferentiated pool --
callers decide which index(es) to query and the final context builder must
label each chunk's source_type before it reaches the prompt.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace

import numpy as np
from rank_bm25 import BM25Okapi

from core.schemas import Chunk, DocumentStatus, RetrievedChunk

logger = logging.getLogger(__name__)


_STOP_WORDS = set(
    "a an and are as at be by can could do does for from how i in is it me my of on or our "
    "please section article should tell that the this to was what when where which who will with you".split()
)
_LEXICAL_ALIASES = {
    "renter": "tenant", "renters": "tenant", "tenants": "tenant",
    "refundable": "refund", "refunded": "refund", "refunding": "refund", "refunds": "refund",
    "drive": "driving", "drives": "driving", "vehicles": "vehicle",
    "evade": "evasion", "evading": "evasion",
}
_LEGAL_QUERY_FILLER = set(
    "india indian law laws legal legally rule rules explain regarding about provision provisions "
    "available does could should relevant under called using".split()
)


def _tokenize(text: str) -> list[str]:
    return [
        (word.lstrip("0") or "0") if word.isascii() and word.isdecimal() else _LEXICAL_ALIASES.get(word, word)
        for word in re.findall(r"[^\W_]+", text.casefold())
        if word not in _STOP_WORDS
    ]


def _search_text(chunk: Chunk) -> str:
    return " ".join(
        value for value in (
            chunk.text, chunk.title, chunk.document_id.replace("_", " "), chunk.section
        ) if value
    )


def legal_query_terms(query: str) -> set[str]:
    return set(_tokenize(query)) - _LEGAL_QUERY_FILLER


def supports_legal_query(terms: set[str], result: RetrievedChunk) -> bool:
    if not terms:
        return False
    if result.dense_score >= 0.72:
        return True
    required = max(min(2, len(terms)), (len(terms) + 1) // 2)
    locations = {}
    # Distant mentions within a long provision can refer to separate issues.
    for position, term in enumerate(_tokenize(_search_text(result.chunk))):
        if term in terms:
            locations[term] = position
            if sum(position - prior < 40 for prior in locations.values()) >= required:
                return True
    return False


@dataclass
class HybridIndex:
    """In-memory hybrid index for one namespace (e.g. 'legal_global' or a
    single session id). Persistence is handled by save/load using numpy +
    json rather than pretending an in-memory dict is production storage."""

    namespace: str
    embedding_model_name: str | None = "sentence-transformers/all-MiniLM-L6-v2"
    chunks: list[Chunk] = field(default_factory=list)
    _bm25: BM25Okapi | None = None
    _dense_vectors: np.ndarray | None = None
    _embedder = None

    def with_embeddings(self, model_name: str, embedder=None, *, vectors=None) -> HybridIndex:
        index = replace(self, embedding_model_name=model_name, _dense_vectors=vectors)
        index._embedder = embedder
        if vectors is None and self.chunks:
            index._dense_vectors = index._get_embedder().encode(
                [chunk.text for chunk in self.chunks], normalize_embeddings=True,
            )
        return index

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        by_id.update((chunk.chunk_id, chunk) for chunk in chunks)
        updated = list(by_id.values())
        tokenized = [_tokenize(_search_text(c)) or [""] for c in updated]
        bm25 = BM25Okapi(tokenized)
        vectors = None
        if self.embedding_model_name:
            embedder = self._get_embedder()
            vectors = np.asarray(
                embedder.encode([c.text for c in updated], normalize_embeddings=True)
            )
        self.chunks, self._bm25, self._dense_vectors = updated, bm25, vectors

    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def search(
        self, query: str, bm25_k: int, dense_k: int,
        statuses: frozenset[DocumentStatus] | None = None,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """Returns (bm25 [(idx, score)], dense [(idx, score)]) sorted desc."""
        if self.is_empty():
            return [], []
        eligible = None if statuses is None else {
            idx for idx, chunk in enumerate(self.chunks) if chunk.status in statuses
        }
        if statuses is not None and not eligible:
            return [], []

        bm25_top = []
        if bm25_k:
            query_tokens = set(_tokenize(query))
            bm25_scores = self._bm25.get_scores(list(query_tokens))
            matches = (
                (idx, score, len(query_tokens.intersection(tokens)))
                for idx, (score, tokens) in enumerate(zip(bm25_scores, self._bm25.doc_freqs))
                if eligible is None or idx in eligible
            )
            bm25_top = [
                (idx, score)
                for idx, score, count in sorted(matches, key=lambda x: (-x[2], -x[1]))[:bm25_k]
                if count
            ]

        if self._dense_vectors is None or not dense_k:
            return bm25_top, []

        embedder = self._get_embedder()
        q_vec = np.asarray(embedder.encode([query], normalize_embeddings=True))[0]
        dense_scores = self._dense_vectors @ q_vec
        candidates = ((idx, score) for idx, score in enumerate(dense_scores) if eligible is None or idx in eligible)
        dense_top = sorted(candidates, key=lambda x: -x[1])[:dense_k]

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
    statuses: frozenset[DocumentStatus] | None = None,
) -> list[RetrievedChunk]:
    if index.is_empty():
        return []

    bm25_top, dense_top = index.search(query, bm25_k, dense_k, statuses)
    bm25_scores = dict(bm25_top)
    dense_scores = dict(dense_top)
    fused = reciprocal_rank_fusion(bm25_top, dense_top)

    ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
    results = []
    query_tokens = set(_tokenize(query)) if bm25_k else set()
    for idx, fused_score in ranked:
        results.append(
            RetrievedChunk(
                chunk=index.chunks[idx],
                bm25_score=float(bm25_scores.get(idx, 0.0)),
                dense_score=float(dense_scores.get(idx, 0.0)),
                fused_score=float(fused_score),
                lexical_overlap=len(query_tokens.intersection(_tokenize(_search_text(index.chunks[idx]))))
                / max(1, len(query_tokens)),
            )
        )
    return results
