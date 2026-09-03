"""Second-stage cross-encoder reranking of fused BM25+dense results."""
from __future__ import annotations

from core.schemas import RetrievedChunk

_model_cache: dict[str, object] = {}


def _get_reranker(model_name: str):
    if model_name not in _model_cache:
        from sentence_transformers import CrossEncoder

        _model_cache[model_name] = CrossEncoder(model_name)
    return _model_cache[model_name]


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k: int = 5,
) -> list[RetrievedChunk]:
    if not candidates:
        return []
    reranker = _get_reranker(model_name)
    pairs = [(query, c.chunk.text) for c in candidates]
    scores = reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c.rerank_score = float(s)
    return sorted(candidates, key=lambda c: -(c.rerank_score or 0.0))[:top_k]
