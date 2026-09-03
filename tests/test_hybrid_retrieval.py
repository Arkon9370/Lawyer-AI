"""Tests the BM25+dense+RRF fusion path using a stub embedder, since the
real sentence-transformers model requires a network download not available
in every test environment. Swap FakeEmbedder for the real one in an
environment with model access to validate end-to-end semantic quality."""
import numpy as np
from pathlib import Path

from legal.corpus import load_legal_corpus
from rag.hybrid import HybridIndex, hybrid_search

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "legal" / "sample_corpus.json"


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            v = np.zeros(64)
            for w in t.lower().split():
                v[hash(w) % 64] += 1
            n = np.linalg.norm(v)
            vecs.append(v / n if n > 0 else v)
        return np.array(vecs)


def test_hybrid_search_returns_ranked_results():
    chunks = load_legal_corpus(CORPUS_PATH)
    idx = HybridIndex(namespace="test")
    idx._embedder = FakeEmbedder()
    idx.add(chunks)

    results = hybrid_search(idx, "What is Section 318 BNS?", bm25_k=5, dense_k=5, top_k=3)
    assert results
    assert all(r.fused_score >= 0 for r in results)


def test_empty_index_returns_no_results():
    idx = HybridIndex(namespace="empty")
    assert hybrid_search(idx, "anything", 5, 5, 3) == []
