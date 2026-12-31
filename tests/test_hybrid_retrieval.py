"""Tests the BM25+dense fusion path using a stub embedder, since the
real sentence-transformers model requires a network download not available
in every test environment. Swap FakeEmbedder for the real one in an
environment with model access to validate end-to-end semantic quality."""
from pathlib import Path

import numpy as np
import pytest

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


def test_reranker_adds_to_the_search_score_and_steps_aside_without_a_gpu(monkeypatch):
    from core.schemas import Chunk, RetrievedChunk, SourceType
    from rag import reranker

    def candidates():
        return [RetrievedChunk(
            chunk=Chunk(chunk_id=name, document_id="x", source_type=SourceType.LEGAL, text=name), fused_score=fused,
        ) for name, fused in (("first", 2.0), ("close", 1.9), ("far", 0.5))]

    monkeypatch.setattr(reranker, "_scores", lambda model, pairs: [0.0, 1.0, 2.0])
    monkeypatch.setattr(reranker, "_cuda", lambda: False)
    assert [r.chunk.chunk_id for r in reranker.rerank("q", candidates(), reranker.MODEL, 2)] == ["first", "close"]
    monkeypatch.setattr(reranker, "_cuda", lambda: True)
    assert [r.chunk.chunk_id for r in reranker.rerank("q", candidates(), reranker.MODEL)] == ["close", "first", "far"]


def test_reranker_and_embedder_survive_a_full_gpu(monkeypatch):
    from core.schemas import Chunk, RetrievedChunk, SourceType
    from rag import reranker
    from rag.semantic import LocalEmbedder

    def out_of_memory(*_args, **_options):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(reranker, "_scores", out_of_memory)
    monkeypatch.setattr(reranker, "_cuda", lambda: True)
    results = [RetrievedChunk(chunk=Chunk(chunk_id="a", document_id="x", source_type=SourceType.LEGAL, text="a"))]
    assert reranker.rerank("q", results, reranker.MODEL) == results

    class Model:
        def to(self, device):
            moved.append(device)
            return self

    moved = []
    embedder = LocalEmbedder.__new__(LocalEmbedder)
    embedder.device, embedder.target, embedder.model = "CUDA", "cuda", Model()
    monkeypatch.setattr(embedder, "encode", lambda texts, **_: np.ones((1, 3)) if embedder.target == "cpu" else out_of_memory(), raising=False)
    assert embedder.encode_query("theft").tolist() == [1, 1, 1] and moved == ["cpu"]


def test_uploads_are_searched_clause_by_clause():
    from core.schemas import Chunk, SourceType
    from core.source_answer import excerpt
    from rag.hybrid import clauses

    lease = "LEASE. 1. Rent. The tenant shall pay by the 5th. 2. Deposit. It is refunded within thirty days. 3. No pets are allowed here."
    assert clauses(lease) == [
        "LEASE. 1. Rent. The tenant shall pay by the 5th.", "2. Deposit. It is refunded within thirty days.",
        "3. No pets are allowed here.",
    ]
    assert clauses("Short note") == ["Short note"] and clauses("") == [""]
    chunk = Chunk(chunk_id="u", document_id="u", source_type=SourceType.USER_DOCUMENT, text=lease)
    assert excerpt(chunk, "can I keep a dog", words=50, passage="3. No pets are allowed here.") == "3. No pets are allowed here."


def test_a_closing_what_can_i_do_does_not_change_the_search():
    from rag.hybrid import _without_closing

    for asked in ("Someone stole my bike, what can I do?", "someone stole my bike what should i do now", "Someone stole my bike. Please help me!"):
        assert _without_closing(asked).lower() == "someone stole my bike"
    for asked in ("What can I do?", "what can I do if someone stole my bike", "Is it a crime to refuse help?"):
        assert _without_closing(asked) == asked


def test_models_load_one_at_a_time(monkeypatch, tmp_path):
    """Loading the reranker while semantic search was starting used to break the reranker until a restart."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from models.loader import LOADING
    from rag import reranker

    class Stop(Exception):
        pass

    def load(*args, **kwargs):
        assert LOADING.locked()
        raise Stop

    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", load)
    with pytest.raises(Stop):
        reranker._scores(str(tmp_path), [("question", "passage")])
    assert not LOADING.locked()
