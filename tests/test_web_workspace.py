import json
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np
import httpx
import pytest
from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig
from core.schemas import Chunk, DocumentStatus, SourceType
from ingest import index_path, save_index
from legal.corpus import load_legal_corpus
from rag.hybrid import HybridIndex
from rag import semantic
from rag.semantic import SemanticSetup
from rag import web_search


def make_client(tmp_path, **overrides):
    config = AppConfig(index_dir=tmp_path / "indexes", conversations_dir=tmp_path / "conversations", **overrides)
    index = HybridIndex("legal_global", None)
    index.add([Chunk(
        chunk_id="fixture::1", document_id="fixture", source_type=SourceType.LEGAL,
        text="The harbor ordinance describes a navigation signal.", section="1",
    )])
    save_index(index, index_path(config.index_dir / "legal", "legal_global"))
    return config


def session(client):
    payload = client.post("/api/session").json()
    return {"X-Workspace": payload["token"]}


def test_attach_id_resolves_only_to_the_file_picker_button(tmp_path):
    tags = []

    class AttachElements(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if ("id", "attach") in attrs:
                tags.append(tag)

    with TestClient(build_web_app(make_client(tmp_path)), base_url="http://127.0.0.1") as client:
        page = client.get("/").raise_for_status()
        AttachElements().feed(page.text)
    assert tags == ["button"]


def test_upload_and_source_filters_are_session_scoped(tmp_path):
    config = make_client(tmp_path)
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        first, second = session(client), session(client)
        uploaded = client.post("/api/documents", headers=first, data={"words": 100}, files={
            "upload": ("agreement.txt", b"The deposit is returned in thirty calendar days.", "text/plain"),
        })
        assert uploaded.status_code == 200
        assert uploaded.json()["documents"][0]["chunks"] == 1

        def ask(headers, query, scope):
            response = client.post("/api/answer", headers=headers, json={"query": query, "sources": scope})
            assert response.status_code == 200
            return response.json()

        upload = ask(first, "deposit returned", "uploads")
        assert upload["sources"][0]["source_filename"] == "agreement.txt"
        assert "thirty calendar days" in upload["sources"][0]["text"]
        assert ask(first, "deposit returned", "legal")["sources"] == []
        assert ask(second, "deposit returned", "all")["sources"] == []
        assert ask(first, "harbor ordinance", "legal")["sources"][0]["section"] == "1"
        assert client.post("/api/answer", headers=first, json={"query": "test", "retrieval": "off"}).status_code == 422
        assert client.post("/api/answer", headers={**first, "Origin": "https://example.test"}, json={"query": "test"}).status_code == 403
        assert client.post("/api/answer", json={"query": "test"}).status_code == 401


def test_semantic_can_return_passage_without_lexical_overlap(tmp_path, monkeypatch):
    class Embedder:
        def encode(self, texts, normalize_embeddings):
            return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

    config = make_client(tmp_path)
    config.retrieval.embedding_model = "test-embedder"
    monkeypatch.setattr(HybridIndex, "_get_embedder", lambda self: Embedder())
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = session(client)
        for strategy in ["keyword", "semantic", "hybrid"]:
            response = client.post("/api/answer", headers=headers, json={
                "query": "waterways", "sources": "legal", "retrieval": strategy,
            })
            assert response.status_code == 200
            assert bool(response.json()["sources"]) == (strategy != "keyword")


def test_upload_overlap_controls_chunk_count_and_protects_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr("app.web.UPLOAD_CHUNK_LIMIT", 4)
    content = " ".join(f"word{index}" for index in range(130)).encode()
    with TestClient(build_web_app(make_client(tmp_path)), base_url="http://127.0.0.1") as client:
        headers = session(client)

        def upload(overlap):
            return client.post("/api/documents", headers=headers, data={"words": 50, "overlap": overlap}, files={
                "upload": ("fixture.txt", content, "text/plain"),
            })

        no_overlap = upload(0).raise_for_status().json()["documents"][0]
        assert (no_overlap["chunks"], no_overlap["chunk_overlap"]) == (3, 0)
        with_overlap = upload(20).raise_for_status().json()["documents"][0]
        assert (with_overlap["chunks"], with_overlap["chunk_overlap"]) == (4, 20)
        assert upload(50).status_code == 422
        assert upload(49).status_code == 409
        result = client.post("/api/answer", headers=headers, json={
            "query": "word25", "sources": "uploads",
        }).raise_for_status().json()
        assert result["sources"][0]["source_filename"] == "fixture.txt"


def test_retrieval_candidate_and_confidence_controls(tmp_path, monkeypatch):
    calls = []
    rank = HybridIndex.rank

    def record_rank(self, query, expanded, bm25_k, dense_k, statuses=None):
        calls.append((bm25_k, dense_k))
        return rank(self, query, expanded, bm25_k, dense_k, statuses)

    monkeypatch.setattr(HybridIndex, "rank", record_rank)
    with TestClient(build_web_app(make_client(tmp_path)), base_url="http://127.0.0.1") as client:
        headers = session(client)
        question = {"query": "harbor oregano", "sources": "legal", "keyword_candidates": 2}
        default = client.post("/api/answer", headers=headers, json=question).raise_for_status().json()
        assert default["sources"]
        strict = client.post("/api/answer", headers=headers, json={
            **question, "min_confidence": 0.75,
        }).raise_for_status().json()
        assert strict["abstained"] and not strict["sources"]
        assert calls == [(2, 0), (2, 0)]


@pytest.mark.parametrize("unsupported", ["thirty days", "$10,000", "Section 999"])
def test_unsupported_model_claims_fall_back_to_indexed_text(tmp_path, monkeypatch, unsupported):
    class Model:
        def generate(self, prompt, **kwargs):
            return f"Under Section 99 of BNS, the applicable rule is {unsupported}."

    config = make_client(tmp_path, answer_mode="model")
    index = HybridIndex("legal_global", None)
    index.add([Chunk(
        chunk_id="BNS::99", document_id="BNS", section="99",
        source_type=SourceType.LEGAL, text="The fictional time limit in this fixture is seven days.",
    )])
    save_index(index, index_path(config.index_dir / "legal", "legal_global"))
    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        result = client.post("/api/answer", headers=session(client), json={
            "query": "What is the fictional time limit in my case under BNS Section 99?", "mode": "local", "sources": "legal",
        }).raise_for_status().json()
        assert result["answer_kind"] == "excerpts"
        assert "seven days" in result["answer"] and unsupported not in result["answer"]


def test_semantic_setup_is_shared_but_uploaded_passages_stay_session_scoped(tmp_path, monkeypatch):
    started = Event()
    resume = Event()
    downloads = []

    class Embedder:
        device = "CPU"
        revision = "fixture"

        def __init__(self, cache):
            downloads.append(cache)
            started.set()
            assert resume.wait(5)

        def encode(self, texts, normalize_embeddings, progress=None):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = 1.0
            if progress:
                progress(len(texts))
            return vectors

    config = make_client(tmp_path, models_dir=tmp_path / "models")
    monkeypatch.setattr("rag.semantic.LocalEmbedder", Embedder)
    route = "/api/retrieval/semantic"
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        first, second = session(client), session(client)

        def ask(headers, strategy, scope="legal"):
            return client.post("/api/answer", headers=headers, json={
                "query": "waterways", "sources": scope, "retrieval": strategy,
            })

        assert client.post(route).status_code == 401
        assert client.get(route, headers=first).json()["phase"] == "available"
        assert ask(first, "hybrid").status_code == 409
        try:
            assert client.post(route, headers=first).json()["phase"] == "loading"
            assert started.wait(5)
            assert client.post(route, headers=second).json()["phase"] == "loading"
            assert ask(first, "keyword").is_success
        finally:
            resume.set()
        deadline = monotonic() + 5
        while client.get(route, headers=second).json()["phase"] != "ready":
            assert monotonic() < deadline
            sleep(0.01)
        assert downloads == [config.models_dir / "embeddings"]
        assert ask(second, "semantic").json()["sources"][0]["chunk_id"] == "fixture::1"
        assert client.post("/api/documents", headers=first, data={"words": 100}, files={
            "upload": ("draft.txt", b"A contract specifies a payment deadline.", "text/plain"),
        }).is_success
        assert ask(first, "hybrid", "uploads").json()["sources"][0]["source_filename"] == "draft.txt"
        assert not ask(second, "hybrid", "uploads").json()["sources"]


def test_retrieval_off_produces_no_sources_with_configured_model(tmp_path, monkeypatch):
    class Model:
        def generate(self, prompt, **kwargs):
            assert "Retrieval is off" in prompt
            assert "harbor ordinance" not in prompt
            assert kwargs["temperature"] == 0
            assert "Answer the question directly" in kwargs["system"]
            return (
                "The user is asking about the draft.\n\n"
                "### Answer\n\nYou can read the **local draft**.\n\n"
                "- One point\n- Two points\n\n<mark>literal text</mark>\n\n"
                "[Documentation](https://example.test/draft)"
            )

    config = make_client(tmp_path, answer_mode="model")
    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        response = client.post("/api/answer", headers=session(client), json={
            "query": "test question", "mode": "local", "retrieval": "off", "temperature": 0,
        })
        assert response.status_code == 200
        result = response.json()
        assert result["answer"].startswith("### Answer") and "The user" not in result["answer"]
        assert "<strong>local draft</strong>" in result["answer_html"]
        assert "<h3>Answer</h3>" in result["answer_html"] and "<li>Two points</li>" in result["answer_html"]
        assert "&lt;mark&gt;literal text&lt;/mark&gt;" in result["answer_html"]
        assert '<a href="https://example.test/draft">' in result["answer_html"]
        assert result["sources"] == []


@pytest.mark.parametrize("load_fails", [False, True])
def test_model_loading_status_is_scoped_and_cleared(tmp_path, monkeypatch, load_fails):
    loading = Event()
    finish = Event()

    class Model:
        def generate(self, prompt, **kwargs):
            return "A local model answer."

    def load_model(_config):
        loading.set()
        assert finish.wait(5)
        if load_fails:
            raise RuntimeError("Model failed to load")
        return Model()

    monkeypatch.setattr("app.web.load_llm", load_model)
    config = make_client(tmp_path, answer_mode="model")
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client, ThreadPoolExecutor() as worker:
        first, second = session(client), session(client)
        status = "/api/model-loading"
        assert client.get(status).status_code == 401
        assert client.get(status, headers=first).json() == {"loading": False}
        answer = worker.submit(client.post, "/api/answer", headers=first, json={
            "query": "Explain this", "mode": "local", "retrieval": "off",
        })
        try:
            assert loading.wait(5)
            assert client.get(status, headers=first).json() == {"loading": True}
            assert client.get(status, headers=second).json() == {"loading": False}
            assert client.get(status + "?model=configured", headers=first).json() == {"loading": True, "ready": False}
        finally:
            finish.set()
        assert answer.result(timeout=5).status_code == (503 if load_fails else 200)
        assert client.get(status, headers=first).json() == {"loading": False}


def test_local_model_explains_uploaded_passage(tmp_path, monkeypatch):
    class Model:
        def generate(self, prompt, **kwargs):
            assert "thirty calendar days" in prompt
            return "Your lease gives you thirty calendar days to give notice."

    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    with TestClient(build_web_app(make_client(tmp_path, answer_mode="model")), base_url="http://localhost") as client:
        headers = session(client)
        client.post("/api/documents", headers=headers, data={"words": 100}, files={
            "upload": ("lease.txt", b"Termination notice must be given within thirty calendar days.", "text/plain"),
        }).raise_for_status()
        result = client.post("/api/answer", headers=headers, json={
            "mode": "local", "sources": "uploads", "query": "What is the termination notice in my document?"
        }).raise_for_status().json()
        assert result["answer_kind"] == "draft" and result["sources"]
        assert client.get("/api/model-loading?model=configured", headers=headers).json() == {"loading": False, "ready": True}


def test_semantic_cache_reuses_vectors_and_invalidates_changed_text(tmp_path):
    batches = []

    class Embedder:
        device = "CPU"
        revision = "fixture"

        def encode(self, texts, *, normalize_embeddings, progress):
            batches.append(texts)
            progress(len(texts))
            return np.ones((len(texts), 384), dtype=np.float32)

    legal = HybridIndex("legal", None)
    chunk = Chunk(chunk_id="fixture::1", document_id="fixture", source_type=SourceType.LEGAL, text="Original.")
    legal.add([chunk])
    fresh, first_hit = SemanticSetup(legal, tmp_path)._legal_vectors(Embedder())
    reused, second_hit = SemanticSetup(legal, tmp_path)._legal_vectors(Embedder())
    assert not first_hit and second_hit and np.array_equal(fresh, reused)
    legal.add([chunk.model_copy(update={"text": "Updated."})])
    assert not SemanticSetup(legal, tmp_path)._legal_vectors(Embedder())[1]
    assert batches == [["Original.. Original.", "Original."], ["Updated.. Updated.", "Updated."]]


def test_shipped_embeddings_are_used_only_for_the_text_they_were_made_from(tmp_path):
    class Embedder:
        device, revision = "CPU", "fixture"
        calls = 0

        def encode(self, texts, **kwargs):
            self.calls += 1
            return np.ones((len(texts), 384), dtype=np.float32)

    legal = HybridIndex("legal", None)
    chunk = Chunk(chunk_id="fixture::1", document_id="fixture", source_type=SourceType.LEGAL, text="Original.")
    legal.add([chunk])
    texts = semantic.embedding_passages(legal.chunks)[1]
    shipped = tmp_path / "shipped.npz"
    np.savez(shipped, fingerprint=semantic._fingerprint(texts, semantic.RECIPE),
             vectors=np.zeros((len(texts), 384), dtype=np.float16))
    embedder = Embedder()
    vectors, reused = SemanticSetup(legal, tmp_path / "cache", shipped)._legal_vectors(embedder)
    assert reused and not embedder.calls and not vectors.any()
    legal.add([chunk.model_copy(update={"text": "Updated."})])
    vectors, reused = SemanticSetup(legal, tmp_path / "cache", shipped)._legal_vectors(embedder)
    assert not reused and embedder.calls == 1 and vectors.all()


def test_everyday_driving_queries_use_relevant_official_provisions(tmp_path):
    cfg = make_client(tmp_path)
    index = HybridIndex("legal_global", None)
    index.add([Chunk(
        chunk_id="CONSTITUTION::300A", document_id="CONSTITUTION", title="Constitution of India",
        text="No person shall be deprived of his property save by authority of law.",
        source_type=SourceType.LEGAL, status=DocumentStatus.IN_FORCE,
        source_url="https://www.indiacode.nic.in/constitution", section="300A",
    )])
    index.add(load_legal_corpus(Path(__file__).resolve().parents[1] / "data/legal/reviewed_provisions.json"))
    save_index(index, index_path(cfg.index_dir / "legal", "legal_global"))

    with TestClient(build_web_app(cfg), base_url="http://127.0.0.1") as client:
        headers = session(client)

        def ask(query, **options):
            return client.post("/api/answer", headers=headers, json={
                "query": query, "sources": "legal", **options,
            }).raise_for_status().json()

        question = "what is the law for drinking and driving in India?"
        result = ask(question)
        assert result["answer_kind"] == "excerpts" and "30 mg" in result["answer"]
        assert result["sources"][0]["chunk_id"] == "MVA::185"
        result = ask(question, handwritten_notes=True)
        assert result["answer_kind"] == "reviewed" and "30 mg" in result["answer"]
        assert [chunk["chunk_id"] for chunk in result["sources"]] == ["MVA::185"]
        result = ask("What does Section 4 of the Motor Vehicles Act, 1988 say?")
        assert "50 cc" in result["answer"] and "<blockquote>" not in result["answer_html"]
        result = ask("What is the law on divorce in India?")
        assert result["abstained"] and not result["sources"]


def test_named_statute_lookup_respects_editions_and_does_not_substitute_sections(tmp_path):
    config = make_client(tmp_path)
    index = HybridIndex("legal_global", None)
    index.add([
        Chunk(chunk_id="new::66", document_id="BNS", section="66", source_type=SourceType.LEGAL,
              status=DocumentStatus.IN_FORCE, text="Current fixture for section 66."),
        Chunk(chunk_id="old::373", document_id="IPC", section="373", source_type=SourceType.LEGAL,
              status=DocumentStatus.HISTORICAL, text="Historical fixture for section 373."),
    ])
    save_index(index, index_path(config.index_dir / "legal", "legal_global"))
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = session(client)

        def lookup(query, editions="auto"):
            result = client.post("/api/answer", headers=headers, json={
                "query": query, "sources": "legal", "legal_editions": editions,
            })
            assert result.is_success
            return [source["chunk_id"] for source in result.json()["sources"]]

        assert lookup("BNS 066") == ["new::66"]
        assert lookup("IPC Section 373") == ["old::373"]
        assert lookup("IPC Section 373", "current") == []
        assert lookup("BNS 918") == []


def test_training_endpoint_returns_counts_and_excludes_record_details(tmp_path):
    config = make_client(tmp_path, data_dir=tmp_path / "data")
    report = config.data_dir / "training" / "T01.audit.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({
        "dataset": "Audit fixture", "decision": "Hold", "counts": {"rows": 3},
        "approved_training_rows": 0, "internal_details": "not returned",
    }), encoding="utf-8")
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        response = client.get("/api/training/audit", headers=session(client))
        assert response.is_success and response.json() == {
            "available": True, "dataset": "Audit fixture", "decision": "Hold",
            "counts": {"rows": 3}, "approved_training_rows": 0,
        }


def test_web_search_is_opt_in_and_sends_only_selected_terms(tmp_path, monkeypatch):
    requests = []

    def upstream(request):
        requests.append(request)
        assert str(request.url) == web_search.ENDPOINT
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer fixture-key"
        payload = json.loads(request.content)
        assert payload == {"query": "public research terms", "count": 5}
        return httpx.Response(200, json={"code": 200, "data": {"webPages": {"value": [
            {"name": "Reference", "url": "https://example.test/report", "snippet": "An excerpt."},
            {"name": "Duplicate", "url": "https://example.test/report"},
            {"name": "Unsafe link", "url": "javascript:alert(1)"},
        ]}}})

    original = httpx.Client
    transport = httpx.MockTransport(upstream)
    monkeypatch.setattr(web_search.httpx, "Client", lambda **kwargs: original(transport=transport, **kwargs))
    monkeypatch.delenv("LANGSEARCH_API_KEY", raising=False)
    with TestClient(build_web_app(make_client(tmp_path)), base_url="http://127.0.0.1") as client:
        headers = session(client)
        question = {"query": "harbor ordinance private client name", "sources": "legal", "min_confidence": 0.35}
        response = client.post("/api/answer", headers=headers, json=question).raise_for_status().json()
        assert response["sources"] and response["web_search"] is None and not requests
        missing_key = client.post("/api/answer", headers=headers, json={**question, "web_search": {}})
        assert missing_key.status_code == 422 and not requests
        response = client.post("/api/answer", headers=headers, json={
            **question, "retrieval": "off", "web_search": {"query": "public research terms", "api_key": "fixture-key"},
        }).raise_for_status().json()
        assert response["sources"] == [] and not response["abstained"]
        assert response["web_search"]["hits"] == [
            {"title": "Reference", "url": "https://example.test/report", "snippet": "An excerpt."},
        ]
        assert "private client name" not in requests[0].content.decode()
        assert len(requests) == 1


def test_web_search_failure_preserves_indexed_sources(tmp_path, monkeypatch):
    original = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(429))
    monkeypatch.setattr(web_search.httpx, "Client", lambda **kwargs: original(transport=transport, **kwargs))
    monkeypatch.setenv("LANGSEARCH_API_KEY", "server-fixture-key")
    with TestClient(build_web_app(make_client(tmp_path)), base_url="http://127.0.0.1") as client:
        data = client.post("/api/session").raise_for_status().json()
        assert data["capabilities"]["web_search_key_configured"] is True
        assert "server-fixture-key" not in json.dumps(data)
        result = client.post("/api/answer", headers={"X-Workspace": data["token"]}, json={
            "query": "harbor ordinance", "sources": "legal", "web_search": {},
        }).raise_for_status().json()
        assert result["sources"][0]["chunk_id"] == "fixture::1"
        assert "rate limit" in result["web_search"]["error"]
