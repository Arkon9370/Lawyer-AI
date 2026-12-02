import json

import numpy as np
from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig
from core.schemas import Chunk, DocumentStatus, SourceType
from ingest import index_path, save_index
from rag.hybrid import HybridIndex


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


def test_retrieval_off_produces_no_sources_with_configured_model(tmp_path, monkeypatch):
    class Model:
        def generate(self, prompt, **kwargs):
            assert "Retrieval is off" in prompt
            assert "harbor ordinance" not in prompt
            assert kwargs["temperature"] == 0
            return "A local draft."

    config = make_client(tmp_path, answer_mode="model")
    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        response = client.post("/api/answer", headers=session(client), json={
            "query": "test question", "mode": "local", "retrieval": "off", "temperature": 0,
        })
        assert response.status_code == 200
        assert response.json()["answer"] == "A local draft."
        assert response.json()["sources"] == []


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
