import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig
from core.schemas import Chunk, SourceType
from ingest import index_path, save_index
from models import providers
from models.catalog import GIB, MIB, estimate_fit
from rag.hybrid import HybridIndex


@pytest.mark.parametrize("provider, host, path, header, discovery, response", [
    ("openai", "api.openai.com", "/v1/responses", "authorization",
     {"data": [{"id": "gpt-4.1-mini"}, {"id": "gpt-4o-audio-preview"}]},
     {"output": [{"type": "message", "content": [{"type": "output_text", "text": "Provider answer"}]}]}),
    ("anthropic", "api.anthropic.com", "/v1/messages", "x-api-key",
     {"data": [{"id": "claude-sonnet", "display_name": "Claude Sonnet"}]},
     {"content": [{"type": "text", "text": "Provider answer"}]}),
    ("gemini", "generativelanguage.googleapis.com", "/v1beta/models/gemini-flash:generateContent", "x-goog-api-key",
     {"models": [{"name": "models/gemini-flash", "supportedGenerationMethods": ["generateContent"]}]},
     {"candidates": [{"content": {"parts": [{"text": "Provider answer"}]}}]}),
])
def test_provider_discovery_and_generation(tmp_path, monkeypatch, provider, host, path, header, discovery, response):
    key = "synthetic-key-for-test"
    requests = []

    def upstream(request):
        requests.append(request)
        assert request.url.host == host
        assert request.headers[header] == (f"Bearer {key}" if provider == "openai" else key)
        assert key not in str(request.url)
        if request.method == "GET":
            assert request.url.path.endswith("/models")
            return httpx.Response(200, json=discovery)
        assert request.url.path == path
        assert key not in request.content.decode()
        body = json.loads(request.content)
        if provider == "openai":
            assert body["store"] is False
        if provider == "anthropic":
            assert request.headers["anthropic-version"] == "2023-06-01"
        assert "Retrieval is off" in request.content.decode()
        return httpx.Response(200, json=response)

    original = httpx.Client
    transport = httpx.MockTransport(upstream)
    monkeypatch.setattr(providers.httpx, "Client", lambda **kwargs: original(transport=transport, **kwargs))
    config = AppConfig(index_dir=tmp_path / "i", conversations_dir=tmp_path / "c")
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = {"X-Workspace": client.post("/api/session").json()["token"]}
        credentials = {"provider": provider, "api_key": key}
        discovered = client.post("/api/providers/connection", headers=headers, json=credentials).json()["models"]
        assert len(discovered) == 1
        answer = client.post("/api/answer", headers=headers, json={
            "query": "Say hello", "mode": "online", "retrieval": "off",
            "online": {**credentials, "model": discovered[0]["id"]},
        })
        assert answer.status_code == 200
        assert answer.json()["answer"] == "Provider answer"
        assert answer.json()["sources"] == []
    assert len(requests) == 2


def test_upload_consent_excludes_passages_and_previous_shared_turns(tmp_path, monkeypatch):
    prompts = []

    def generate(self, prompt, **kwargs):
        prompts.append(prompt)
        return "Draft"

    monkeypatch.setattr(providers.CloudLLM, "generate", generate)
    config = AppConfig(index_dir=tmp_path / "i", conversations_dir=tmp_path / "c")
    legal = HybridIndex("legal_global", None)
    legal.add([Chunk(chunk_id="demo::1", document_id="demo", source_type=SourceType.LEGAL,
                     text="The harbor security deposit is described by an ordinance.")])
    save_index(legal, index_path(config.index_dir / "legal", "legal_global"))
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = {"X-Workspace": client.post("/api/session").json()["token"]}
        uploaded = client.post("/api/documents", headers=headers, data={"words": 100}, files={
            "upload": ("note.txt", b"The harbor security deposit includes PRIVATE_FIXTURE_BETA.", "text/plain"),
        })
        assert uploaded.is_success
        request = {"query": "harbor security deposit", "mode": "online", "sources": "all",
                   "online": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": "test-key", "share_uploads": True}}
        shared = client.post("/api/answer", headers=headers, json=request)
        assert shared.is_success and "PRIVATE_FIXTURE_BETA" in prompts[-1]
        request["online"]["share_uploads"] = False
        private = client.post("/api/answer", headers=headers, json=request)
        assert private.is_success and "PRIVATE_FIXTURE_BETA" not in prompts[-1]
        assert {chunk["source_type"] for chunk in private.json()["sources"]} == {"legal"}
        request["sources"] = "uploads"
        assert client.post("/api/answer", headers=headers, json=request).status_code == 422
        assert len(prompts) == 2
        bad = client.post("/api/providers/connection", headers=headers, json={
            "provider": "unknown", "api_key": "must-not-echo",
        })
        assert bad.status_code == 422 and "must-not-echo" not in bad.text


def test_model_fit_checks_staging_memory_and_backend():
    machine = {"ram_available": 2 * GIB, "gpus": [{"free": 5 * GIB}], "apple_silicon": False,
               "transformers": True, "gguf": False}
    assert estimate_fit(700 * MIB, machine)[0] == "cuda"
    assert estimate_fit(4 * GIB, machine)[0] is None
    assert estimate_fit(700 * MIB, machine, gguf=True)[0] is None
