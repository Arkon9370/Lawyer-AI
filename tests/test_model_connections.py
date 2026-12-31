import builtins
import json
import sys
import types
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig, ModelConfig
from core.schemas import Chunk, SourceType
from ingest import index_path, save_index
from models import loader, providers
from models.catalog import GIB, MIB, ModelCatalog, estimate_fit
from models.loader import LlamaCppLLM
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
            assert body["store"] is False and body["max_output_tokens"] > 4000
            assert "Answer the question directly" in body["instructions"]
        if provider == "anthropic":
            assert request.headers["anthropic-version"] == "2023-06-01"
            assert "temperature" not in body and body["max_tokens"] > 4000
            assert "Answer the question directly" in body["system"]
        if provider == "gemini":
            assert "Answer the question directly" in body["systemInstruction"]["parts"][0]["text"]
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
    machine.update(gguf=True, gguf_gpu=True, ram_available=GIB)
    assert estimate_fit(2_497_280_256, machine, gguf=True)[0] == "cuda"


def test_qwen_gguf_uses_cuda_and_its_chat_template(tmp_path, monkeypatch):
    class StubLlama:
        metadata = {"tokenizer.chat_template": "embedded", "general.architecture": "qwen3"}

        def __init__(self, **kwargs):
            assert kwargs["n_gpu_layers"] == -1

        def create_chat_completion(self, *, messages, **kwargs):
            assert messages == [
                {"role": "system", "content": "Use the source."},
                {"role": "user", "content": "Question\n/no_think"},
            ]
            return {"choices": [{"message": {"content": "<think>internal</think>\nLegal answer."}}]}

    checkpoint = tmp_path / "model.gguf"
    checkpoint.touch()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        Llama=StubLlama, llama_supports_gpu_offload=lambda: True,
    ))
    model = LlamaCppLLM(ModelConfig(gguf_path=str(checkpoint), device="cuda"))
    assert model.generate("Question", 64, 0, 0.9, system="Use the source.") == "Legal answer."


def test_imported_gguf_remains_selectable_when_gpu_memory_is_in_use(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"GGUF")
    monkeypatch.setattr("models.catalog.hardware_profile", lambda _: {
        "ram_available": 512 * MIB, "ram_total": 4 * GIB, "disk_free": 100 * GIB,
        "gpus": [{"free": 256 * MIB, "total": 6 * GIB}], "apple_silicon": False,
        "transformers": False, "gguf": True, "gguf_gpu": True,
    })
    model = next(item for item in ModelCatalog(None, import_dir=tmp_path).inventory()["models"]
                 if item["kind"] == "imported")
    assert model["usable"] and model["device"] == "cuda"


def test_transformers_context_preserves_full_prompt_or_reports_overflow():
    from models.loader import ModelContextError, TransformersLLM

    class Tokenizer:
        chat_template = None
        pad_token_id = 0

        def __call__(self, prompt, **kwargs):
            assert kwargs["truncation"] is False
            assert prompt.startswith("System rules\n\nFirst source")
            assert prompt.endswith("Question\nAssistant:")
            return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, len(prompt))), to=lambda device: prompt)

    backend = TransformersLLM.__new__(TransformersLLM)
    backend.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8192), device="cpu")
    backend.tokenizer = Tokenizer()
    prompt = "First source" + " evidence" * 520 + "Question"
    inputs, _ = backend._generation_inputs(prompt, 128, 0, 1, "System rules")
    assert len(inputs) > 4096
    with pytest.raises(ModelContextError, match="context window"):
        backend._generation_inputs(prompt, 4096, 0, 1, "System rules")


def test_evaluator_stops_on_failed_semantic_setup():
    from evaluation.answer_quality import evaluate

    def respond(request):
        data = {"token": "test"} if request.url.path == "/api/session" else {"phase": "failed"}
        return httpx.Response(200, json=data)

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RuntimeError, match="Semantic setup failed"):
            evaluate(client, [], ["semantic"], [])


def test_gguf_import_retries_after_pytorch_provides_the_cuda_libraries(monkeypatch):
    attempts = []
    runtime = types.ModuleType("llama_cpp")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            attempts.append("torch")
            return types.ModuleType("torch")
        if name == "llama_cpp":
            attempts.append("llama_cpp")
            if attempts == ["llama_cpp"]:
                raise RuntimeError("libcudart.so.13: cannot open shared object file")
            return runtime
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert loader.import_llama_cpp() is runtime
    assert attempts == ["llama_cpp", "torch", "llama_cpp"]


def test_small_models_quote_the_law_instead_of_explaining_it(tmp_path, monkeypatch):
    config = AppConfig(index_dir=tmp_path / "indexes", conversations_dir=tmp_path / "conversations",
                       data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    index = HybridIndex("legal_global", None)
    index.add([Chunk(chunk_id="BNS::99", document_id="BNS", section="99", source_type=SourceType.LEGAL,
                     text="99. Harbor permits.—A harbor permit lasts seven days.")])
    save_index(index, index_path(config.index_dir / "legal", "legal_global"))
    asked = []

    class Model:
        def generate(self, prompt, **kwargs):
            asked.append(prompt)
            return "The deposit is returned within ten days [1]."

    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    monkeypatch.setattr("app.web.ModelCatalog.config_for", lambda self, identifier: None)
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = {"X-Workspace": client.post("/api/session").json()["token"]}

        def ask(model, query, sources):
            return client.post("/api/answer", headers=headers, json={
                "query": query, "mode": "local", "local_model": model, "sources": sources,
            }).raise_for_status().json()

        reply = ask("smollm2-360m", "how long does a harbor permit last", "legal")
        assert reply["answer_kind"] == "excerpts" and "too small" in reply["answer"] and "seven days" in reply["answer"]
        assert not asked
        client.post("/api/documents", headers=headers, data={"words": 100}, files={
            "upload": ("lease.txt", b"The deposit is returned within ten days.", "text/plain"),
        }).raise_for_status()
        reply = ask("smollm2-360m", "when is the deposit returned in my lease", "uploads")
        assert asked and "ten days" in reply["answer"]
    catalog = ModelCatalog(None, import_dir=tmp_path)
    assert catalog.explains_law("qwen3-4b") and catalog.explains_law("smollm3-3b")
    assert not catalog.explains_law("qwen-15b") and not catalog.explains_law("adapter-1")


@pytest.mark.parametrize("provider, status, body, message", [
    ("gemini", 400, {"error": {"details": [{"reason": "API_KEY_INVALID"}]}}, "rejected the key"),
    ("gemini", 400, {"error": {"message": "Unknown field"}}, "Check the model ID"),
    ("anthropic", 200, {"content": [], "stop_reason": "refusal"}, "declined to answer"),
])
def test_provider_problems_are_explained(monkeypatch, provider, status, body, message):
    original = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    monkeypatch.setattr(providers.httpx, "Client", lambda **kwargs: original(transport=transport, **kwargs))
    model = providers.CloudLLM(providers.OnlineModel(provider=provider, api_key="synthetic", model="fixture"))
    with pytest.raises(providers.ProviderError, match=message):
        model.generate("Question", 64, 0, 0.9)


def test_local_drafts_get_a_second_attempt_and_a_meaning_check(tmp_path, monkeypatch):
    law = "99. Harbor permits.—No person shall enter the harbor without a permit after sunset."
    config = AppConfig(index_dir=tmp_path / "indexes", conversations_dir=tmp_path / "conversations",
                       data_dir=tmp_path / "data", models_dir=tmp_path / "models", answer_mode="model")
    index = HybridIndex("legal_global", None)
    index.add([Chunk(chunk_id="BNS::99", document_id="BNS", section="99", source_type=SourceType.LEGAL, text=law)])
    save_index(index, index_path(config.index_dir / "legal", "legal_global"))

    class Model:
        runs_locally = True

        def generate(self, prompt, **kwargs):
            prompts.append(prompt)
            return replies.pop(0)

    monkeypatch.setattr("app.web.load_llm", lambda _: Model())
    right = "No person shall enter the harbor without a permit after sunset [1]."
    turned = "A person shall enter the harbor without a permit after sunset [1]."
    with TestClient(build_web_app(config), base_url="http://127.0.0.1") as client:
        headers = {"X-Workspace": client.post("/api/session").json()["token"]}
        for replies, kind, calls in (
            ([right, "Yes."], "draft", 2),
            (["Permits cost Rs 500 [1].", right, "yes"], "draft", 3),
            (["Permits cost Rs 500 [1].", "Still Rs 500 [1]."], "excerpts", 2),
            ([turned, "No, the law forbids it."], "excerpts", 2),
        ):
            prompts = []
            reply = client.post("/api/answer", headers=headers, json={
                "query": "harbor permit after sunset", "mode": "local", "sources": "legal",
            }).raise_for_status().json()
            assert (reply["answer_kind"], len(prompts)) == (kind, calls)
            assert "Rs 500" not in reply["answer"] and "A person shall enter" not in reply["answer"]


def test_recommended_gguf_is_offered_until_it_is_downloaded(tmp_path, monkeypatch):
    from models import catalog as catalog_module

    hardware = {
        "ram_available": 4 * GIB, "ram_total": 8 * GIB, "disk_free": 100 * GIB, "apple_silicon": False,
        "gpus": [{"free": 6 * GIB, "total": 6 * GIB}], "transformers": True, "gguf": True, "gguf_gpu": True,
    }
    monkeypatch.setattr(catalog_module, "hardware_profile", lambda _: hardware)
    model = catalog_module.CATALOG["qwen3-4b"]
    catalog = ModelCatalog(None, cache_dir=tmp_path / "cache", import_dir=tmp_path)
    offered = next(item for item in catalog.inventory()["models"] if item["id"] == model.id)
    assert offered["downloadable"] and not offered["installed"]

    def download(repo, name, *, revision, token, local_dir):
        assert (repo, name, revision) == (model.repo, model.gguf, model.revision)
        path = local_dir / name
        with path.open("wb") as handle:
            handle.truncate(model.weights_bytes)
        return str(path)

    verified = []
    monkeypatch.setattr(catalog_module, "hf_hub_download", download)
    monkeypatch.setattr(ModelCatalog, "_verify_weight", lambda self, *args: verified.append(args[1]))
    catalog._download(model)
    assert catalog.jobs[model.id]["state"] == "complete" and verified == [model.gguf]
    inventory = catalog.inventory()
    assert model.id not in {item["id"] for item in inventory["models"]}
    imported = next(item for item in inventory["models"] if item["label"] == model.gguf)
    assert inventory["preferred_model"] == imported["id"] and catalog.explains_law(imported["id"])
