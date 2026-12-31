"""Local HTTP interface for the Lawyer AI workspace."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import secrets
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field, SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from core.config import AppConfig
from core.resources import resource_path
from core.pipeline import AILawyerPipeline
from core.schemas import AnswerResult
from documents.parser import ExtractionError, extract
from ingest import index_path, load_index
from legal.temporal import library_statuses
from memory.case_memory import ConversationMemory
from memory.history import LOGIN_SECONDS, ConversationMissing, HistoryStore
from models.catalog import CATALOG, ModelCatalog, ModelCatalogError
from models.loader import LazyLLM, ModelContextError, load_llm
from models.providers import CloudLLM, OnlineModel, ProviderCredentials, ProviderError, list_models
from rag.chunker import ChunkLimitError, chunk_user_document
from rag.hybrid import HybridIndex
from rag.reranker import local_reranker
from rag.semantic import SemanticSetup, shipped_vectors
from rag.web_search import WebSearchInputError, WebSearchOptions, has_configured_key, search_web
from training.data import MAX_BYTES as DATASET_FILE_LIMIT
from training.jobs import JobRequest, TrainingJobs, runtime_available
from training.library import DatasetLibrary

logger = logging.getLogger(__name__)
ASSETS = resource_path("app", "static")
FILE_LIMIT = 25 * 1024 * 1024
UPLOAD_CHUNK_LIMIT = 5000
SESSION_IDLE_SECONDS = 3600
MAX_SESSIONS = 32
FILE_TYPES = {".pdf", ".docx", ".txt", ".jpg", ".jpeg", ".png"}
PROFILE_COOKIE = "lawyer_ai_profile"
ANSWER_MARKDOWN = MarkdownIt("js-default", {"breaks": True}).disable("image")
ANSWER_MARKDOWN.validateLink = lambda url: url.startswith(("https://", "http://"))


class Question(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=6000)]
    mode: Literal["sources", "local", "online"] = "sources"
    local_model: str | None = Field(default=None, max_length=100)
    online: OnlineModel | None = None
    web_search: WebSearchOptions | None = None
    retrieval: Literal["keyword", "semantic", "hybrid", "off"] = "keyword"
    sources: Literal["all", "legal", "uploads"] = "all"
    legal_editions: Literal["auto", "current", "historical", "all"] = "all"
    passages: int = Field(default=5, ge=1, le=30)
    keyword_candidates: int | None = Field(default=None, ge=1, le=100)
    semantic_candidates: int | None = Field(default=None, ge=1, le=100)
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    reranker: bool = False
    handwritten_notes: bool | None = None
    temperature: float = Field(default=0.1, ge=0, le=2)
    max_new_tokens: int = Field(default=512, ge=16, le=8192)


class ProfileCredentials(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{2,31}$")
    password: SecretStr = Field(min_length=10, max_length=128)


class HubDataset(BaseModel):
    repo: str = Field(min_length=3, max_length=128)


class HubFile(HubDataset):
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    filename: str = Field(min_length=7, max_length=512)
    reviewed: Literal[True]


@dataclass
class Workspace:
    index: HybridIndex
    profile: str | None = None
    login: str | None = None
    conversation: str | None = None
    upload_scope: str = ""
    documents: dict[str, dict] = field(default_factory=dict)
    memories: dict[str, ConversationMemory] = field(default_factory=dict)
    dense_index: HybridIndex | None = None
    loading_model: str | None = None
    last_seen: float = field(default_factory=monotonic)
    lock: Lock = field(default_factory=Lock)

    def switch_conversation(self, conversation: str | None):
        self.conversation = conversation
        self.memories.clear()
        if self.profile:
            self.index = HybridIndex("uploads", None)
            self.documents.clear()
            self.dense_index = None
            self.upload_scope = ""


def build_web_app(cfg: AppConfig, *, desktop_device: str | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError):
        return JSONResponse({"detail": "Check the request fields and try again."}, status_code=422)

    legal = load_index(index_path(cfg.index_dir / "legal", "legal_global"))
    if legal is None:
        legal = HybridIndex("legal_global", None)
    embedding_name = cfg.retrieval.embedding_model or legal.embedding_model_name
    dense_legal = legal if embedding_name and legal.embedding_model_name == embedding_name else None
    semantic_setup = SemanticSetup(legal, cfg.models_dir / "embeddings", shipped_vectors(cfg.index_dir))
    llm = None
    loaded_model_id = None
    history = HistoryStore(cfg.conversations_dir)
    catalog = ModelCatalog(cfg.model if cfg.answer_mode == "model" else None, import_dir=cfg.models_dir, desktop_device=desktop_device)
    if desktop_device:
        app.state.desktop_catalog = catalog
    reranker_model = cfg.retrieval.reranker_model or (local_reranker() if desktop_device != "cpu" else None)
    model_label = Path(cfg.model.gguf_path or cfg.model.base_model).name if cfg.answer_mode == "model" else None
    sessions: dict[str, Workspace] = {}
    sessions_lock = Lock()
    profile_lock = Lock()
    inference_lock = Lock()
    datasets = DatasetLibrary(cfg.data_dir / "training" / "profiles")
    training = TrainingJobs(cfg.models_dir / "training", datasets, inference_lock)
    library = {}
    for chunk in legal.chunks:
        record = library.setdefault(chunk.document_id, {
            "title": chunk.title or chunk.document_id, "count": 0, "demo": False,
            "status": chunk.status.value, "source_url": chunk.source_url,
        })
        record["count"] += 1
        record["demo"] |= "sample_placeholder" in (chunk.source or "").lower()

    @app.middleware("http")
    async def request_policy(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host', '')}":
            return JSONResponse({"detail": "This workspace accepts same-origin requests only."}, 403)
        upload_limit = {"/api/documents": FILE_LIMIT, "/api/training/datasets": DATASET_FILE_LIMIT}.get(request.url.path)
        if upload_limit and request.method == "POST":
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "Invalid upload length."}, 400)
            if length > upload_limit + 64 * 1024:
                return JSONResponse({"detail": f"Files must be at most {upload_limit // 1024**2} MiB."}, 413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; object-src 'none'"
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def frontend():
        return FileResponse(ASSETS / "index.html")

    @app.get("/styles.css")
    def styles():
        return FileResponse(ASSETS / "styles.css", media_type="text/css")

    @app.get("/app.js")
    def script():
        return FileResponse(ASSETS / "app.js", media_type="text/javascript")

    @app.post("/api/session")
    def create_session(request: Request):
        login = request.cookies.get(PROFILE_COOKIE)
        profile = history.profile(login)
        with sessions_lock:
            cutoff = monotonic() - SESSION_IDLE_SECONDS
            for token, session in list(sessions.items()):
                if session.last_seen < cutoff and not session.lock.locked():
                    del sessions[token]
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "The local workspace has reached its session limit. Clear an existing session.")
            token = secrets.token_urlsafe(32)
            sessions[token] = Workspace(
                HybridIndex("uploads", None),
                profile=profile["id"] if profile else None,
                login=login if profile else None,
            )
        return {
            "token": token,
            "profile": {"name": profile["name"]} if profile else None,
            "library": list(library.values()),
            "capabilities": {
                "model": model_label,
                "semantic": bool(embedding_name),
                "reranker": bool(reranker_model),
                "temperature": cfg.generation.temperature,
                "max_new_tokens": cfg.model.max_new_tokens,
                "passages": cfg.retrieval.rerank_top_k,
                "chunk_words": cfg.chunking.user_doc_chunk_words,
                "chunk_overlap": cfg.chunking.user_doc_overlap_words,
                "keyword_candidates": min(100, max(1, cfg.retrieval.bm25_top_k)),
                "semantic_candidates": min(100, max(1, cfg.retrieval.dense_top_k)),
                "min_confidence": cfg.retrieval.min_confidence,
                "web_search_key_configured": has_configured_key(),
            },
        }

    def get_workspace(request: Request, x_workspace: Annotated[str | None, Header()] = None):
        with sessions_lock:
            session = sessions.get(x_workspace) if x_workspace else None
            if session is None or (
                session.last_seen <= monotonic() - SESSION_IDLE_SECONDS and not session.lock.locked()
            ):
                raise HTTPException(401, "This workspace expired. Reload to start a new session.")
            session.last_seen = monotonic()
        if session.profile and (
            request.cookies.get(PROFILE_COOKIE) != session.login or history.profile(session.login) is None
        ):
            raise HTTPException(401, "This profile session expired. Reload to sign in again.")
        return session

    @app.get("/api/model-loading")
    def model_loading(session: Workspace = Depends(get_workspace), model: str | None = None):
        # The answer request holds the workspace lock while the model loads.
        if model:
            return {"loading": session.loading_model == model, "ready": loaded_model_id == model}
        return {"loading": bool(session.loading_model)}

    def set_login(request: Request, response: Response, profile: dict):
        login = history.sign_in(profile["id"], request.cookies.get(PROFILE_COOKIE))
        response.set_cookie(
            PROFILE_COOKIE, login, httponly=True, samesite="strict", max_age=LOGIN_SECONDS,
            secure=request.url.scheme == "https",
        )
        return {"name": profile["name"]}

    @app.post("/api/profiles", status_code=201)
    def register(credentials: ProfileCredentials, request: Request, response: Response):
        with profile_lock:
            profile = history.register(credentials.name, credentials.password.get_secret_value())
        if not profile:
            raise HTTPException(409, "That profile name is already in use.")
        return set_login(request, response, profile)

    @app.post("/api/login")
    def login(credentials: ProfileCredentials, request: Request, response: Response):
        with profile_lock:
            profile = history.authenticate(credentials.name, credentials.password.get_secret_value())
        if not profile:
            raise HTTPException(401, "The profile name or password did not match.")
        return set_login(request, response, profile)

    @app.delete("/api/login")
    def logout(response: Response, session: Workspace = Depends(get_workspace)):
        if session.login:
            history.sign_out(session.login)
        response.delete_cookie(PROFILE_COOKIE, httponly=True, samesite="strict")
        return {"closed": True}

    @app.delete("/api/session")
    def close_session(x_workspace: Annotated[str | None, Header()] = None):
        with sessions_lock:
            sessions.pop(x_workspace, None)
        return {"closed": True}

    @app.get("/api/models")
    def models(session: Workspace = Depends(get_workspace)):
        inventory = catalog.inventory()
        if session.profile:
            ready = {item["id"] for item in catalog.training_options() if item["installed"]}
            for job in training.list(session.profile):
                if job["phase"] == "completed":
                    base = job["options"]["model"]
                    inventory["models"].append({
                        "id": f"adapter-{job['id']}", "label": f"{job['dataset']['title']} · {CATALOG[base].label}"
                        + {"worse": " · worse than base", "guessing": " · reads clauses by guessing"}.get(
                            job.get("metrics", {}).get("verdict"), ""),
                        "kind": "adapter", "installed": True,
                        "usable": base in ready and job["base_revision"] == CATALOG[base].revision,
                        "fit": "Locally trained LoRA adapter for this profile.",
                    })
        return inventory

    def training_profile(session: Workspace = Depends(get_workspace)):
        if not session.profile:
            raise HTTPException(403, "Sign in from History to manage training datasets and adapters.")
        return session.profile

    @app.get("/api/training")
    def training_workspace(profile: str = Depends(training_profile)):
        return {"datasets": datasets.search(profile, ""), "jobs": training.list(profile),
                "models": catalog.training_options(), "runtime": runtime_available()}

    @app.get("/api/training/datasets")
    def search_datasets(q: Annotated[str, Field(max_length=100)] = "", profile: str = Depends(training_profile)):
        return {"datasets": datasets.search(profile, q)}

    @app.post("/api/training/datasets", status_code=201)
    def import_dataset(
        upload: Annotated[UploadFile, File()],
        reviewed: Annotated[bool, Form()],
        profile: str = Depends(training_profile),
    ):
        filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        if not reviewed or not filename.lower().endswith(".jsonl") or len(filename) > 180:
            raise HTTPException(422, "Choose a JSONL file and confirm its training use.")
        payload = upload.file.read(DATASET_FILE_LIMIT + 1)
        if len(payload) > DATASET_FILE_LIMIT:
            raise HTTPException(413, "Choose a JSONL file of at most 32 MiB.")
        try:
            with TemporaryDirectory() as directory:
                source = Path(directory) / "records.jsonl"
                source.write_bytes(payload)
                return datasets.save(profile, source, filename, "Local import")
        except UnicodeError as exc:
            raise HTTPException(422, "Save the dataset as UTF-8 JSONL.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/training/hub")
    def search_hub(q: Annotated[str, Field(min_length=2, max_length=100)], _profile: str = Depends(training_profile)):
        try:
            return {"datasets": datasets.hub_search(q)}
        except Exception as exc:
            logger.warning("Dataset search failed: %s", type(exc).__name__)
            raise HTTPException(502, "Could not search Hugging Face. Check your connection and retry.") from None

    @app.post("/api/training/hub/files")
    def inspect_hub(dataset: HubDataset, _profile: str = Depends(training_profile)):
        try:
            return datasets.hub_files(dataset.repo)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception:
            raise HTTPException(502, "Could not read the dataset files on Hugging Face.") from None

    @app.post("/api/training/hub/import", status_code=201)
    def import_hub(dataset: HubFile, profile: str = Depends(training_profile)):
        try:
            return datasets.hub_import(profile, dataset.repo, dataset.revision, dataset.filename)
        except UnicodeError as exc:
            raise HTTPException(422, "The selected dataset is not UTF-8 JSONL.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception:
            raise HTTPException(502, "The dataset file could not be downloaded.") from None

    @app.post("/api/training/jobs", status_code=202)
    def start_training(job: JobRequest, profile: str = Depends(training_profile)):
        try:
            base = catalog.training_base(job.model)
            return training.start(profile, job, base, CATALOG[job.model].revision)
        except (ModelCatalogError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/training/jobs/{identifier}/cancel")
    def cancel_training(identifier: str, profile: str = Depends(training_profile)):
        try:
            training.cancel(profile, identifier)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"cancelling": True}

    @app.get("/api/retrieval/semantic")
    def semantic_status(_session: Workspace = Depends(get_workspace)):
        if embedding_name:
            return {"phase": "ready", "label": embedding_name, "download_mb": 0}
        return semantic_setup.status()

    @app.post("/api/retrieval/semantic")
    def enable_semantic(_session: Workspace = Depends(get_workspace)):
        if embedding_name:
            return {"phase": "ready", "label": embedding_name, "download_mb": 0}
        return semantic_setup.start()

    @app.get("/api/training/audit")
    def training_audit(_session: Workspace = Depends(get_workspace)):
        path = cfg.data_dir / "training" / "T01.audit.json"
        if not path.is_file():
            return {"available": False}
        report = json.loads(path.read_text(encoding="utf-8"))
        return {
            "available": True, "dataset": report["dataset"], "decision": report["decision"],
            "counts": report["counts"], "approved_training_rows": report["approved_training_rows"],
        }

    @app.post("/api/models/{identifier}/download")
    def download_model(identifier: str, _session: Workspace = Depends(get_workspace)):
        try:
            return catalog.start_download(identifier)
        except ModelCatalogError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/providers/connection")
    def connect_provider(credentials: ProviderCredentials, _session: Workspace = Depends(get_workspace)):
        try:
            return {"models": list_models(credentials)}
        except ProviderError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @app.delete("/api/conversation")
    def clear_conversation(session: Workspace = Depends(get_workspace)):
        with session.lock:
            session.switch_conversation(None)
        return {"cleared": True}

    @app.get("/api/history")
    def list_history(session: Workspace = Depends(get_workspace)):
        return {"conversations": history.conversations(session.profile) if session.profile else []}

    @app.post("/api/history/{identifier}/open")
    def open_conversation(identifier: str, session: Workspace = Depends(get_workspace)):
        with session.lock:
            try:
                timeline = history.open(session.profile, identifier) if session.profile else None
            except ConversationMissing:
                timeline = None
            if timeline is None:
                raise HTTPException(404, "Conversation not found in this profile.")
            if session.conversation != identifier:
                session.switch_conversation(identifier)
            for turn in timeline["turns"]:
                reply = turn["reply"]
                if reply.pop("generated", False):
                    reply["answer_html"] = ANSWER_MARKDOWN.render(reply["answer"])
            return {**timeline, "documents": list(session.documents.values())}

    def save_reply(session: Workspace, question: Question, query: str, result: AnswerResult, scope: str):
        if session.profile:
            display = result.model_dump(mode="json", exclude={"answer_html", "conversation_id"})
            display.update(
                generated=result.answer_html is not None, mode=question.mode, retrieval=question.retrieval,
                model=question.online.model if question.mode == "online" and question.online else question.local_model,
            )
            session.conversation = history.append(session.profile, session.conversation, query, display, scope)
            result.conversation_id = session.conversation
        return result

    @app.post("/api/documents")
    def upload_document(
        upload: Annotated[UploadFile, File()],
        words: Annotated[int, Form(ge=50, le=1000)],
        session: Workspace = Depends(get_workspace),
        overlap: Annotated[int | None, Form(ge=0, le=999)] = None,
    ):
        if overlap is None:
            overlap = min(cfg.chunking.user_doc_overlap_words, words // 4)
        if overlap >= words:
            raise HTTPException(422, "Chunk overlap must be smaller than the chunk size.")
        filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(filename).suffix.lower()
        if suffix not in FILE_TYPES or len(filename) > 240:
            raise HTTPException(422, "Choose a PDF, DOCX, TXT, JPEG, or PNG file with a valid filename.")
        if upload.size is not None and upload.size > FILE_LIMIT:
            raise HTTPException(413, "Files must be at most 25 MiB.")
        content = upload.file.read(FILE_LIMIT + 1)
        if len(content) > FILE_LIMIT:
            raise HTTPException(413, "Files must be at most 25 MiB.")
        with session.lock:
            if filename not in session.documents and len(session.documents) >= 25:
                raise HTTPException(409, "A workspace can contain up to 25 documents.")
            retained = [chunk for chunk in session.index.chunks if chunk.source_filename != filename]
            try:
                with TemporaryDirectory() as directory:
                    path = Path(directory) / f"document{suffix}"
                    path.write_bytes(content)
                    text, metadata = extract(path)
                chunks = chunk_user_document(
                    text, filename, words, overlap, max_chunks=UPLOAD_CHUNK_LIMIT - len(retained),
                )
            except ChunkLimitError as exc:
                raise HTTPException(409, "This upload exceeds the workspace text index limit. Reduce chunk overlap or start a new session.") from exc
            except ExtractionError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                logger.debug("Document extraction failed", exc_info=True)
                raise HTTPException(422, "Could not read this document. Check the file format.") from exc
            if not chunks:
                raise HTTPException(422, "The document contains no searchable text.")
            updated = HybridIndex("uploads", None)
            updated.add(retained + chunks)
            session.index = updated
            session.dense_index = None
            session.memories.clear()
            session.upload_scope = secrets.token_hex(16)
            session.documents[filename] = {
                "name": filename, "size": len(content), "chunks": len(chunks),
                "ocr_pages": metadata["ocr_pages"],
                "chunk_words": words, "chunk_overlap": overlap,
            }
            return {"documents": list(session.documents.values())}

    @app.post("/api/answer")
    def answer(question: Question, session: Workspace = Depends(get_workspace)):
        nonlocal dense_legal, llm, loaded_model_id
        query = question.query.strip()
        if not query:
            raise HTTPException(422, "Enter a research question.")
        selected_model = question.mode == "local"
        online = question.online if question.mode == "online" else None
        if question.mode == "online" and online is None:
            raise HTTPException(422, "Select an online model and enter its API key.")
        dense = question.retrieval in {"semantic", "hybrid"}
        retrieval_on = question.retrieval != "off"
        local_id = question.local_model or ("configured" if model_label else None)
        if selected_model and not local_id:
            raise HTTPException(409, "Select an installed local model.")
        adapter_config = None
        if selected_model and local_id.startswith("adapter-"):
            if not session.profile:
                raise HTTPException(403, "Sign in to use adapters from your profile.")
            try:
                record, adapter = training.adapter(session.profile, local_id.removeprefix("adapter-"))
                base = record["options"]["model"]
                if record["base_revision"] != CATALOG[base].revision:
                    raise ValueError("This adapter uses a different base model revision.")
                adapter_config = replace(cfg.model, base_model=str(catalog.training_base(base)),
                                         adapter_dir=str(adapter), gguf_path=None, quantization="none", device="auto")
            except (ModelCatalogError, ValueError) as exc:
                raise HTTPException(409, str(exc)) from exc
        if not retrieval_on and question.mode == "sources" and question.web_search is None:
            raise HTTPException(422, "Turn on indexed retrieval or web search in source search mode.")
        prepared_legal = semantic_setup.index
        if dense and not embedding_name and prepared_legal is None:
            raise HTTPException(409, "Enable semantic search in Answer settings before using this retrieval mode.")
        if question.reranker and retrieval_on and not reranker_model:
            raise HTTPException(409, "Configure retrieval.reranker_model to rerank passages.")
        use_legal = question.sources != "uploads"
        use_uploads = question.sources != "legal"
        legal_statuses = library_statuses(question.legal_editions, query)
        edition_key = ",".join(sorted(status.value for status in legal_statuses)) if legal_statuses else "all"
        memory_key = f"{question.mode}:{local_id or ''}:{question.sources if retrieval_on else 'no-retrieval'}:{edition_key}"
        if online:
            if retrieval_on and use_uploads and not online.share_uploads:
                if not use_legal:
                    raise HTTPException(422, "Allow sharing uploaded excerpts to use this source with an online model.")
                use_uploads = False
            key_scope = hashlib.blake2s(online.api_key.get_secret_value().encode(), key=history.memory_salt).hexdigest()
            memory_key += f":{online.provider}:{online.model}:{key_scope}:{use_uploads and retrieval_on}"
        web = None
        if question.web_search is not None:
            try:
                web = search_web(query, question.web_search)
            except WebSearchInputError as exc:
                raise HTTPException(422, str(exc)) from exc
        if web is not None and not retrieval_on and question.mode == "sources":
            with session.lock:
                return save_reply(session, question, query, AnswerResult(
                    answer="Web search results" if web.hits else "No web results to show.",
                    web_search=web, abstained=not web.hits,
                ), "web-only")
        def local_generator():
            nonlocal llm, loaded_model_id
            if llm is None or loaded_model_id != local_id:
                session.loading_model = local_id
                try:
                    if llm is not None:
                        llm = None
                        loaded_model_id = None
                        gc.collect()
                        torch = sys.modules.get("torch")
                        if torch is not None and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    llm = load_llm(adapter_config or catalog.config_for(local_id))
                    loaded_model_id = local_id
                finally:
                    session.loading_model = None
            return llm

        uses_models = selected_model or dense or (retrieval_on and question.reranker)
        with session.lock, (inference_lock if uses_models else nullcontext()):
            try:
                if use_uploads and retrieval_on and session.documents:
                    memory_key += f":{session.upload_scope}"
                legal_index, user_index = legal, session.index
                active_dense = prepared_legal or dense_legal
                if dense and use_legal and active_dense is None:
                    dense_legal = legal.with_embeddings(embedding_name)
                    active_dense = dense_legal
                if dense and use_legal:
                    legal_index = active_dense
                if dense and use_uploads:
                    if session.dense_index is None:
                        session.dense_index = session.index.with_embeddings(
                            active_dense.embedding_model_name if active_dense else embedding_name,
                            active_dense._embedder if active_dense else None,
                        )
                    user_index = session.dense_index
                settings = replace(
                    cfg,
                    model=replace(
                        cfg.model, max_new_tokens=question.max_new_tokens,
                        explains_law=not selected_model or catalog.explains_law(local_id),
                    ),
                    generation=replace(cfg.generation, temperature=question.temperature),
                    retrieval=replace(
                        cfg.retrieval,
                        bm25_top_k=(question.keyword_candidates or max(cfg.retrieval.bm25_top_k, question.passages))
                        if question.retrieval in {"keyword", "hybrid"} else 0,
                        dense_top_k=(question.semantic_candidates or max(cfg.retrieval.dense_top_k, question.passages))
                        if dense else 0,
                        rerank_top_k=question.passages,
                        min_confidence=cfg.retrieval.min_confidence
                        if question.min_confidence is None else question.min_confidence,
                        reranker_model=reranker_model if question.reranker else None,
                    ),
                )
                memory = session.memories.get(memory_key)
                if memory is None:
                    memory = ConversationMemory(secrets.token_hex(16), cfg.conversations_dir, cfg.memory.recent_turns)
                    if len(session.memories) >= 16:
                        session.memories.pop(next(iter(session.memories)))
                    session.memories[memory_key] = memory
                if session.profile and session.conversation:
                    memory.turns = history.recent(session.profile, session.conversation, memory_key, memory.recent_turns)
                generator = LazyLLM(local_generator) if selected_model else CloudLLM(online) if online else None
                result = AILawyerPipeline(settings, generator, legal_index, lambda _: user_index).answer(
                    memory.session_id, query, memory,
                    use_legal=use_legal, use_uploads=use_uploads, retrieve=retrieval_on,
                    legal_statuses=legal_statuses,
                    use_notes=cfg.retrieval.handwritten_notes
                    if question.handwritten_notes is None else question.handwritten_notes,
                )
                del memory.turns[:-memory.recent_turns]
                if result.answer_kind or (generator is not None and not result.abstained):
                    result.answer_html = ANSWER_MARKDOWN.render(result.answer)
                result.web_search = web
                return save_reply(session, question, query, result, memory_key)
            except ModelContextError as exc:
                raise HTTPException(422, str(exc)) from exc
            except ProviderError as exc:
                raise HTTPException(exc.status, str(exc)) from exc
            except ModelCatalogError as exc:
                raise HTTPException(409, str(exc)) from exc
            except Exception:
                if online:
                    logger.warning("Online generation or retrieval failed for %s", online.provider)
                else:
                    logger.exception("Local retrieval or generation failed")
                raise HTTPException(503, "The request failed. Check the selected model and retrieval settings.") from None

    return app
