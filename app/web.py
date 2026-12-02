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
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from core.config import AppConfig
from core.pipeline import AILawyerPipeline
from documents.parser import ExtractionError, extract
from ingest import index_path, load_index
from legal.temporal import library_statuses
from memory.case_memory import ConversationMemory
from models.catalog import ModelCatalog, ModelCatalogError
from models.loader import load_llm
from models.providers import CloudLLM, OnlineModel, ProviderCredentials, ProviderError, list_models
from rag.chunker import chunk_user_document
from rag.hybrid import HybridIndex

logger = logging.getLogger(__name__)
ASSETS = Path(__file__).with_name("static")
FILE_LIMIT = 25 * 1024 * 1024
SESSION_IDLE_SECONDS = 3600
MAX_SESSIONS = 32
FILE_TYPES = {".pdf", ".docx", ".txt", ".jpg", ".jpeg", ".png"}


class Question(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=6000)]
    mode: Literal["sources", "local", "online"] = "sources"
    local_model: str | None = Field(default=None, max_length=100)
    online: OnlineModel | None = None
    retrieval: Literal["keyword", "semantic", "hybrid", "off"] = "keyword"
    sources: Literal["all", "legal", "uploads"] = "all"
    legal_editions: Literal["auto", "current", "historical", "all"] = "all"
    passages: int = Field(default=5, ge=1, le=30)
    reranker: bool = False
    temperature: float = Field(default=0.1, ge=0, le=2)
    max_new_tokens: int = Field(default=512, ge=16, le=8192)


@dataclass
class Workspace:
    index: HybridIndex
    documents: dict[str, dict] = field(default_factory=dict)
    memories: dict[str, ConversationMemory] = field(default_factory=dict)
    dense_index: HybridIndex | None = None
    last_seen: float = field(default_factory=monotonic)
    lock: Lock = field(default_factory=Lock)


def build_web_app(cfg: AppConfig) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError):
        return JSONResponse({"detail": "Check the request fields and try again."}, status_code=422)

    legal = load_index(index_path(cfg.index_dir / "legal", "legal_global"))
    if legal is None:
        legal = HybridIndex("legal_global", None)
    embedding_name = cfg.retrieval.embedding_model or legal.embedding_model_name
    dense_legal = legal if legal.embedding_model_name == embedding_name else None
    llm = None
    loaded_model_id = None
    memory_salt = secrets.token_bytes(32)
    catalog = ModelCatalog(cfg.model if cfg.answer_mode == "model" else None, import_dir=cfg.models_dir)
    model_label = Path(cfg.model.gguf_path or cfg.model.base_model).name if cfg.answer_mode == "model" else None
    sessions: dict[str, Workspace] = {}
    sessions_lock = Lock()
    inference_lock = Lock()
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
        if request.url.path == "/api/documents" and request.method == "POST":
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "Invalid upload length."}, 400)
            if length > FILE_LIMIT + 64 * 1024:
                return JSONResponse({"detail": "Files must be at most 25 MiB."}, 413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; object-src 'none'"
        )
        return response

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
    def create_session():
        with sessions_lock:
            cutoff = monotonic() - SESSION_IDLE_SECONDS
            for token, session in list(sessions.items()):
                if session.last_seen < cutoff and not session.lock.locked():
                    del sessions[token]
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "The local workspace has reached its session limit. Clear an existing session.")
            token = secrets.token_urlsafe(32)
            sessions[token] = Workspace(HybridIndex("uploads", None))
        return {
            "token": token,
            "library": list(library.values()),
            "capabilities": {
                "model": model_label,
                "semantic": bool(embedding_name),
                "reranker": bool(cfg.retrieval.reranker_model),
                "temperature": cfg.generation.temperature,
                "max_new_tokens": cfg.model.max_new_tokens,
                "passages": cfg.retrieval.rerank_top_k,
                "chunk_words": cfg.chunking.user_doc_chunk_words,
            },
        }

    def get_workspace(x_workspace: Annotated[str | None, Header()] = None):
        with sessions_lock:
            session = sessions.get(x_workspace) if x_workspace else None
            if session is None or (
                session.last_seen <= monotonic() - SESSION_IDLE_SECONDS and not session.lock.locked()
            ):
                raise HTTPException(401, "This workspace expired. Reload to start a new session.")
            session.last_seen = monotonic()
        return session

    @app.delete("/api/session")
    def close_session(x_workspace: Annotated[str | None, Header()] = None):
        with sessions_lock:
            sessions.pop(x_workspace, None)
        return {"closed": True}

    @app.get("/api/models")
    def models(_session: Workspace = Depends(get_workspace)):
        return catalog.inventory()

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
            session.memories.clear()
        return {"cleared": True}

    @app.post("/api/documents")
    def upload_document(
        upload: Annotated[UploadFile, File()],
        words: Annotated[int, Form(ge=50, le=1000)],
        session: Workspace = Depends(get_workspace),
    ):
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
            try:
                with TemporaryDirectory() as directory:
                    path = Path(directory) / f"document{suffix}"
                    path.write_bytes(content)
                    text, metadata = extract(path)
                chunks = chunk_user_document(
                    text, filename, words, min(cfg.chunking.user_doc_overlap_words, words // 4),
                )
            except ExtractionError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                logger.debug("Document extraction failed", exc_info=True)
                raise HTTPException(422, "Could not read this document. Check the file format.") from exc
            if not chunks:
                raise HTTPException(422, "The document contains no searchable text.")
            retained = [chunk for chunk in session.index.chunks if chunk.source_filename != filename]
            if len(retained) + len(chunks) > 5000:
                raise HTTPException(409, "The workspace text index is full. Start a new session.")
            updated = HybridIndex("uploads", None)
            updated.add(retained + chunks)
            session.index = updated
            session.dense_index = None
            session.memories.clear()
            session.documents[filename] = {
                "name": filename, "size": len(content), "chunks": len(chunks),
                "ocr_pages": metadata["ocr_pages"],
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
        if not retrieval_on and question.mode == "sources":
            raise HTTPException(422, "Retrieval must be on in source search mode.")
        if dense and not embedding_name:
            raise HTTPException(409, "Configure retrieval.embedding_model to use semantic or hybrid search.")
        if question.reranker and retrieval_on and not cfg.retrieval.reranker_model:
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
            key_scope = hashlib.blake2s(online.api_key.get_secret_value().encode(), key=memory_salt).hexdigest()
            memory_key += f":{online.provider}:{online.model}:{key_scope}:{use_uploads and retrieval_on}"
        uses_models = selected_model or dense or (retrieval_on and question.reranker)
        with session.lock, (inference_lock if uses_models else nullcontext()):
            try:
                legal_index, user_index = legal, session.index
                if dense and use_legal:
                    if dense_legal is None:
                        new_index = HybridIndex("legal_global", embedding_name)
                        new_index.add(legal.chunks)
                        dense_legal = new_index
                    legal_index = dense_legal
                if dense and use_uploads:
                    if session.dense_index is None:
                        new_index = HybridIndex("uploads", embedding_name)
                        if dense_legal is not None and dense_legal._embedder is not None:
                            new_index._embedder = dense_legal._embedder
                        new_index.add(session.index.chunks)
                        session.dense_index = new_index
                    user_index = session.dense_index
                if selected_model and loaded_model_id != local_id:
                    if llm is not None:
                        llm = None
                        loaded_model_id = None
                        gc.collect()
                        torch = sys.modules.get("torch")
                        if torch is not None and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    llm = load_llm(catalog.config_for(local_id))
                    loaded_model_id = local_id
                settings = replace(
                    cfg,
                    model=replace(cfg.model, max_new_tokens=question.max_new_tokens),
                    generation=replace(cfg.generation, temperature=question.temperature),
                    retrieval=replace(
                        cfg.retrieval,
                        bm25_top_k=max(cfg.retrieval.bm25_top_k, question.passages)
                        if question.retrieval in {"keyword", "hybrid"} else 0,
                        dense_top_k=max(cfg.retrieval.dense_top_k, question.passages) if dense else 0,
                        rerank_top_k=question.passages,
                        reranker_model=cfg.retrieval.reranker_model if question.reranker else None,
                    ),
                )
                memory = session.memories.get(memory_key)
                if memory is None:
                    memory = ConversationMemory(secrets.token_hex(16), cfg.conversations_dir, cfg.memory.recent_turns)
                    if len(session.memories) >= 16:
                        session.memories.pop(next(iter(session.memories)))
                    session.memories[memory_key] = memory
                generator = llm if selected_model else CloudLLM(online) if online else None
                result = AILawyerPipeline(settings, generator, legal_index, lambda _: user_index).answer(
                    memory.session_id, query, memory,
                    use_legal=use_legal, use_uploads=use_uploads, retrieve=retrieval_on,
                    legal_statuses=legal_statuses,
                )
                del memory.turns[:-memory.recent_turns]
                return result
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
