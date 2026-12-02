"""Run the local Lawyer AI interface."""
from __future__ import annotations

import argparse
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from core.config import AppConfig, load_config
from core.pipeline import AILawyerPipeline
from core.schemas import AnswerResult, SourceType
from ingest import index_path, load_index
from memory.case_memory import ConversationMemory
from models.loader import load_llm
from rag.hybrid import HybridIndex

logger = logging.getLogger(__name__)


@dataclass
class Session:
    index: HybridIndex
    memory: ConversationMemory


def format_sources(result: AnswerResult) -> str:
    lines = [f"Retrieval score: {result.retrieval_confidence:.2f}"]
    seen = set()
    for chunk in result.sources:
        if chunk.source_type == SourceType.LEGAL:
            label = chunk.title or chunk.document_id
            locator = " ".join(filter(None, (chunk.section, chunk.subsection, chunk.clause)))
            if locator:
                label += f" · provision {locator}"
            label += f" · indexed status: {chunk.status.value}"
            if chunk.source:
                label += f" · {chunk.source}"
            if chunk.last_verified:
                label += f" · source reviewed {chunk.last_verified.isoformat()}"
            if chunk.source_url:
                label += f"\n  {chunk.source_url}"
        else:
            label = f"Uploaded document · {chunk.source_filename or chunk.document_id}"
            if chunk.page:
                label += f" · page {chunk.page}"
        if label not in seen:
            lines.append(label)
            seen.add(label)
    for label in sorted({c.label for c in result.citations if not c.verified}):
        lines.append(f"Unmatched model citation: {label}")
    return "\n".join(lines)


def build_app(cfg: AppConfig | None = None):
    import gradio as gr

    cfg = cfg or load_config()
    legal_path = index_path(cfg.index_dir / "legal", "legal_global")
    legal_index = load_index(legal_path) or HybridIndex("legal_global", cfg.retrieval.embedding_model)
    if legal_index.embedding_model_name != cfg.retrieval.embedding_model:
        raise ValueError("The legal index uses a different embedding model. Re-ingest with --replace.")

    llm = load_llm(cfg.model) if cfg.answer_mode == "model" else None

    def new_session():
        sid = str(uuid.uuid4())
        return Session(
            HybridIndex(sid, cfg.retrieval.embedding_model),
            ConversationMemory(sid, cfg.conversations_dir, cfg.memory.recent_turns, cfg.memory.summary_interval),
        )

    with gr.Blocks(title="Lawyer AI", analytics_enabled=False, delete_cache=(600, 3600)) as ui:
        gr.Markdown("# Lawyer AI\nLocal Indian legal research and document search. For legal information only.")
        if legal_index.is_empty():
            gr.Markdown("No legal corpus is indexed. Upload a document to search it, or index a legal corpus and restart.")
        if any("sample_placeholder" in (chunk.source or "").lower() for chunk in legal_index.chunks):
            gr.Markdown("**Demo corpus loaded. It contains placeholder records for testing.**")
        if llm is None:
            gr.Markdown("Source search mode displays matching passages from your local index.")
        else:
            gr.Markdown("Model mode generates a draft from retrieved sources. Check claims against the source text.")

        session = gr.State(new_session)
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Conversation", height=480, render_markdown=False, allow_file_downloads=False,
                )
                msg = gr.Textbox(label="Question", placeholder="Ask about an indexed source or uploaded document")
                send = gr.Button("Send", variant="primary")
            with gr.Column(scale=2):
                files = gr.File(
                    file_count="multiple", file_types=[".pdf", ".docx", ".txt", ".jpg", ".jpeg", ".png"],
                    label="Documents for this session",
                )
                upload_status = gr.Textbox(label="Upload status", interactive=False, lines=2)
                sources_box = gr.Textbox(label="Sources for the last answer", interactive=False, lines=5)

        def handle_upload(uploaded_files, current):
            from documents.parser import extract
            from rag.chunker import chunk_user_document

            logs = []
            known = {chunk.source_filename for chunk in current.index.chunks}
            for file in uploaded_files or []:
                name = Path(file).name
                if name in known:
                    logs.append(f"{name}: already indexed in this session")
                    continue
                try:
                    text, meta = extract(file)
                    chunks = chunk_user_document(
                        text, name, cfg.chunking.user_doc_chunk_words, cfg.chunking.user_doc_overlap_words,
                    )
                    if not chunks:
                        logs.append(f"{name}: no searchable text found")
                        continue
                    current.index.add(chunks)
                    known.add(name)
                    note = f" (OCR pages: {meta['ocr_pages']})" if meta.get("ocr_pages") else ""
                    logs.append(f"{name}: {len(chunks)} chunks indexed{note}")
                except Exception as exc:
                    logs.append(f"{name}: {exc}")
            return "\n".join(logs), current

        def respond(user_msg, history, current):
            query = (user_msg or "").strip()
            if not query:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            pipeline = AILawyerPipeline(cfg, llm, legal_index, lambda _: current.index)
            try:
                result = pipeline.answer(current.memory.session_id, query, current.memory)
            except Exception:
                logger.exception("Could not answer the question")
                raise gr.Error("The local answer failed. Check the server terminal for details.") from None
            messages = (history or []) + [
                {"role": "user", "content": query},
                {"role": "assistant", "content": result.answer},
            ]
            del current.memory.turns[:-current.memory.recent_turns]
            return messages, format_sources(result), "", current

        gr.on(
            [send.click, msg.submit], respond, [msg, chatbot, session], [chatbot, sources_box, msg, session],
            concurrency_id="local_inference", api_name="answer", api_visibility="undocumented",
        )
        files.upload(
            handle_upload, [files, session], [upload_status, session],
            concurrency_id="local_inference", api_name="index_documents", api_visibility="undocumented",
        )
    return ui


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Path to a YAML configuration")
    parser.add_argument("--port", type=int, help="Override the local listening port")
    parser.add_argument("--legacy", action="store_true", help="Run the original Gradio interface")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        cfg = load_config(args.config)
        if cfg.share or cfg.server_name not in {"127.0.0.1", "localhost"}:
            raise ValueError("Local deployment requires a loopback server address and share: false.")
        port = cfg.server_port if args.port is None else args.port
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("The server port must be between 1 and 65535.")
        if not args.legacy:
            import uvicorn

            from app.web import build_web_app

            uvicorn.run(build_web_app(cfg), host=cfg.server_name, port=port, access_log=False, proxy_headers=False)
            return
        try:
            import gradio as gr
        except ImportError:
            parser.exit(1, "Install the lawyer-ai[legacy] extra to use --legacy.\n")

        build_app(cfg).launch(
            server_name=cfg.server_name, server_port=port, share=False,
            max_file_size="25mb", enable_monitoring=False, ssr_mode=False,
            footer_links=[], blocked_paths=[str(cfg.index_dir), str(cfg.conversations_dir)],
            theme=gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Could not start Lawyer AI: {exc}\n")


if __name__ == "__main__":
    main()
