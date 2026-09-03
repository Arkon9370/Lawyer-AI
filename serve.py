"""AI Lawyer local UI.

    python serve.py

Launches a local-only (127.0.0.1, share=False) Gradio app. Requires a base
model + (optionally) a LoRA adapter to actually generate; without a GPU/model
available this will fail at load time -- see README for CPU/GGUF fallback.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

import gradio as gr

from core.config import load_config
from core.pipeline import AILawyerPipeline
from ingest import load_index, index_path
from memory.case_memory import ConversationMemory
from models.loader import load_llm
from rag.hybrid import HybridIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

cfg = load_config()

DISCLAIMER = (
    "\n\n> ⚠️ AI Lawyer provides legal information, not legal advice, and is not a "
    "substitute for a registered advocate."
)


def build_app():
    legal_idx_file = index_path(cfg.index_dir / "legal", "legal_global")
    legal_index = load_index(legal_idx_file) or HybridIndex(
        namespace="legal_global", embedding_model_name=cfg.retrieval.embedding_model
    )
    if legal_index.is_empty():
        logger.warning(
            "Legal index is EMPTY. Run `python ingest.py --legal-corpus <path>` first, "
            "otherwise every substantive legal question will abstain rather than "
            "hallucinate an answer."
        )

    user_indexes: dict[str, HybridIndex] = {}

    def user_index_factory(session_id: str) -> HybridIndex:
        if session_id not in user_indexes:
            f = index_path(cfg.index_dir / "user", session_id)
            user_indexes[session_id] = load_index(f) or HybridIndex(
                namespace=session_id, embedding_model_name=cfg.retrieval.embedding_model
            )
        return user_indexes[session_id]

    llm = load_llm(cfg.model)
    pipeline = AILawyerPipeline(cfg, llm, legal_index, user_index_factory)

    with gr.Blocks(title="AI Lawyer") as ui:
        gr.Markdown("# ⚖️ AI Lawyer — Local Indian Legal Intelligence Assistant\n"
                     "Runs 100% locally. Legal information, not legal advice.")

        session_id = gr.State(str(uuid.uuid4()))

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Conversation", height=480)
                msg = gr.Textbox(placeholder="Ask a legal question or about an uploaded document…")
                send = gr.Button("Send", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### 📂 Documents (this session only)")
                files = gr.File(file_count="multiple", label="Upload contract/notice/etc.")
                upload_status = gr.Markdown()
                gr.Markdown("### 🔎 Sources for last answer")
                sources_box = gr.Markdown()

        def handle_upload(uploaded_files, sid):
            from documents.parser import extract
            from rag.chunker import chunk_user_document

            idx = user_index_factory(sid)
            logs = []
            for f in uploaded_files or []:
                try:
                    text, meta = extract(f.name)
                    chunks = chunk_user_document(
                        text, source_filename=Path(f.name).name,
                        chunk_words=cfg.chunking.user_doc_chunk_words,
                        overlap_words=cfg.chunking.user_doc_overlap_words,
                    )
                    idx.add(chunks)
                    logs.append(f"✅ {Path(f.name).name}: {len(chunks)} chunks indexed"
                                + (f" (OCR on pages {meta['ocr_pages']})" if meta.get("ocr_pages") else ""))
                except Exception as e:
                    logs.append(f"❌ {Path(f.name).name}: {e}")
            return "\n".join(logs)

        def respond(user_msg, history, sid):
            mem = ConversationMemory(
                session_id=sid, storage_dir=cfg.conversations_dir,
                recent_turns=cfg.memory.recent_turns, summary_interval=cfg.memory.summary_interval,
            )
            result = pipeline.answer(sid, user_msg, mem)
            answer = result.answer + (DISCLAIMER if not result.abstained else "")
            history = history + [[user_msg, answer]]

            src_lines = [f"**Confidence:** {result.retrieval_confidence:.2f}"]
            for c in result.citations:
                mark = "✅ verified" if c.verified else "⚠️ UNVERIFIED"
                src_lines.append(f"- {c.label} — {mark}")
            return history, "\n".join(src_lines)

        send.click(respond, [msg, chatbot, session_id], [chatbot, sources_box]).then(lambda: "", None, msg)
        msg.submit(respond, [msg, chatbot, session_id], [chatbot, sources_box]).then(lambda: "", None, msg)
        files.upload(handle_upload, [files, session_id], upload_status)

    return ui


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name=cfg.server_name,  # 127.0.0.1 by default -- local only
        server_port=cfg.server_port,
        share=cfg.share,  # False by default -- never expose user legal docs publicly
    )
