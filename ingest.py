"""Ingestion entrypoint.

    python ingest.py --legal-corpus data/legal/sample_corpus.json
    python ingest.py --user-docs path/to/file1.pdf path/to/file2.docx --session my_case

Legal corpus -> indexes/legal/ (shared, global).
User documents -> indexes/user/<session>/ (isolated per session; never
merged into the global legal index).
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

from core.config import load_config
from documents.parser import extract
from legal.corpus import load_legal_corpus
from rag.chunker import chunk_user_document
from rag.hybrid import HybridIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def index_path(base: Path, namespace: str) -> Path:
    return base / f"{namespace}.pkl"


def save_index(index: HybridIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Don't pickle the loaded embedder object itself -- it'll be reloaded
    # lazily from embedding_model_name on next use.
    embedder = index._embedder
    index._embedder = None
    with open(path, "wb") as f:
        pickle.dump(index, f)
    index._embedder = embedder


def load_index(path: Path) -> HybridIndex | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legal-corpus", help="Path to a legal corpus JSON file")
    parser.add_argument("--user-docs", nargs="*", help="Paths to user document files")
    parser.add_argument("--session", default="default", help="Session id for user document isolation")
    args = parser.parse_args()

    cfg = load_config()

    if args.legal_corpus:
        chunks = load_legal_corpus(args.legal_corpus)
        idx_file = index_path(cfg.index_dir / "legal", "legal_global")
        index = load_index(idx_file) or HybridIndex(
            namespace="legal_global", embedding_model_name=cfg.retrieval.embedding_model
        )
        index.add(chunks)
        save_index(index, idx_file)
        logger.info("Indexed %d legal chunks into %s", len(chunks), idx_file)

    if args.user_docs:
        idx_file = index_path(cfg.index_dir / "user", args.session)
        index = load_index(idx_file) or HybridIndex(
            namespace=args.session, embedding_model_name=cfg.retrieval.embedding_model
        )
        for doc_path in args.user_docs:
            try:
                text, meta = extract(doc_path)
            except Exception as e:
                logger.error("Failed to extract %s: %s", doc_path, e)
                continue
            chunks = chunk_user_document(
                text,
                source_filename=Path(doc_path).name,
                chunk_words=cfg.chunking.user_doc_chunk_words,
                overlap_words=cfg.chunking.user_doc_overlap_words,
            )
            index.add(chunks)
            logger.info(
                "Indexed %d chunks from %s (OCR used on pages: %s)",
                len(chunks), doc_path, meta.get("ocr_pages") or "none",
            )
        save_index(index, idx_file)


if __name__ == "__main__":
    main()
