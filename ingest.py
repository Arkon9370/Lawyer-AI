"""Ingestion entrypoint.

    python ingest.py --legal-corpus data/legal/sample_corpus.json
    python ingest.py --user-docs path/to/file1.pdf path/to/file2.docx --session my_case

Legal corpus -> indexes/legal/ (shared, global).
User documents -> indexes/user/<session>/ (isolated per session; never
merged into the global legal index).
"""
from __future__ import annotations

import argparse
import copy
import logging
import pickle
import re
from tempfile import NamedTemporaryFile
from pathlib import Path

from filelock import FileLock

from core.config import load_config
from documents.parser import extract
from legal.corpus import load_legal_corpus
from rag.chunker import chunk_user_document
from rag.hybrid import HybridIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def index_path(base: Path, namespace: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", namespace):
        raise ValueError("Session IDs must use 1 to 128 letters, digits, underscores, or hyphens.")
    return base / f"{namespace}.pkl"


def save_index(index: HybridIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Don't pickle the loaded embedder object itself -- it'll be reloaded
    # lazily from embedding_model_name on next use.
    snapshot = copy.copy(index)
    snapshot._embedder = None
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            pickle.dump(snapshot, f)
            f.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_index(path: Path) -> HybridIndex | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            raise RuntimeError(f"{path} was not downloaded, only its Git LFS placeholder. Run `git lfs install` and `git lfs pull`.")
        f.seek(0)
        index = pickle.load(f)
    # Old snapshots may lack fields added to Chunk since they were written.
    index.chunks = [type(chunk).model_validate(chunk.model_dump()) for chunk in index.chunks]
    if index.chunks:
        index.refresh_keywords()
        if index._dense_vectors is not None:
            index._prepare_dense()
    return index


def main(argv=None):
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--legal-corpus", nargs="+", help="Paths to legal corpus JSON files")
    inputs.add_argument("--user-docs", nargs="+", help="Paths to user document files")
    parser.add_argument("--session", default="default", help="Session id for user document isolation")
    parser.add_argument("--replace", action="store_true", help="Rebuild the selected index from these inputs")
    parser.add_argument("--config", help="Path to a YAML configuration")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        namespace = "legal_global" if args.legal_corpus else args.session
        kind = "legal" if args.legal_corpus else "user"
        idx_file = index_path(cfg.index_dir / kind, namespace)
        chunks = []
        for path in args.legal_corpus or []:
            chunks.extend(load_legal_corpus(path))
        for path in args.user_docs or []:
            text, _ = extract(path)
            document_chunks = chunk_user_document(
                text, Path(path).name, cfg.chunking.user_doc_chunk_words,
                cfg.chunking.user_doc_overlap_words,
            )
            if not document_chunks:
                raise ValueError(f"No text could be extracted from {path}")
            chunks.extend(document_chunks)
        if not chunks:
            raise ValueError("No source text found in the supplied files.")
        idx_file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{idx_file}.lock", timeout=60):
            index = None if args.replace else load_index(idx_file)
            index = index or HybridIndex(namespace, cfg.retrieval.embedding_model)
            if index.embedding_model_name != cfg.retrieval.embedding_model:
                raise ValueError("The embedding model changed. Re-ingest all inputs with --replace.")
            index.add(chunks)
            save_index(index, idx_file)
        logger.info("Processed %d chunks. %s now contains %d chunks.", len(chunks), idx_file, len(index.chunks))
    except Exception as exc:
        parser.exit(1, f"Ingestion failed: {exc}\n")


if __name__ == "__main__":
    main()
