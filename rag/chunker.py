"""Chunking strategies.

- Legal corpus records are already section/subsection granular (see
  legal/corpus.py) -- no further splitting needed in the common case,
  but very long sections are split while keeping section metadata intact.
- User documents get page-aware, overlapping word-window chunks, since
  they generally don't have a machine-readable structural schema.
"""
from __future__ import annotations

import re
import uuid

from core.schemas import Chunk, SourceType

PAGE_MARKER_RE = re.compile(r"\[PAGE (\d+)\]")


class ChunkLimitError(ValueError):
    pass


def chunk_legal_text(text: str, max_words: int = 350) -> list[str]:
    """Split an overly long single legal section into sub-chunks, preferring
    sentence boundaries."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.;])\s+", text)
    chunks, current = [], []
    count = 0
    for s in sentences:
        w = len(s.split())
        if count + w > max_words and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(s)
        count += w
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_user_document(
    text: str,
    source_filename: str,
    chunk_words: int = 350,
    overlap_words: int = 60,
    *,
    max_chunks: int | None = None,
) -> list[Chunk]:
    """Split page-tagged text (from documents/parser.extract) into overlapping
    word-window chunks, preserving page numbers in metadata."""
    # Split by page markers so each chunk knows which page it came from.
    segments = PAGE_MARKER_RE.split(text)
    # segments == ["", "1", page1_text, "2", page2_text, ...] if markers present
    page_texts: list[tuple[int | None, str]] = []
    if len(segments) > 1:
        it = iter(segments[1:])
        for page_num, page_text in zip(it, it):
            page_texts.append((int(page_num), page_text.strip()))
    else:
        page_texts.append((None, text.strip()))

    chunks: list[Chunk] = []
    for page_num, page_text in page_texts:
        words = page_text.split()
        if not words:
            continue
        step = max(1, chunk_words - overlap_words)
        for i in range(0, len(words), step):
            window = words[i : i + chunk_words]
            if not window:
                continue
            if max_chunks is not None and len(chunks) >= max_chunks:
                raise ChunkLimitError("The document exceeds the workspace's remaining chunk capacity.")
            chunks.append(
                Chunk(
                    chunk_id=f"user-{uuid.uuid4().hex[:10]}",
                    document_id=source_filename,
                    source_type=SourceType.USER_DOCUMENT,
                    text=" ".join(window),
                    page=page_num,
                    source_filename=source_filename,
                )
            )
            if i + chunk_words >= len(words):
                break
    return chunks
