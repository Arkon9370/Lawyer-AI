"""Loads structured legal documents (JSON records matching the schema in
docs/legal_data_model) into Chunk objects for indexing.

IMPORTANT: data/legal/sample_corpus.json ships with placeholder text and is
NOT authoritative. Before production use, replace it with verified records
sourced from India Code / official Gazette / official court sites, following
the same schema. This loader does not fabricate or "fill in" legal text.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from core.schemas import Chunk, DocumentStatus, SourceType


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def load_legal_corpus(path: str | Path) -> list[Chunk]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        records = json.load(f)

    chunks: list[Chunk] = []
    for rec in records:
        chunks.append(
            Chunk(
                chunk_id="::".join(
                    [rec["document_id"], str(rec.get("section") or "full")]
                    + [str(rec[key]) for key in ("subsection", "clause") if rec.get(key)]
                ),
                document_id=rec["document_id"],
                source_type=SourceType.LEGAL,
                text=rec["text"],
                chapter=rec.get("chapter"),
                section=rec.get("section"),
                provision_kind=rec.get(
                    "provision_kind",
                    "article" if rec["document_id"].upper().split("_")[0] in {"CONST", "CONSTITUTION"} else "section",
                ),
                subsection=rec.get("subsection"),
                clause=rec.get("clause"),
                page=rec.get("page"),
                status=DocumentStatus(rec.get("status", "unknown")),
                effective_from=_parse_date(rec.get("effective_from")),
                effective_until=_parse_date(rec.get("effective_until")),
                jurisdiction=rec.get("jurisdiction", "India"),
                source_url=rec.get("source_url"),
                title=rec.get("title"),
                source=rec.get("source"),
                last_verified=_parse_date(rec.get("last_verified")),
            )
        )
    return chunks


def citation_label(chunk: Chunk, title_lookup: dict[str, str] | None = None) -> str:
    """Build a human-readable citation label from a legal Chunk."""
    title = (title_lookup or {}).get(chunk.document_id, chunk.document_id)
    parts = [title]
    if chunk.section:
        parts.append(f"{chunk.provision_kind.title()} {chunk.section}")
    if chunk.subsection:
        parts.append(f"({chunk.subsection})")
    return ", ".join(parts)
