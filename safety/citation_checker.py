"""Post-generation citation validation.

Extracts act/section-style citations the model claims in its answer, then
checks each against the actual retrieved+indexed chunks. Anything not found
is flagged as UNVERIFIED so the caller can strip it, ask the model to
regenerate, or surface a warning -- never presented silently as fact.
"""
from __future__ import annotations

import re

from core.schemas import Chunk, Citation, SourceType

# Matches patterns like "Section 420", "Section 318(1)", "Article 21"
CITATION_RE = re.compile(r"\b(Section|Article)\s+(\d+[A-Za-z]?)(\((\w+)\))?", re.IGNORECASE)


def extract_claimed_citations(answer_text: str) -> list[tuple[str, str]]:
    """Returns list of (kind, number) e.g. [("Section", "420")]."""
    return [(m.group(1), m.group(2)) for m in CITATION_RE.finditer(answer_text)]


def validate_citations(
    answer_text: str, retrieved_chunks: list[Chunk]
) -> list[Citation]:
    """For each citation claimed in the answer, check whether a retrieved
    legal chunk actually contains that section/article number. Only
    LEGAL-source-type chunks count as authoritative backing."""
    claimed = extract_claimed_citations(answer_text)
    legal_chunks = [c for c in retrieved_chunks if c.source_type == SourceType.LEGAL]

    citations: list[Citation] = []
    for kind, number in claimed:
        match = next(
            (c for c in legal_chunks if c.section and c.section.lower() == number.lower()),
            None,
        )
        if match:
            citations.append(
                Citation(
                    label=f"{kind} {number}",
                    document_id=match.document_id,
                    source_type=SourceType.LEGAL,
                    source_url=match.source_url,
                    verified=True,
                )
            )
        else:
            citations.append(
                Citation(
                    label=f"{kind} {number}",
                    document_id="UNVERIFIED",
                    source_type=SourceType.LEGAL,
                    verified=False,
                )
            )
    return citations


def has_unverified_citations(citations: list[Citation]) -> bool:
    return any(not c.verified for c in citations)
