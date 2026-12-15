"""Post-generation citation validation.

Extracts act/section-style citations the model claims in its answer, then
checks each against the actual retrieved+indexed chunks. Anything not found
is flagged as UNVERIFIED so the caller can strip it, ask the model to
regenerate, or surface a warning -- never presented silently as fact.
"""
from __future__ import annotations

import re

from core.schemas import Chunk, Citation, SourceType
from legal.references import document_key, provision_keys

# Matches patterns like "Section 420", "Section 318(1)", "Article 21"
CITATION_RE = re.compile(
    r"\b(Section|Article)\s+(\d+[A-Za-z]{0,3})\b"
    r"((?:\(\w+\)|[ \t]+\((?:\d+[a-z]*|[a-z]|[ivxlcdm]+)\))*)",
    re.IGNORECASE,
)


def extract_claimed_citations(answer_text: str) -> list[tuple[str, str]]:
    """Returns list of (kind, number) e.g. [("Section", "420")]."""
    return [(m.group(1), m.group(2) + "".join(m.group(3).split())) for m in CITATION_RE.finditer(answer_text)]


def _supports_locator(chunk: Chunk, parts: list[str]) -> bool:
    if not parts:
        return True
    if chunk.subsection or chunk.clause:
        metadata = [v.strip("()").casefold() for v in (chunk.subsection, chunk.clause) if v]
        return metadata[:len(parts)] == parts
    # Whole-section PDFs commonly put the first subsection after the heading's em dash.
    # Match structural markers, so a passing reference to another subsection cannot verify it.
    if not parts[0].isdigit() or len(parts) > 2:
        return False
    markers = list(re.finditer(r"(?:^|—)[ \t]*\((\d+)\)[ \t]*", chunk.text, re.MULTILINE))
    for index, marker in enumerate(markers):
        if marker[1] == parts[0]:
            if len(parts) == 1:
                return True
            end = markers[index + 1].start() if index + 1 < len(markers) else len(chunk.text)
            body = chunk.text[marker.end():end]
            return bool(re.search(rf"(?:^|—)[ \t]*\({re.escape(parts[1])}\)", body, re.MULTILINE | re.I))
    return False


def validate_citations(
    answer_text: str, retrieved_chunks: list[Chunk]
) -> list[Citation]:
    """For each citation claimed in the answer, check whether a retrieved
    legal chunk actually contains that section/article number. Only
    LEGAL-source-type chunks count as authoritative backing."""
    claimed = extract_claimed_citations(answer_text)
    legal_chunks = [c for c in retrieved_chunks if c.source_type == SourceType.LEGAL]

    citations: list[Citation] = []
    for kind, locator in claimed:
        number, _, suffix = locator.partition("(")
        parts = re.findall(r"\w+", suffix.casefold())
        number = number.lstrip("0").upper() or "0"
        scoped = {act for act, section in provision_keys(answer_text) if section == number}
        matches = [
            c for c in legal_chunks if c.section and c.section.upper() == number
            and c.provision_kind.casefold() == kind.casefold()
            and (not scoped or scoped == {document_key(c)})
            and _supports_locator(c, parts)
        ]
        match = matches[0] if len(matches) == 1 else None
        if match:
            citations.append(
                Citation(
                    label=f"{kind} {locator}",
                    document_id=match.document_id,
                    source_type=SourceType.LEGAL,
                    source_url=match.source_url,
                    page=match.page,
                    verified=True,
                )
            )
        else:
            citations.append(
                Citation(
                    label=f"{kind} {locator}",
                    document_id="UNVERIFIED",
                    source_type=SourceType.LEGAL,
                    verified=False,
                )
            )
    return citations


def has_unverified_citations(citations: list[Citation]) -> bool:
    return any(not c.verified for c in citations)
