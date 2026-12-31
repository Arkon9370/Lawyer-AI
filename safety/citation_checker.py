"""Post-generation citation validation.

Extracts act/section-style citations the model claims in its answer, then
checks each against the actual retrieved+indexed chunks. Anything not found
is flagged as UNVERIFIED so the caller can strip it, ask the model to
regenerate, or surface a warning -- never presented silently as fact.
"""
from __future__ import annotations

import re

from core.schemas import Chunk, Citation, SourceType
from core.source_answer import duration_set, money_set
from legal.references import document_key, provision_keys
from rag.hybrid import _tokenize

MARKER = re.compile(r"\s*\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'])|\n+")
TRAILING_MARKER = re.compile(r"([.!?])((?:\s*\[\d{1,2}(?:\s*,\s*\d{1,2})*\])+)(?=\s|$)")
MIN_SUPPORT, MIN_SENTENCE_SUPPORT = 0.5, 0.25

# Matches patterns like "Section 420", "Section 318(1)", "Article 21"
CITATION_RE = re.compile(
    r"\b(Section|Article)\s+(\d+[A-Za-z]{0,3})\b"
    r"((?:\(\w+\)|[ \t]+\((?:\d+[a-z]*|[a-z]|[ivxlcdm]+)\))*)",
    re.IGNORECASE,
)


def passage_name(chunk: Chunk) -> str:
    if chunk.source_type != SourceType.LEGAL or not chunk.section:
        return chunk.source_filename or chunk.title or chunk.document_id
    return f"{chunk.title or chunk.document_id}, {chunk.provision_kind.title()} {chunk.section}"


def resolve_markers(answer: str, passages: list[Chunk]) -> tuple[str, bool]:
    """Turn passage numbers such as [1] into the provision they stand for.
    The second value is False when the draft cites a passage it was never given."""
    valid = True

    def name(match: re.Match) -> str:
        nonlocal valid
        numbers = [int(number) for number in match[1].split(",")]
        if any(not 1 <= number <= len(passages) for number in numbers):
            valid = False
            return match[0]
        return f" ({'; '.join(dict.fromkeys(passage_name(passages[number - 1]) for number in numbers))})"

    return MARKER.sub(name, answer), valid


def cited_passages(answer: str, passages: list[Chunk]) -> list[Chunk]:
    numbers = [int(number) for match in MARKER.finditer(answer) for number in match[1].split(",")]
    return [passages[number - 1] for number in dict.fromkeys(numbers) if 1 <= number <= len(passages)]


def _claims(answer: str, passages: list[Chunk]) -> list[tuple[str, list[Chunk]]]:
    """Each sentence with the passages it cites, or every passage when it cites none."""
    answer = TRAILING_MARKER.sub(r"\2\1", answer)  # "Text. [1]" becomes "Text [1]."
    claims = []
    for sentence in SENTENCE.split(answer):
        claims.append((MARKER.sub(" ", sentence), cited_passages(sentence, passages) or passages))
    return claims


def supported_by_wording(answer: str, passages: list[Chunk], query: str = "") -> bool:
    """Whether a draft stays close to the wording of the passages it cites. This catches text
    that drifts from the sources. It cannot tell whether a sentence reverses their meaning."""
    asked = set(_tokenize(query))
    found = total = 0
    for sentence, cited in _claims(answer, passages):
        words = {word for word in _tokenize(sentence) if not word.isdecimal()}
        if not words:
            continue
        matched = max((
            len(words & (asked | set(_tokenize(f"{passage_name(passage)} {passage.text}")))) for passage in cited
        ), default=0)
        if len(words) > 2 and matched / len(words) < MIN_SENTENCE_SUPPORT:
            return False
        found, total = found + matched, total + len(words)
    return bool(total) and found / total >= MIN_SUPPORT


def figures_match_citations(answer: str, passages: list[Chunk], query: str = "") -> bool:
    """Whether every duration and amount appears in the passage cited for it."""
    for sentence, cited in _claims(answer, passages):
        evidence = " ".join([query, *(passage.text for passage in cited)])
        if not duration_set(sentence) <= duration_set(evidence) or not money_set(sentence) <= money_set(evidence):
            return False
    return True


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
