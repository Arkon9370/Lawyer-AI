"""Compact, inspectable excerpts and checks for generated legal answers."""
from __future__ import annotations

import re

from core.schemas import Chunk, SourceType
from rag.hybrid import _tokenize, clauses, split_heading

SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z[(])|\n\s*\n")
NUMBERED_HEADING = re.compile(r"^\s*\[?\d+[A-Z]*\.\s*[^—]{1,250}—\s*")
LEADING_PROVISION_NUMBER = re.compile(r"^\s*\[?\d+[A-Z]*\.\s*")
SUBSECTION = re.compile(r"\b(?:section|article)\s+\d+[A-Z]*\s*\(\s*(\d+)\s*\)", re.I)
DURATION = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty[- ]four|thirty|sixty|ninety)\s+"
    r"(?:(?:calendar|business|working)\s+)?(hours?|days?|months?|years?)\b", re.I,
)
NUMBERS = dict(zip(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve",
     "twenty-four", "twenty four", "thirty", "sixty", "ninety"),
    (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 24, 30, 60, 90),
))
MONEY = re.compile(
    r"(?:₹|\brs\.?|\binr|\$|\busd|\b(?:indian )?rupees?)\s*(\d[\d,]*(?:\.\d+)?)"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees?|dollars?)\b", re.I,
)


def duration_set(text: str) -> set[tuple[int, str]]:
    return {
        (int(number) if number.isdecimal() else NUMBERS[number.lower()], unit.lower().rstrip("s"))
        for number, unit in DURATION.findall(" ".join(text.split()))
    }


def money_set(text: str) -> set[tuple[str, str]]:
    amounts = set()
    for match in MONEY.finditer(text):
        number = match[1] or match[2]
        currency = "USD" if re.search(r"\$|\busd\b|\bdollars?\b", match[0], re.I) else "INR"
        amounts.add((currency, number.replace(",", "")))
    return amounts


def source_label(chunk: Chunk) -> str:
    title = chunk.title or chunk.source_filename or chunk.document_id
    if chunk.section:
        title += f", {chunk.provision_kind.title()} {chunk.section}"
    if chunk.source_type == SourceType.LEGAL and chunk.status.value in {"historical", "repealed", "unknown"}:
        state = "status needs verification" if chunk.status.value == "unknown" else chunk.status.value
        title += f" ({state})"
    return title


def excerpt(chunk: Chunk, query: str, *, words: int, passage: str = "") -> str:
    """The part of a chunk that answers the question. For uploads, `passage` is the clause search matched."""
    text = chunk.text
    if passage and chunk.source_type != SourceType.LEGAL and passage in (parts := clauses(text)):
        return excerpt_from(parts[parts.index(passage):], words)
    if chunk.section:
        heading = NUMBERED_HEADING.match(text)
        text = text[heading.end():] if heading else LEADING_PROVISION_NUMBER.sub("", text, count=1)
    if (sub := SUBSECTION.search(query)) and chunk.section:
        # Start at a printed subsection marker when the question names one.
        marker = re.search(rf"(?m)(?:^\s*|^\W{{0,3}})\({sub[1]}\)\s+", text)
        if marker:
            following = re.search(r"(?m)^\s*\(\d+\)\s+", text[marker.end():])
            end = marker.end() + following.start() if following else len(text)
            text = text[marker.start():end]
    sentences = [" ".join(part.split()) for part in SENTENCE.split(text) if part.strip()]
    if not sentences:
        return ""
    terms = set(_tokenize(query))
    if chunk.section:
        # Every sentence of the theft section mentions theft. The other words say what is being asked.
        terms -= set(_tokenize(split_heading(chunk)[0]))
    candidates = [len(terms.intersection(_tokenize(part))) for part in sentences]
    start = max(range(len(sentences)), key=candidates.__getitem__)
    if chunk.section and start:
        opening = " ".join(sentences[0].split()[:words // 3])
        if sum(len(part.split()) for part in sentences[:start + 1]) <= words:
            start = 0
        else:
            rest = excerpt_from(sentences[start:], words - len(opening.split()))
            return f"{opening} […] {rest}"
    return excerpt_from(sentences[start:], words)


def excerpt_from(sentences: list[str], words: int) -> str:
    passage = []
    count = 0
    for part in sentences:
        part_words = part.split()
        if count + len(part_words) > words:
            if not passage:
                passage.append(" ".join(part_words[:words]).rstrip(",;:") + " …")
            break
        passage.append(part)
        count += len(part_words)
    return " ".join(passage)


def excerpt_answer(query: str, sources: list[Chunk], passages: dict[str, str] | None = None) -> str:
    primary, *others = sources
    passages = passages or {}
    passage = excerpt(primary, query, words=135, passage=passages.get(primary.chunk_id, ""))
    if (primary.source or "").startswith("Reviewed summary"):
        passage = "Summary of the provision. " + passage
    else:
        passage = "> " + passage
    text = [f"**{source_label(primary)}**\n\n{passage}"]
    if others:
        text.append("**Related passages**")
        text.extend(f"- **{source_label(chunk)}** · {excerpt(chunk, query, words=50, passage=passages.get(chunk.chunk_id, ''))}" for chunk in others[:2])
    return "\n\n".join(text)
