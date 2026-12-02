"""Resolve explicit references to a named Act and numbered provision."""
from __future__ import annotations

import re

from core.schemas import Chunk, DocumentStatus, RetrievedChunk

ALIASES = {
    "bns": "BNS", "bharatiya nyaya sanhita": "BNS",
    "bnss": "BNSS", "bharatiya nagarik suraksha sanhita": "BNSS",
    "bsa": "BSA", "bharatiya sakshya adhiniyam": "BSA",
    "ipc": "IPC", "indian penal code": "IPC",
    "crpc": "CRPC", "code of criminal procedure": "CRPC",
    "iea": "IEA", "indian evidence act": "IEA",
    "indian contract act": "ICA", "consumer protection act": "CPA",
    "constitution of india": "CONSTITUTION", "constitution": "CONSTITUTION",
}
ACT = "|".join(re.escape(alias) for alias in sorted(ALIASES, key=len, reverse=True))
LOCATOR = r"(?:sections?|sec\.?|articles?|art\.?|s\.|§)"
NUMBER = r"(?P<number>0*\d{1,4}[a-z]{0,3})\b"
BEFORE = re.compile(
    rf"\b(?P<act>{ACT})\b(?:,?\s+(?:18|19|20)\d{{2}})?[\s,]+(?P<locator>{LOCATOR}\s*)?{NUMBER}", re.I,
)
AFTER = re.compile(
    rf"(?P<locator>{LOCATOR})\s*{NUMBER}\s+(?:(?:of|under|in)\s+(?:the\s+)?)?(?P<act>{ACT})\b", re.I,
)
TITLE = re.compile(rf"^\s*(?:the\s+)?(?P<act>{ACT})\b", re.I)


def exact_provisions(
    chunks: list[Chunk], query: str, statuses: frozenset[DocumentStatus] | None,
) -> list[RetrievedChunk] | None:
    wanted = set()
    for pattern in (BEFORE, AFTER):
        for match in pattern.finditer(query):
            number = match["number"].upper().lstrip("0") or "0"
            if not match["locator"] and number.isdecimal() and 1800 <= int(number) < 2100:
                continue  # A standalone Act year is not a provision number.
            wanted.add((ALIASES[match["act"].casefold()], number))
    if not wanted:
        return None

    matches = []
    for chunk in chunks:
        # The shipped demo uses a longer legacy document ID.
        document = chunk.document_id.upper().split("_")[0]
        if document == "CONST":
            document = "CONSTITUTION"
        if document not in ALIASES.values() and chunk.title:
            title = TITLE.match(chunk.title)
            if title:
                document = ALIASES[title["act"].casefold()]
        number = (chunk.section or "").upper()
        if (document, number) in wanted and (statuses is None or chunk.status in statuses):
            matches.append(RetrievedChunk(chunk=chunk, lexical_overlap=1.0, fused_score=1.0))
    return matches
