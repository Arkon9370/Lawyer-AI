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
    "motor vehicles act": "MVA", "mva": "MVA",
    "right of children to free and compulsory education act": "RTE", "rte act": "RTE",
    "income-tax act": "ITA", "income tax act": "ITA",
    "pcpndt act": "PCPNDT", "pcpndt": "PCPNDT",
    "industrial relations code": "IR",
    "rights of persons with disabilities act": "RPWD", "rpwd act": "RPWD",
    "air (prevention and control of pollution) act": "AIR", "air act": "AIR",
    "solid waste management rules": "SWM",
}
ACT = "|".join(re.escape(alias) for alias in sorted(ALIASES, key=len, reverse=True))
LOCATOR = r"(?:sections?|sec\.?|articles?|art\.?|rules?|s\.|§)"
NUMBER = r"(?P<number>0*\d{1,4}[a-z]{0,3})\b"
SUBSECTION = r"(?:\s*\((?P<subsection>\w+)\)(?:\s*\([\w]+\))*)?"
BEFORE = re.compile(
    rf"\b(?P<act>{ACT})\b(?:,?\s+(?:18|19|20)\d{{2}})?[\s,]+(?P<locator>{LOCATOR}\s*)?{NUMBER}{SUBSECTION}", re.I,
)
AFTER = re.compile(
    rf"(?P<locator>{LOCATOR})\s*{NUMBER}{SUBSECTION}\s+(?:(?:of|under|in)\s+(?:the\s+)?)?(?P<act>{ACT})\b", re.I,
)
ARTICLE = re.compile(rf"\b(?:article|art\.)\s+{NUMBER}", re.I)
TITLE = re.compile(rf"^\s*(?:the\s+)?(?P<act>{ACT})\b", re.I)
NUMBERED_ACT = re.compile(
    rf"\b{LOCATOR}\s*{NUMBER}(?:\([\w]+\))*\s+(?:of|under|in)\s+(?:the\s+)?"
    r"(?P<title>[\w][\w &()\-]{2,80}?\bAct)\b(?:,?\s*(?P<year>(?:18|19|20)\d{2}))?",
    re.I,
)
INDEXED_ACT_YEARS = {"ICA": "1872", "IEA": "1872", "CPA": "2019", "MVA": "1988", "RTE": "2009", "ITA": "2025"}


def provision_keys(query: str) -> set[tuple[str, str]]:
    wanted = set()
    for pattern in (BEFORE, AFTER):
        for match in pattern.finditer(query):
            number = match["number"].upper().lstrip("0") or "0"
            if not match["locator"] and number.isdecimal() and 1800 <= int(number) < 2100:
                continue  # A standalone Act year is not a provision number.
            wanted.add((ALIASES[match["act"].casefold()], number))
    if not wanted:
        wanted.update(("CONSTITUTION", m["number"].upper().lstrip("0") or "0") for m in ARTICLE.finditer(query))
    return wanted


def document_key(chunk: Chunk) -> str:
    document = chunk.document_id.upper().split("_")[0]
    if document == "CONST":
        return "CONSTITUTION"
    if document not in ALIASES.values() and chunk.title:
        title = TITLE.match(chunk.title)
        if title:
            return ALIASES[title["act"].casefold()]
    return document


def unsupported_act(query: str) -> str | None:
    for match in NUMBERED_ACT.finditer(query):
        title = match["title"].strip()
        key = ALIASES.get(title.casefold())
        indexed_year = INDEXED_ACT_YEARS.get(key)
        if not key or (indexed_year and match["year"] and match["year"] != indexed_year):
            return f"{title}, {match['year']}" if match["year"] else title
    return None


def exact_provisions(
    chunks: list[Chunk], query: str, statuses: frozenset[DocumentStatus] | None,
) -> list[RetrievedChunk] | None:
    wanted = provision_keys(query)
    if not wanted:
        return None
    subsections = {
        (ALIASES[match["act"].casefold()], match["number"].upper().lstrip("0") or "0", match["subsection"].casefold())
        for pattern in (BEFORE, AFTER) for match in pattern.finditer(query) if match["subsection"]
    }
    scoped = {(act, number) for act, number, _ in subsections}
    matches = []
    for chunk in chunks:
        number = (chunk.section or "").upper()
        key = (document_key(chunk), number)
        if chunk.subsection and key in scoped and (*key, chunk.subsection.casefold()) not in subsections:
            continue
        if key in wanted and (statuses is None or chunk.status in statuses):
            matches.append(RetrievedChunk(chunk=chunk, lexical_overlap=1.0, fused_score=1.0))
    return matches
