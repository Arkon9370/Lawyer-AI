"""Lightweight query router.

Uses cheap heuristics first (fast, transparent, debuggable); this is the
seam where you'd later swap in a small trained classifier if heuristics
prove insufficient on real traffic -- but don't add that complexity before
the heuristic version is shown to be inadequate on real queries.
"""
from __future__ import annotations

import re

from core.schemas import QueryCategory

_PATTERNS: list[tuple[QueryCategory, re.Pattern]] = [
    (QueryCategory.DOCUMENT_COMPARISON, re.compile(r"\bcompare\b.*\b(document|contract|version)s?\b", re.I)),
    (QueryCategory.LAW_COMPARISON, re.compile(r"\b(?:compare|difference between)\b.*\b(act|law|section|article)s?\b", re.I)),
    (QueryCategory.SUMMARIZATION, re.compile(r"\bsummar(ize|y)\b", re.I)),
    (QueryCategory.DOCUMENT_QA, re.compile(r"\b(my|this|the uploaded)\s+(contract|document|notice|agreement|letter)\b", re.I)),
    (QueryCategory.LEGAL_FACT, re.compile(r"\bwhat is\b.*\b(section|article)\b", re.I)),
    (QueryCategory.CASE_ANALYSIS, re.compile(r"\b(my situation|should i|what should|which laws? (may|might|could) apply)\b", re.I)),
]


def classify_query(query: str, has_user_documents: bool) -> QueryCategory:
    for category, pattern in _PATTERNS:
        if pattern.search(query):
            return category
    if has_user_documents and re.search(r"\b(my|our)\b", query, re.I):
        return QueryCategory.DOCUMENT_QA
    if re.search(r"\bwhat is\b|\bexplain\b|\bdefine\b", query, re.I):
        return QueryCategory.LEGAL_FACT
    return QueryCategory.LEGAL_RESEARCH
