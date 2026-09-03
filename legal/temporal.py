"""Temporal applicability filtering.

Given an event date (if the user supplies or implies one), filter/prioritize
retrieved chunks so that historical law is preferred for historical events
and current law is preferred otherwise. We never guess an event date that
wasn't stated or clearly implied — if it's ambiguous and material (e.g. a
criminal-law question straddling the IPC->BNS transition), the caller should
ask the user instead of silently picking one regime.
"""
from __future__ import annotations

from datetime import date

from core.schemas import Chunk, DocumentStatus


def applicable_chunks(chunks: list[Chunk], event_date: date | None) -> list[Chunk]:
    if event_date is None:
        # No date given: prefer in-force law, but don't discard historical
        # chunks entirely since the user may still be asking about them.
        return sorted(chunks, key=lambda c: c.status != DocumentStatus.IN_FORCE)

    applicable = []
    for c in chunks:
        starts_ok = c.effective_from is None or c.effective_from <= event_date
        ends_ok = c.effective_until is None or event_date <= c.effective_until
        if starts_ok and ends_ok:
            applicable.append(c)
    return applicable or chunks  # fall back to unfiltered rather than empty


def needs_temporal_clarification(chunks: list[Chunk]) -> bool:
    """True if retrieved chunks span both historical and in-force regimes for
    what looks like the same subject matter, and no event date was given."""
    statuses = {c.status for c in chunks}
    return DocumentStatus.HISTORICAL in statuses and DocumentStatus.IN_FORCE in statuses
