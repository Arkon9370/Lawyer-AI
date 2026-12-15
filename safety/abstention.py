"""Decide whether retrieval confidence is high enough to answer, or whether
the system should abstain / ask a clarifying question instead of guessing."""
from __future__ import annotations

from core.schemas import RetrievedChunk

CLARIFYING_QUESTIONS_BY_GAP = {
    "jurisdiction": "Which state or union territory does this concern?",
    "date": "When did this happen (approximate date is fine)?",
    "document": "Could you upload the relevant document (contract, notice, order, etc.)?",
}


def retrieval_confidence(results: list[RetrievedChunk]) -> float:
    """Heuristic retrieval score, used to decide whether to show an answer."""
    if not results:
        return 0.0
    top = results[0]
    # Reranker scores order candidates. Their scale is model-specific and cannot
    # independently establish that a candidate is relevant enough to answer.
    return max(top.lexical_overlap, max(0.0, min(top.dense_score, 1.0)))


def should_abstain(confidence: float, min_confidence: float) -> bool:
    return confidence < min_confidence


ABSTENTION_MESSAGE = (
    "I couldn't find a sufficiently relevant passage in the available sources. "
    "Try adding the name of the law, a provision number, or a phrase from the document."
)
