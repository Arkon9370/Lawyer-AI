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
    """Simple, inspectable confidence signal: top rerank score if present,
    else top fused score, normalized to [0, 1]-ish range. This is
    intentionally simple and should be replaced/tuned once real eval data
    (evaluation/retrieval.py) shows what threshold actually predicts
    groundedness for this corpus."""
    if not results:
        return 0.0
    top = results[0]
    if top.rerank_score is not None:
        # cross-encoder scores are unbounded logits; squash for a rough signal
        import math

        return 1 / (1 + math.exp(-top.rerank_score))
    return min(top.fused_score * 10, 1.0)


def should_abstain(confidence: float, min_confidence: float) -> bool:
    return confidence < min_confidence


ABSTENTION_MESSAGE = (
    "I could not find a sufficiently reliable source in the current legal "
    "knowledge base to answer this with confidence. Rather than guess, I'd "
    "rather flag that directly -- could you provide more detail, or would "
    "you like me to note this as something to verify with a lawyer or the "
    "official source directly?"
)
