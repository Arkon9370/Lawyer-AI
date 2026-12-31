"""Decide whether retrieval confidence is high enough to answer, or whether
the system should abstain / ask a clarifying question instead of guessing."""
from __future__ import annotations

from core.schemas import RetrievedChunk, SourceType

CLARIFYING_QUESTIONS_BY_GAP = {
    "jurisdiction": "Which state or union territory does this concern?",
    "date": "When did this happen (approximate date is fine)?",
    "document": "Could you upload the relevant document (contract, notice, order, etc.)?",
}


def _match_strength(result: RetrievedChunk) -> float:
    # Reranker scores order candidates. Their scale is model-specific and cannot
    # independently establish that a candidate is relevant enough to answer.
    similarity = max(0.0, min(result.dense_score, 1.0))
    if similarity and result.chunk.source_type == SourceType.LEGAL:
        # Statutes share so much wording that matching words prove little once meaning is available.
        return similarity
    return max(result.lexical_overlap, similarity)


def retrieval_confidence(results: list[RetrievedChunk]) -> float:
    """Heuristic match strength of the best of the top three results. It decides whether
    to show an answer. It is not the probability that the answer is right."""
    return max(map(_match_strength, results[:3]), default=0.0)


def should_abstain(confidence: float, min_confidence: float) -> bool:
    return confidence < min_confidence


ABSTENTION_MESSAGE = (
    "I couldn't find a sufficiently relevant passage in the available sources. "
    "Try adding the name of the law, a provision number, or a phrase from the document."
)
