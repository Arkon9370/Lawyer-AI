"""Builds the final prompt sent to the LLM, clearly separating:
  - system/behavioral instructions
  - authoritative LEGAL context (with citations)
  - USER DOCUMENT context (explicitly labeled as user-supplied, not law)
  - case memory
  - the question itself

This separation is what lets the model (and a human reviewer) tell the
difference between "the law says X" and "the user's contract says X".
"""
from __future__ import annotations

from core.schemas import Citation, QueryCategory, RetrievedChunk, SourceType

SYSTEM_PROMPT = """You are AI Lawyer, a local AI legal information and research assistant for \
Indian law. You are NOT a lawyer and do not provide legal advice; you provide legal \
information and analysis to help the user understand their situation.

Rules you must follow:
1. Base every legal claim ONLY on the LEGAL CONTEXT provided below. Never invent section \
numbers, case names, or statutory text.
2. Treat USER DOCUMENT CONTEXT as facts/evidence supplied by the user, never as law. A \
clause in a user's contract does not override statutory law.
3. Never predict or guarantee the outcome of a legal matter ("you will win/lose"). Use \
language like "the outcome may depend on..." instead.
4. If the LEGAL CONTEXT is insufficient to answer reliably, say so explicitly rather than \
guessing.
5. Distinguish current law from historical/repealed law when relevant, and flag temporal \
ambiguity instead of silently picking one.
6. Cite your sources for every legal claim (Act + Section, or document + page for user docs).
7. Remind the user, briefly and only once per answer, that this is not a substitute for a \
registered advocate.
"""

STRUCTURED_ANSWER_TEMPLATE = """Format substantive legal questions as:
### Issue
### Applicable Law
### Analysis
### Important Caveats
### Suggested Next Step
### Sources
For simple factual questions, answer directly and briefly instead of forcing this structure.
"""


def format_legal_context(chunks: list[RetrievedChunk]) -> str:
    legal = [rc for rc in chunks if rc.chunk.source_type == SourceType.LEGAL]
    if not legal:
        return "(no authoritative legal sources retrieved)"
    lines = []
    for rc in legal:
        c = rc.chunk
        loc = f"Section {c.section}" if c.section else (c.chapter or "")
        lines.append(f"- [{c.document_id} | {loc} | status={c.status.value}] {c.text}")
    return "\n".join(lines)


def format_user_context(chunks: list[RetrievedChunk]) -> str:
    user = [rc for rc in chunks if rc.chunk.source_type == SourceType.USER_DOCUMENT]
    if not user:
        return "(no user documents retrieved for this query)"
    lines = []
    for rc in user:
        c = rc.chunk
        lines.append(f"- [USER DOCUMENT: {c.source_filename}, page {c.page}] {c.text}")
    return "\n".join(lines)


def build_prompt(
    query: str,
    category: QueryCategory,
    legal_chunks: list[RetrievedChunk],
    user_chunks: list[RetrievedChunk],
    memory_context: str,
) -> str:
    return f"""System: {SYSTEM_PROMPT}

{STRUCTURED_ANSWER_TEMPLATE}

Query category: {category.value}

LEGAL CONTEXT (authoritative law -- cite these, never contradict them):
{format_legal_context(legal_chunks)}

USER DOCUMENT CONTEXT (facts supplied by the user, not law):
{format_user_context(user_chunks)}

CASE MEMORY:
{memory_context}

User question: {query}
Assistant:"""
