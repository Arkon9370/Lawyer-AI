"""Real, runnable tests for the parts of the pipeline that don't require
GPU/model downloads: temporal reasoning, citation validation, query
routing, and hierarchical memory persistence.

Retrieval fusion (rag/hybrid.py) is exercised in test_hybrid_retrieval.py
with a stub embedder since sentence-transformers requires a model download.
"""
from datetime import date
from pathlib import Path

from legal.corpus import load_legal_corpus
from legal.temporal import applicable_chunks, needs_temporal_clarification
from memory.case_memory import ConversationMemory
from core.schemas import CaseState
from safety.citation_checker import validate_citations, extract_claimed_citations
from core.router import classify_query

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "legal" / "sample_corpus.json"


def test_temporal_filtering_separates_regimes():
    chunks = load_legal_corpus(CORPUS_PATH)
    pre = applicable_chunks(chunks, date(2023, 5, 1))
    assert any(c.document_id == "IPC_1860" for c in pre)
    assert not any(c.document_id == "BNS_2023_S318" for c in pre)

    post = applicable_chunks(chunks, date(2024, 8, 1))
    assert any(c.document_id == "BNS_2023_S318" for c in post)
    assert not any(c.document_id == "IPC_1860" for c in post)

    assert needs_temporal_clarification(chunks) is True


def test_citation_validation_flags_fabricated_sections():
    chunks = load_legal_corpus(CORPUS_PATH)
    text = "Under Section 318 of the BNS and Section 999 (fabricated)..."
    claims = extract_claimed_citations(text)
    assert ("Section", "318") in claims and ("Section", "999") in claims

    citations = validate_citations(text, chunks)
    verified = {c.label: c.verified for c in citations}
    assert verified["Section 318"] is True
    assert verified["Section 999"] is False


def test_query_router():
    assert classify_query("What is Section 318 BNS?", has_user_documents=False).value == "LEGAL_FACT"
    assert (
        classify_query("What does my contract say about termination?", has_user_documents=True).value
        == "DOCUMENT_QA"
    )


def test_conversation_memory_roundtrip(tmp_path):
    mem = ConversationMemory(session_id="s1", storage_dir=tmp_path, recent_turns=2, summary_interval=2)
    mem.add_turn("Hi", "Hello, how can I help?")
    mem.add_turn("My landlord won't return my deposit", "Let's look into that.")
    assert mem.needs_summary_update() is True

    def fake_summarize(transcript, state: CaseState) -> CaseState:
        state.rolling_summary = "User has a rental deposit dispute."
        state.matter_type = "rental_dispute"
        return state

    mem.update_summary(fake_summarize)
    assert mem.state.rolling_summary == "User has a rental deposit dispute."

    reloaded = ConversationMemory(session_id="s1", storage_dir=tmp_path)
    assert reloaded.state.matter_type == "rental_dispute"


def test_session_isolation(tmp_path):
    a = ConversationMemory(session_id="A", storage_dir=tmp_path)
    b = ConversationMemory(session_id="B", storage_dir=tmp_path)
    a.state.known_facts.append("A-only fact")
    a.save()
    assert "A-only fact" not in b.state.known_facts
