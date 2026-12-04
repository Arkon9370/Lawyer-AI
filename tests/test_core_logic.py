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
from core.schemas import CaseState, Chunk, RetrievedChunk, SourceType
from safety.citation_checker import validate_citations, extract_claimed_citations
from core.router import classify_query
from core.source_answer import excerpt, money_set
from legal.references import exact_provisions, unsupported_act
from legal.research import reviewed_answer
from safety.abstention import retrieval_confidence
from rag.hybrid import legal_query_terms, supports_legal_query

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


def test_citations_verify_the_act_and_the_provision_kind():
    chunks = load_legal_corpus(CORPUS_PATH)
    assert not validate_citations("IPC Section 318", chunks)[0].verified
    assert not validate_citations("Article 318", chunks)[0].verified
    section = next(c for c in chunks if c.section == "318")
    evidence = [section.model_copy(update={"subsection": "4", "clause": "a"})]
    assert validate_citations("Section 318(4) of BNS", evidence)[0].verified
    assert validate_citations("Section 318(4)(a) of BNS", evidence)[0].verified
    bad = validate_citations("Section 318(999) of BNS", evidence)[0]
    assert not bad.verified and bad.label == "Section 318(999)"
    assert not validate_citations("Section 318(4)(b) of BNS", evidence)[0].verified
    assert not validate_citations("Section 318(4) of BNS", [section])[0].verified


def test_numbered_references_resolve_without_swapping_statutes():
    chunks = load_legal_corpus(CORPUS_PATH)
    assert unsupported_act("Can Section 7 of the Right to Information Act, 2005 help?")
    assert unsupported_act("Section 35 of the Consumer Protection Act, 1986")
    assert not unsupported_act("Section 35 of the Consumer Protection Act, 2019")
    assert exact_provisions(chunks, "Section 318(4) of BNS", None)[0].chunk.section == "318"
    assert exact_provisions(chunks, "Article 21", None)[0].chunk.provision_kind == "article"


def test_reranker_does_not_make_weak_retrieval_confident():
    chunk = load_legal_corpus(CORPUS_PATH)[0]
    result = RetrievedChunk(chunk=chunk, rerank_score=9, lexical_overlap=0.15, dense_score=0.2)
    assert retrieval_confidence([result]) == 0.2


def test_incidental_legal_vocabulary_does_not_support_a_driving_answer():
    query = legal_query_terms("What is the law for drinking and driving in India?")
    property_right = Chunk(
        chunk_id="CONSTITUTION::300A", document_id="CONSTITUTION", source_type=SourceType.LEGAL,
        title="Constitution of India", text="Property cannot be taken without authority of law.",
    )
    drunk_driving = Chunk(
        chunk_id="MVA::185", document_id="MVA", source_type=SourceType.LEGAL,
        text="Drinking and driving is an offence.",
    )
    assert not supports_legal_query(query, RetrievedChunk(chunk=property_right, dense_score=0.48))
    assert supports_legal_query(query, RetrievedChunk(chunk=drunk_driving, dense_score=0.0))
    scattered_mentions = drunk_driving.model_copy(update={
        "text": "Drinking water is available. " + "public premises " * 25 + "Driving is permitted on the grounds.",
    })
    assert not supports_legal_query(query, RetrievedChunk(chunk=scattered_mentions, dense_score=0.61))


def test_reviewed_cheating_answers_require_the_correct_official_statutes():
    chunks = [
        chunk.model_copy(update={
            "source_url": "https://www.indiacode.nic.in/official.pdf",
            "source": "official.pdf",
        })
        for chunk in load_legal_corpus(CORPUS_PATH) if chunk.section in {"318", "420"}
    ]
    case = "I paid a seller and my goods did not arrive. Is every failed delivery cheating under BNS Section 318?"
    answer, sources = reviewed_answer(case, chunks, None)
    assert "does not automatically" in answer and "intending from the start" in answer
    assert [source.section for source in sources] == ["318"]

    comparison = "Compare BNS Section 318(4) and IPC Section 420 on the maximum punishment."
    answer, sources = reviewed_answer(comparison, chunks, None)
    assert "Both provisions carry up to seven years" in answer
    assert [source.section for source in sources] == ["318", "420"]
    assert reviewed_answer(comparison, sources[:1], None) is None
    assert money_set("₹10,000") == money_set("10,000 rupees") == {("INR", "10000")}
    assert money_set("$10,000") == {("USD", "10000")}


def test_excerpt_retains_provision_text_after_wrapped_heading():
    chunk = Chunk(
        chunk_id="BSA::22", document_id="BSA", section="22", source_type=SourceType.LEGAL,
        text="22. Confession caused by inducement, threat, coercion or promise, when irrelevant in criminal\n"
        "proceeding.—A confession made by an accused person is irrelevant in a criminal proceeding.",
    )
    assert excerpt(chunk, "What does BSA Section 22 say?", words=20).startswith("A confession")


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
