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
from safety.citation_checker import figures_match_citations, resolve_markers, supported_by_wording
from rag.hybrid import HybridIndex, hybrid_search, split_heading
from rag.vocabulary import absent_law, statutory_terms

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


def test_everyday_words_find_the_statutory_provision():
    def provision(chunk_id, text):
        return Chunk(chunk_id=chunk_id, document_id=chunk_id.split("::")[0], section=chunk_id.split("::")[1],
                     source_type=SourceType.LEGAL, text=text)

    index = HybridIndex("legal", None)
    index.add([
        provision("CONSTITUTION::300A", "300A. Persons not to be deprived of property.—No person shall be deprived of his property save by authority of law."),
        provision("FIXTURE::1", "1. Public premises.—Drinking water is available. " + "public premises " * 25 + "Driving is permitted on the grounds."),
        provision("MVA::185", "185. Driving by a drunken person.—Whoever, while driving, has alcohol in the blood commits an offence."),
        provision("BNS::303", "303. Theft.—(1) Whoever, intending to take dishonestly any movable property, moves that property, is said to commit theft and shall be punished with imprisonment."),
        provision("BNS::282", "282. Rash navigation of vessel.—Whoever navigates any vessel rashly shall be punished; punishment of theft of cargo is separate."),
    ])
    assert hybrid_search(index, "What is the law for drinking and driving in India?")[0].chunk.chunk_id == "MVA::185"
    assert hybrid_search(index, "What is the punishment for theft?")[0].chunk.chunk_id == "BNS::303"
    assert hybrid_search(index, "someone stole my phone")[0].chunk.chunk_id == "BNS::303"
    assert split_heading(index.chunks[3])[0] == "Theft"


def test_vocabulary_holds_words_only_and_names_missing_laws():
    assert "theft" in statutory_terms("my bike was stolen")
    assert statutory_terms("What is the capital of France?") == ""
    assert "Negotiable Instruments" in absent_law("my cheque bounced")
    assert absent_law("my landlord won't return my deposit")
    assert absent_law("What is the punishment for murder?") is None
    assert absent_law("harbor security deposit") is None


def test_one_page_upload_is_searchable():
    index = HybridIndex("session", None)
    index.add([Chunk(chunk_id="note::1", document_id="note.txt", source_type=SourceType.USER_DOCUMENT,
                     text="The security deposit is 90,000 rupees.")])
    (match,) = hybrid_search(index, "What does my document say about the security deposit?")
    assert match.lexical_overlap >= 0.45


def test_legal_confidence_uses_meaning_when_it_is_available():
    chunk = load_legal_corpus(CORPUS_PATH)[0]
    assert retrieval_confidence([RetrievedChunk(chunk=chunk, lexical_overlap=1.0, dense_score=0.2)]) == 0.2
    assert retrieval_confidence([RetrievedChunk(chunk=chunk, lexical_overlap=0.8)]) == 0.8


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


def _theft_passages():
    def section(number, text):
        return Chunk(chunk_id=f"BNS::{number}", document_id="BNS", title="Bharatiya Nyaya Sanhita, 2023",
                     section=number, source_type=SourceType.LEGAL, text=text)

    return [
        section("303", "303. Theft.—(1) Whoever moves movable property dishonestly is said to commit theft. "
                + "Explanation about trees and severed objects. " * 40
                + "(2) Whoever commits theft shall be punished with imprisonment which may extend to three years, or with fine."),
        section("305", "305. Theft in a dwelling house.—Whoever commits theft in a building shall be punished with "
                       "imprisonment which may extend to seven years and shall also be liable to fine."),
    ]


def test_excerpt_of_a_long_section_reaches_the_clause_that_was_asked_for():
    theft = _theft_passages()[0]
    assert "three years" in excerpt(theft, "What is the punishment for theft?", words=60)
    assert excerpt(theft, "What is theft?", words=60).startswith("(1) Whoever moves")


def test_passage_numbers_become_citations_and_unknown_numbers_fail():
    passages = _theft_passages()
    answer, valid = resolve_markers("Theft carries up to three years [1].", passages)
    assert valid and answer == "Theft carries up to three years (Bharatiya Nyaya Sanhita, 2023, Section 303)."
    (citation,) = validate_citations(answer, passages)
    assert citation.verified and citation.label == "Section 303"
    assert not resolve_markers("Theft carries life imprisonment [7].", passages)[1]


def test_a_passage_number_alone_does_not_support_a_draft():
    passages = _theft_passages()
    good = "Theft is punished with imprisonment of up to three years, or a fine. [1]"
    assert supported_by_wording(good, passages) and figures_match_citations(good, passages)
    assert not supported_by_wording("[1] [2]", passages)
    assert not supported_by_wording("The judge usually prefers mediation between angry neighbours [1].", passages)
    # Seven years comes from Section 305, so it cannot be cited to Section 303.
    assert not figures_match_citations("Theft is punished with imprisonment of up to seven years [1].", passages)
    assert figures_match_citations("Theft in a building is punished with up to seven years [2].", passages)
