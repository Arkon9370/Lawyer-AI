from __future__ import annotations

import logging

from core.config import AppConfig
from core.prompt_builder import ASSISTANT_VOICE, SYSTEM_PROMPT, build_prompt, direct_answer
from core.router import classify_query
from core.schemas import AnswerResult, DocumentStatus, QueryCategory, SourceType
from core.source_answer import duration_set, excerpt, excerpt_answer, money_set
from legal.references import exact_provisions, unsupported_act
from legal.research import CASE_DETAILS, OUTSIDE_RESEARCH, official_source, reviewed_answer, unindexed_topic
from memory.case_memory import ConversationMemory
from models.loader import LocalLLM
from rag.hybrid import HybridIndex, hybrid_search, legal_query_terms, supports_legal_query
from rag.reranker import rerank
from safety.abstention import ABSTENTION_MESSAGE, retrieval_confidence, should_abstain
from safety.citation_checker import has_unverified_citations, validate_citations

logger = logging.getLogger(__name__)


class AILawyerPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        llm: LocalLLM | None,
        legal_index: HybridIndex,
        user_index_factory,  # Callable[[session_id], HybridIndex]  (session isolation)
    ):
        self.cfg = cfg
        self.llm = llm
        self.legal_index = legal_index
        self.user_index_factory = user_index_factory

    def answer(
        self,
        session_id: str,
        query: str,
        memory: ConversationMemory,
        *,
        use_legal: bool | None = None,
        use_uploads: bool = True,
        retrieve: bool = True,
        legal_statuses: frozenset[DocumentStatus] | None = None,
    ) -> AnswerResult:
        if not retrieve:
            if self.llm is None:
                raise ValueError("Select a model to answer with retrieval off.")
            answer = direct_answer(self.llm.generate(
                "Answer the question below. Retrieval is off. No source passages were provided. "
                "State uncertainty and avoid claiming to have reviewed any document. "
                "Provide information, and avoid giving legal advice.\n\n"
                f"{memory.context_for_prompt()}\n\nQuestion: {query}\n\n{ASSISTANT_VOICE}",
                max_new_tokens=self.cfg.model.max_new_tokens,
                temperature=self.cfg.generation.temperature,
                top_p=self.cfg.generation.top_p,
                system=ASSISTANT_VOICE,
            ))
            memory.add_turn(query, answer)
            return AnswerResult(answer=answer, answer_kind="ungrounded")

        user_index = self.user_index_factory(session_id)
        has_uploads = use_uploads and not user_index.is_empty()
        category = classify_query(query, has_user_documents=has_uploads)
        if use_legal is None:
            use_legal = category != QueryCategory.DOCUMENT_QA
        elif category == QueryCategory.DOCUMENT_QA and use_legal and not use_uploads:
            category = QueryCategory.LEGAL_RESEARCH
        elif not use_legal and has_uploads and category not in {QueryCategory.SUMMARIZATION, QueryCategory.DOCUMENT_COMPARISON}:
            category = QueryCategory.DOCUMENT_QA

        legal_results = []
        exact = None
        if use_legal:
            absent_law = unsupported_act(query) or unindexed_topic(query)
            if absent_law:
                return AnswerResult(
                    answer=f"I don’t have the **{absent_law}** in the indexed library. Upload the official text or use web search to find it.",
                    answer_kind="research_limit", abstained=True, query_category=category,
                )
            exact = exact_provisions(self.legal_index.chunks, query, legal_statuses)
            if exact is None and not has_uploads and OUTSIDE_RESEARCH.search(query):
                return AnswerResult(
                    answer="This question is outside the indexed Indian legal library. Use web search to look for relevant sources.",
                    answer_kind="research_limit", abstained=True, query_category=category,
                )
            if exact == []:
                return AnswerResult(
                    answer="I couldn’t find that provision in the selected legal editions. Check the Act and provision number, or open **Advanced settings** and choose **All indexed editions**.",
                    answer_kind="research_limit", abstained=True, query_category=category,
                )
            if not has_uploads or category != QueryCategory.DOCUMENT_QA:
                note = reviewed_answer(query, self.legal_index.chunks, legal_statuses)
                if note is not None:
                    answer, sources = note
                    memory.add_turn(query, answer)
                    return AnswerResult(
                        answer=answer, answer_kind="reviewed", sources=sources,
                        query_category=category, retrieval_confidence=1,
                    )
            legal_results = exact if exact is not None else hybrid_search(
                self.legal_index,
                query,
                bm25_k=self.cfg.retrieval.bm25_top_k,
                dense_k=self.cfg.retrieval.dense_top_k,
                top_k=self.cfg.retrieval.rerank_top_k * 2,
                statuses=legal_statuses,
            )
            if exact is None:
                terms = legal_query_terms(query)
                legal_results = [result for result in legal_results if not official_source(result.chunk)
                                 or supports_legal_query(terms, result)]
        user_results = hybrid_search(
            user_index,
            query,
            bm25_k=self.cfg.retrieval.bm25_top_k,
            dense_k=self.cfg.retrieval.dense_top_k,
            top_k=self.cfg.retrieval.rerank_top_k * 2,
        ) if has_uploads and exact is None else []

        combined = legal_results + user_results
        if combined and not exact and self.cfg.retrieval.reranker_model:
            combined = rerank(
                query, combined, model_name=self.cfg.retrieval.reranker_model,
                top_k=self.cfg.retrieval.rerank_top_k,
            )
        else:
            mixed_retrieval = self.cfg.retrieval.bm25_top_k > 0 and self.cfg.retrieval.dense_top_k > 0
            if mixed_retrieval:
                combined.sort(key=lambda result: (result.fused_score, retrieval_confidence([result])), reverse=True)
            else:
                combined.sort(key=lambda result: (retrieval_confidence([result]), result.fused_score), reverse=True)
            combined = combined[:self.cfg.retrieval.rerank_top_k]
        confidence = retrieval_confidence(combined)

        legal_chunks = [c for c in combined if c.chunk.source_type == SourceType.LEGAL]
        user_chunks = [c for c in combined if c.chunk.source_type == SourceType.USER_DOCUMENT]

        if not combined or should_abstain(confidence, self.cfg.retrieval.min_confidence):
            if use_legal and not has_uploads:
                return AnswerResult(
                    answer="I couldn’t find an indexed provision that answers this question. Share the name of the law or a provision number, upload the official text, or try web search.",
                    answer_kind="research_limit", abstained=True, query_category=category,
                    retrieval_confidence=confidence,
                )
            return AnswerResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                query_category=category,
                retrieval_confidence=confidence,
            )

        sources = [result.chunk for result in combined]
        exact_lookup = bool(exact) and not CASE_DETAILS.search(query) and category not in {
            QueryCategory.CASE_ANALYSIS, QueryCategory.LAW_COMPARISON, QueryCategory.DOCUMENT_COMPARISON,
        }
        if self.llm is None or exact_lookup or (user_chunks and not legal_chunks and category == QueryCategory.DOCUMENT_QA):
            matches = [
                result.chunk for result in combined
                if not should_abstain(retrieval_confidence([result]), self.cfg.retrieval.min_confidence)
            ]
            raw_answer = excerpt_answer(query, matches)
            memory.add_turn(query, raw_answer)
            return AnswerResult(
                answer=raw_answer,
                answer_kind="excerpts",
                sources=matches,
                query_category=category,
                retrieval_confidence=confidence,
            )

        prompt = build_prompt(
            query=query,
            category=category,
            legal_chunks=legal_chunks,
            user_chunks=user_chunks,
            memory_context=memory.context_for_prompt()[-1800:],
        )

        raw_answer = direct_answer(self.llm.generate(
            prompt,
            max_new_tokens=self.cfg.model.max_new_tokens,
            temperature=self.cfg.generation.temperature,
            top_p=self.cfg.generation.top_p,
            system=SYSTEM_PROMPT,
        ))

        citations = validate_citations(raw_answer, sources)
        evidence = " ".join(excerpt(chunk, query, words=350) for chunk in sources)
        needs_excerpt = (
            not raw_answer or raw_answer.startswith("I couldn’t generate a direct answer")
            or has_unverified_citations(citations) or not duration_set(raw_answer).issubset(duration_set(evidence))
            or not money_set(raw_answer).issubset(money_set(evidence))
            or (legal_chunks and not citations)
        )
        if needs_excerpt:
            raw_answer = "Here is the closest wording I found in the indexed sources.\n\n" + excerpt_answer(query, sources)
            citations = []

        memory.add_turn(query, raw_answer)

        return AnswerResult(
            answer=raw_answer,
            answer_kind="excerpts" if needs_excerpt else "draft",
            citations=citations,
            sources=sources,
            abstained=False,
            query_category=category,
            retrieval_confidence=confidence,
        )
