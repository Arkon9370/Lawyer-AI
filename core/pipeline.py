from __future__ import annotations

import logging

from core.config import AppConfig
from core.prompt_builder import build_prompt
from core.router import classify_query
from core.schemas import AnswerResult, DocumentStatus, QueryCategory, SourceType
from legal.references import exact_provisions
from memory.case_memory import ConversationMemory
from models.loader import LocalLLM
from rag.hybrid import HybridIndex, hybrid_search
from rag.reranker import rerank
from safety.abstention import ABSTENTION_MESSAGE, retrieval_confidence, should_abstain
from safety.citation_checker import validate_citations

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
            answer = self.llm.generate(
                "Answer the question below. Retrieval is off. No source passages were provided. "
                "State uncertainty and avoid claiming to have reviewed any document. "
                "Provide information, and avoid giving legal advice.\n\n"
                f"{memory.context_for_prompt()}\n\nQuestion: {query}",
                max_new_tokens=self.cfg.model.max_new_tokens,
                temperature=self.cfg.generation.temperature,
                top_p=self.cfg.generation.top_p,
            )
            memory.add_turn(query, answer)
            return AnswerResult(answer=answer)

        user_index = self.user_index_factory(session_id)
        has_uploads = use_uploads and not user_index.is_empty()
        category = classify_query(query, has_user_documents=has_uploads)
        if use_legal is None:
            use_legal = category != QueryCategory.DOCUMENT_QA
        elif category == QueryCategory.DOCUMENT_QA and use_legal and not use_uploads:
            category = QueryCategory.LEGAL_RESEARCH

        legal_results = []
        exact = None
        if use_legal:
            exact = exact_provisions(self.legal_index.chunks, query, legal_statuses)
            legal_results = exact if exact is not None else hybrid_search(
                self.legal_index,
                query,
                bm25_k=self.cfg.retrieval.bm25_top_k,
                dense_k=self.cfg.retrieval.dense_top_k,
                top_k=self.cfg.retrieval.rerank_top_k * 2,
                statuses=legal_statuses,
            )
        user_results = hybrid_search(
            user_index,
            query,
            bm25_k=self.cfg.retrieval.bm25_top_k,
            dense_k=self.cfg.retrieval.dense_top_k,
            top_k=self.cfg.retrieval.rerank_top_k * 2,
        ) if has_uploads else []

        combined = legal_results + user_results
        if combined and not exact and self.cfg.retrieval.reranker_model:
            combined = rerank(
                query, combined, model_name=self.cfg.retrieval.reranker_model,
                top_k=self.cfg.retrieval.rerank_top_k,
            )
        else:
            combined.sort(key=lambda result: (max(result.lexical_overlap, result.dense_score), result.fused_score), reverse=True)
            combined = combined[:self.cfg.retrieval.rerank_top_k]
        confidence = retrieval_confidence(combined)

        legal_chunks = [c for c in combined if c.chunk.source_type == SourceType.LEGAL]
        user_chunks = [c for c in combined if c.chunk.source_type == SourceType.USER_DOCUMENT]

        if not combined or should_abstain(confidence, self.cfg.retrieval.min_confidence):
            return AnswerResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                query_category=category,
                retrieval_confidence=confidence,
            )

        sources = [result.chunk for result in combined]
        if self.llm is None:
            matches = [
                result.chunk for result in combined
                if not should_abstain(retrieval_confidence([result]), self.cfg.retrieval.min_confidence)
            ]
            raw_answer = "Matching passages from the local index:\n\n" + "\n\n".join(
                chunk.text for chunk in matches
            )
            memory.add_turn(query, raw_answer)
            return AnswerResult(
                answer=raw_answer,
                sources=matches,
                query_category=category,
                retrieval_confidence=confidence,
            )

        prompt = build_prompt(
            query=query,
            category=category,
            legal_chunks=legal_chunks,
            user_chunks=user_chunks,
            memory_context=memory.context_for_prompt(),
        )

        raw_answer = self.llm.generate(
            prompt,
            max_new_tokens=self.cfg.model.max_new_tokens,
            temperature=self.cfg.generation.temperature,
            top_p=self.cfg.generation.top_p,
        )

        citations = validate_citations(raw_answer, sources)

        memory.add_turn(query, raw_answer)

        return AnswerResult(
            answer=raw_answer,
            citations=citations,
            sources=sources,
            abstained=False,
            query_category=category,
            retrieval_confidence=confidence,
        )
