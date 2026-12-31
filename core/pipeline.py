from __future__ import annotations

import logging
import re

from core.config import AppConfig
from core.prompt_builder import (
    ASSISTANT_VOICE, RETRY_INSTRUCTION, SELF_CHECK, SYSTEM_PROMPT, build_prompt, direct_answer, numbered_passages,
)
from core.router import classify_query
from core.schemas import AnswerResult, Chunk, DocumentStatus, QueryCategory, SourceType
from core.source_answer import excerpt, excerpt_answer, source_label
from legal.references import exact_provisions, provision_keys, unsupported_act
from legal.research import reviewed_answer
from memory.case_memory import ConversationMemory
from models.loader import LocalLLM
from rag.hybrid import HybridIndex, hybrid_search
from rag.reranker import CANDIDATES, rerank
from rag.vocabulary import absent_law as missing_law
from safety.abstention import ABSTENTION_MESSAGE, retrieval_confidence, should_abstain
from safety.citation_checker import (
    cited_passages, figures_match_citations, has_unverified_citations, passage_name, resolve_markers, supported_by_wording,
    validate_citations,
)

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

    def _absent_law(self, query: str) -> str | None:
        """Name the law a question needs when the library lacks it. An exact reference is looked up instead."""
        return unsupported_act(query) or (None if provision_keys(query) else missing_law(query))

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
        use_notes: bool = False,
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

        depth = CANDIDATES if self.cfg.retrieval.reranker_model else self.cfg.retrieval.rerank_top_k * 2
        legal_results = []
        exact = None
        absent_law = self._absent_law(query) if use_legal else None
        if absent_law and not has_uploads:
            return AnswerResult(
                answer=f"This looks like a question for the **{absent_law}**, which is not in the indexed library. Upload the official text or use web search to find it.",
                answer_kind="research_limit", abstained=True, query_category=category,
            )
        if use_legal and not absent_law:
            exact = exact_provisions(self.legal_index.chunks, query, legal_statuses)
            if exact == [] and not has_uploads:
                return AnswerResult(
                    answer="I couldn’t find that provision in the selected legal editions. Check the Act and provision number, or open **Advanced settings** and choose **All indexed editions**.",
                    answer_kind="research_limit", abstained=True, query_category=category,
                )
            if use_notes and not has_uploads:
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
                top_k=depth,
                statuses=legal_statuses,
            )
        user_results = hybrid_search(
            user_index,
            query,
            bm25_k=self.cfg.retrieval.bm25_top_k,
            dense_k=self.cfg.retrieval.dense_top_k,
            top_k=depth,
        ) if has_uploads else []

        combined = legal_results + user_results
        if combined and not exact and self.cfg.retrieval.reranker_model:
            combined = rerank(
                query, combined, model_name=self.cfg.retrieval.reranker_model,
                top_k=self.cfg.retrieval.rerank_top_k,
            )
        else:
            combined.sort(key=lambda result: (result.fused_score, retrieval_confidence([result])), reverse=True)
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
        closest = {result.chunk.chunk_id: result.passage for result in combined}
        if self.llm is not None and legal_chunks and category != QueryCategory.DOCUMENT_QA and not self.cfg.model.explains_law:
            answer = (
                "This model is too small to explain the law reliably, so here is the indexed wording. "
                "For a written answer, choose a model of about 3B or larger in **Models**.\n\n" + excerpt_answer(query, sources, closest)
            )
            memory.add_turn(query, answer)
            return AnswerResult(answer=answer, answer_kind="excerpts", sources=sources, query_category=category,
                                retrieval_confidence=confidence)
        if self.llm is None:
            strong = [
                not should_abstain(retrieval_confidence([result]), self.cfg.retrieval.min_confidence)
                for result in combined
            ]
            if not user_chunks:
                # Keep the ranking intact and drop only the weak results after the last strong one.
                strong = [any(strong[position:]) for position in range(len(strong))]
            matches = [result.chunk for result, keep in zip(combined, strong) if keep]
            raw_answer = excerpt_answer(query, matches, closest)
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

        passages = numbered_passages(legal_chunks, user_chunks, category)

        def draft_answer(instruction: str = "") -> str:
            return direct_answer(self.llm.generate(
                prompt + instruction,
                max_new_tokens=self.cfg.model.max_new_tokens,
                temperature=self.cfg.generation.temperature,
                top_p=self.cfg.generation.top_p,
                system=SYSTEM_PROMPT,
            ))

        raw_answer, citations, cited, needs_excerpt = self._check(draft_answer(), passages, sources, legal_chunks, query)
        # A local model gets a second attempt and reads its own answer against the law. Online calls cost money.
        local = getattr(self.llm, "runs_locally", False) and bool(legal_chunks)
        if needs_excerpt and local:
            raw_answer, citations, cited, needs_excerpt = self._check(
                draft_answer(RETRY_INSTRUCTION), passages, sources, legal_chunks, query)
        if not needs_excerpt and local and any(chunk.source_type == SourceType.LEGAL for chunk in cited):
            needs_excerpt = not self._law_says(raw_answer, cited, query)
        if needs_excerpt:
            raw_answer = "I couldn’t verify the model’s draft against the retrieved passages. Here is the indexed wording.\n\n" + excerpt_answer(query, sources, closest)
            citations = []
        elif legal_chunks:
            # The checks cannot judge meaning, so put the law next to the draft.
            quoted = next(iter(cited), sources[0])
            raw_answer += f"\n\n**Check it against the text: {source_label(quoted)}**\n\n> {excerpt(quoted, query, words=90)}"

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

    def _check(self, draft: str, passages: list[Chunk], sources: list[Chunk], legal_chunks, query: str):
        """Compare a draft with its passages. Returns the answer with sources named, its citations,
        the passages it cites, and whether the wording of the law should replace it."""
        failed = (
            not draft or draft.startswith("I couldn’t generate a direct answer")
            or not figures_match_citations(draft, passages, query)
            or bool(legal_chunks and not supported_by_wording(draft, passages, query))
        )
        cited = cited_passages(draft, passages)
        cites_upload = any(chunk.source_type == SourceType.USER_DOCUMENT for chunk in cited)
        answer, known_markers = resolve_markers(draft, passages)
        citations = validate_citations(answer, sources)
        if legal_chunks and not citations and not cites_upload and not failed:
            source = next((
                chunk for chunk in passages
                if chunk.source_type == SourceType.LEGAL and supported_by_wording(draft, [chunk], query)
            ), None)
            if source is not None:
                answer += f"\n\nSource matched by wording: {passage_name(source)}."
                citations = validate_citations(answer, sources)
        if not cited:
            named = {citation.document_id + citation.label.split("(")[0].split()[-1] for citation in citations}
            cited = [chunk for chunk in sources if chunk.document_id + (chunk.section or "") in named]
        failed = (
            failed or not known_markers or has_unverified_citations(citations)
            or bool(legal_chunks and not citations and not cites_upload)
        )
        return answer, citations, cited, failed

    def _law_says(self, answer: str, cited: list[Chunk], query: str) -> bool:
        """Ask the model whether the cited law supports its answer. This catches sentences that turn
        a rule around, which the wording checks cannot see."""
        law = "\n\n".join(f"{source_label(chunk)}: {excerpt(chunk, query, words=250)}" for chunk in cited[:3])
        reply = self.llm.generate(SELF_CHECK.format(law=law, statement=answer), max_new_tokens=12, temperature=0, top_p=1,
                                  system="You check statements about law against the text.")
        return not re.match(r"\W*no\b", reply, re.I)
