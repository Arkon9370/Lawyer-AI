"""Pydantic data models shared across the system.

These are the contracts between ingestion, retrieval, generation,
citation validation, and memory. Keeping them centralized avoids
duplicated/ inconsistent dict shapes across modules.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    IN_FORCE = "in_force"
    REPEALED = "repealed"
    HISTORICAL = "historical"
    UNKNOWN = "unknown"  # honest default when we cannot verify


class SourceType(str, Enum):
    LEGAL = "legal"          # authoritative statute / rule / judgment
    USER_DOCUMENT = "user_document"  # uploaded by the user


class LegalDocumentMeta(BaseModel):
    """Provenance + versioning metadata for one legal source document
    (an Act, a set of Rules, a judgment, etc.)."""

    document_id: str
    title: str
    document_type: str  # act | rule | notification | judgment | constitution
    jurisdiction: str = "India"
    status: DocumentStatus = DocumentStatus.UNKNOWN
    effective_from: Optional[date] = None
    effective_until: Optional[date] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    last_verified: Optional[date] = None
    supersedes: Optional[str] = None  # document_id of the law this replaced
    superseded_by: Optional[str] = None


class Chunk(BaseModel):
    """A retrievable unit of text with full provenance."""

    chunk_id: str
    document_id: str
    source_type: SourceType
    text: str

    # legal-specific structural pointers (optional; None for user docs)
    chapter: Optional[str] = None
    section: Optional[str] = None
    provision_kind: str = "section"
    subsection: Optional[str] = None
    clause: Optional[str] = None

    # user-document structural pointers
    page: Optional[int] = None
    paragraph: Optional[int] = None
    source_filename: Optional[str] = None

    status: DocumentStatus = DocumentStatus.UNKNOWN
    effective_from: Optional[date] = None
    effective_until: Optional[date] = None
    jurisdiction: str = "India"
    source_url: Optional[str] = None
    title: Optional[str] = None
    source: Optional[str] = None
    last_verified: Optional[date] = None


class RetrievedChunk(BaseModel):
    chunk: Chunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    fused_score: float = 0.0
    passage: str = ""  # the embedded passage closest to the question
    lexical_overlap: float = 0.0
    rerank_score: Optional[float] = None


class Citation(BaseModel):
    label: str  # human readable, e.g. "Bharatiya Nyaya Sanhita, 2023, Section 318"
    document_id: str
    source_type: SourceType
    source_url: Optional[str] = None
    page: Optional[int] = None
    verified: bool = False


class QueryCategory(str, Enum):
    LEGAL_FACT = "LEGAL_FACT"
    DOCUMENT_QA = "DOCUMENT_QA"
    CASE_ANALYSIS = "CASE_ANALYSIS"
    LEGAL_RESEARCH = "LEGAL_RESEARCH"
    LAW_COMPARISON = "LAW_COMPARISON"
    DOCUMENT_COMPARISON = "DOCUMENT_COMPARISON"
    SUMMARIZATION = "SUMMARIZATION"
    GENERAL_CHAT = "GENERAL_CHAT"


class CaseState(BaseModel):
    """Structured, persistent memory for one case/session."""

    session_id: str
    matter_type: Optional[str] = None
    jurisdiction: Optional[str] = None
    parties: list[str] = Field(default_factory=list)
    known_facts: list[str] = Field(default_factory=list)
    important_dates: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)
    legal_issues: list[str] = Field(default_factory=list)
    relevant_laws: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    previous_conclusions: list[str] = Field(default_factory=list)
    rolling_summary: str = ""
    turns_since_summary: int = 0


class WebHit(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchResult(BaseModel):
    hits: list[WebHit] = Field(default_factory=list)
    error: str | None = None


class AnswerResult(BaseModel):
    answer: str
    answer_html: str | None = None
    answer_kind: str | None = None
    conversation_id: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Chunk] = Field(default_factory=list)
    abstained: bool = False
    clarification_needed: Optional[str] = None
    query_category: Optional[QueryCategory] = None
    retrieval_confidence: float = 0.0
    web_search: WebSearchResult | None = None
