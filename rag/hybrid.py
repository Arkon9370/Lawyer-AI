"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused by score,
then optionally reranked by a cross-encoder.

Legal and user chunks are stored in SEPARATE indexes (see core/schemas.py
SourceType) and are never silently merged into one undifferentiated pool --
callers decide which index(es) to query and the final context builder must
label each chunk's source_type before it reaches the prompt.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
from rank_bm25 import BM25Okapi

from core.schemas import Chunk, DocumentStatus, RetrievedChunk, SourceType
from rag.vocabulary import statutory_terms

logger = logging.getLogger(__name__)


HEADING_WEIGHT = 5
HEADING_MATCH = 0.65
KEYWORD_SHARE, HEADING_SHARE, NAMED_BONUS = 0.4, 0.5, 0.3
WINDOW_WORDS, WINDOW_OVERLAP, MAX_WINDOWS = 170, 40, 14

_STOP_WORDS = set(
    "a an and any are as at be by can could did do does for from get got had has have he her him his how i if in is it "
    "law legal me my not of on or our please section article she say says should some someone tell that the their them there "
    "they this to under was what when where which who will with without you your india indian".split()
)
_LEXICAL_ALIASES = {"renter": "tenant", "renters": "tenant", "evade": "evasion", "evading": "evasion"}
_SUFFIXES = (
    ("ational", "ate"), ("ization", "ize"), ("fulness", "ful"), ("ishment", "ish"), ("ments", ""), ("ment", ""),
    ("ings", ""), ("ing", ""), ("ied", "y"), ("ies", "y"), ("edly", ""), ("ed", ""), ("ers", ""), ("er", ""),
    ("es", ""), ("s", ""), ("ly", ""), ("e", ""),
)
# "303. Theft.—(1) Whoever, ..." has the heading "Theft".
_HEADING = re.compile(r"^\W*(?:\d{1,3}[A-Z]{0,3}\s*\.)?\s*(.{2,300}?)[.\s\]]*[—–]\s*", re.S)


def _stem(word: str) -> str:
    """Match inflected forms, so "punishment" finds "punished"."""
    if word.isdecimal() or not word.isascii():
        return word
    if len(word) < 5:
        return word[:-1] if len(word) == 4 and word.endswith("s") and not word.endswith("ss") else word
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) + len(replacement) >= 4:
            if suffix == "s" and word.endswith("ss"):
                continue
            word = word[:len(word) - len(suffix)] + replacement
            break
    return word[:-1] if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "sl" else word


def _tokenize(text: str) -> list[str]:
    return [
        (word.lstrip("0") or "0") if word.isascii() and word.isdecimal() else _stem(_LEXICAL_ALIASES.get(word, word))
        for word in re.findall(r"[^\W_]+", text.casefold())
        if word not in _STOP_WORDS
    ]


_GENERIC = set(_tokenize("punishment punished offence crime"))


def split_heading(chunk: Chunk) -> tuple[str, str]:
    """Return a provision's heading and the text that follows it."""
    if chunk.source_type != SourceType.LEGAL:
        return "", chunk.text
    match = _HEADING.match(chunk.text)
    if match:
        return " ".join(match[1].split()), chunk.text[match.end():]
    opening = re.sub(r"^\W*\d+[A-Z]*\.\s*", "", chunk.text)
    return " ".join(re.split(r"\.\s", opening, maxsplit=1)[0].split()[:12]), chunk.text


def _index_tokens(chunk: Chunk) -> list[str]:
    heading, body = split_heading(chunk)
    reference = " ".join(filter(None, (chunk.title, chunk.document_id.replace("_", " "), chunk.section)))
    return _tokenize(heading) * HEADING_WEIGHT + _tokenize(reference) + _tokenize(body)


_CLAUSE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\[\"'0-9])|\n+")


def clauses(text: str) -> list[str]:
    """Split an uploaded document into clauses. Numbers and short titles stay with the text that follows."""
    parts, held = [], ""
    for part in _CLAUSE.split(text):
        joined = " ".join(f"{held} {part}".split())
        if len(part.split()) < 4:
            held = joined
        else:
            parts.append(joined)
            held = ""
    return [*parts, held] if held else parts or [""]


def embedding_passages(chunks: list[Chunk]) -> tuple[list[int], list[str], np.ndarray]:
    """Text to embed. Long provisions exceed the encoder's limit, so each becomes
    several overlapping windows plus one entry for its heading alone. Uploads are embedded
    clause by clause, because a contract packs a separate rule into each one."""
    owners, texts, headings = [], [], []
    for position, chunk in enumerate(chunks):
        heading, body = split_heading(chunk)
        if chunk.source_type != SourceType.LEGAL:
            parts = clauses(body)
            owners += [position] * len(parts)
            texts += parts
            headings += [False] * len(parts)
            continue
        words = body.split() or [""]
        for count, start in enumerate(range(0, len(words), WINDOW_WORDS - WINDOW_OVERLAP)):
            if count == MAX_WINDOWS:
                break
            window = " ".join(words[start:start + WINDOW_WORDS])
            owners.append(position)
            texts.append(f"{heading}. {window}" if heading else window)
            headings.append(False)
            if start + WINDOW_WORDS >= len(words):
                break
        if heading:
            owners.append(position)
            texts.append(f"{heading} ({chunk.title})" if chunk.title else heading)
            headings.append(True)
    return owners, texts, np.array(headings, dtype=bool)


class _BM25(BM25Okapi):
    """BM25 with word weights that stay positive. The library's default gives a common
    word zero or negative weight, which hides matches in a one-page upload."""

    def _calc_idf(self, nd):
        self.idf = {
            word: math.log(1 + (self.corpus_size - count + 0.5) / (count + 0.5)) for word, count in nd.items()
        }


@dataclass
class HybridIndex:
    """In-memory hybrid index for one namespace (e.g. 'legal_global' or a
    single session id). Persistence is handled by save/load using numpy +
    json rather than pretending an in-memory dict is production storage."""

    namespace: str
    embedding_model_name: str | None = "sentence-transformers/all-MiniLM-L6-v2"
    chunks: list[Chunk] = field(default_factory=list)
    _bm25: BM25Okapi | None = None
    _dense_vectors: np.ndarray | None = None
    _owners: np.ndarray | None = None
    _heading_rows: np.ndarray | None = None
    _passages: list[str] | None = None
    _embedder = None

    def with_embeddings(self, model_name: str, embedder=None, *, vectors=None) -> HybridIndex:
        index = replace(self, embedding_model_name=model_name, _dense_vectors=vectors)
        index._embedder = embedder
        if vectors is None and self.chunks:
            index._dense_vectors = index._get_embedder().encode(
                embedding_passages(self.chunks)[1], normalize_embeddings=True,
            )
        index._prepare_dense()
        return index

    def _prepare_dense(self) -> None:
        self._owners = self._heading_rows = None
        if self._dense_vectors is not None:
            owners, self._passages, self._heading_rows = embedding_passages(self.chunks)
            self._owners = np.array(owners)
            if len(self._dense_vectors) != len(owners):
                raise ValueError("The stored embeddings do not match the indexed text. Rebuild the index.")

    def refresh_keywords(self) -> None:
        """Rebuild keyword statistics, so an index saved by an older version uses the current rules."""
        self._bm25 = _BM25([_index_tokens(chunk) or [""] for chunk in self.chunks], k1=1.2, b=0.6)

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        by_id.update((chunk.chunk_id, chunk) for chunk in chunks)
        previous = self.chunks, self._bm25, self._dense_vectors
        try:
            self.chunks = list(by_id.values())
            self.refresh_keywords()
            self._dense_vectors = np.asarray(self._get_embedder().encode(
                embedding_passages(self.chunks)[1], normalize_embeddings=True,
            )) if self.embedding_model_name else None
        except Exception:
            self.chunks, self._bm25, self._dense_vectors = previous
            raise
        self._prepare_dense()

    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def rank(
        self, query: str, expanded: str, bm25_k: int, dense_k: int,
        statuses: frozenset[DocumentStatus] | None = None,
    ) -> list[tuple[int, float, float, float, str]]:
        """Returns (position, fused score, BM25 score, similarity, closest passage) for the best
        candidates of each method, best first.

        Scores are added, not ranks: a passage that is clearly the best match keeps its lead, which
        rank fusion throws away. BM25 is divided by its best score for this question. Similarity is
        read for the question as asked and with the statutory wording added."""
        eligible = np.array([statuses is None or chunk.status in statuses for chunk in self.chunks], dtype=bool)
        if not eligible.any():
            return []
        fused = np.zeros(len(self.chunks))
        keyword = similarity = fused
        candidates: set[int] = set()
        closest: dict[int, str] = {}

        def best(scores, limit):
            order = np.argsort(-np.where(eligible, scores, -np.inf), kind="stable")[:limit]
            return {int(position) for position in order if eligible[position]}

        if bm25_k:
            keyword = np.asarray(self._bm25.get_scores(_tokenize(expanded)))
            candidates |= {position for position in best(keyword, bm25_k) if keyword[position] > 0}
            top = max((keyword[position] for position in candidates), default=0.0)
            if top > 0:
                fused = fused + KEYWORD_SHARE * keyword / top
        if self._dense_vectors is not None and dense_k:
            meaning = np.zeros(len(self.chunks))
            for wording in dict.fromkeys((query, expanded)):
                scores = self._similarity(wording)
                text, heading = np.full((2, len(self.chunks)), -1.0)
                np.maximum.at(text, self._owners[~self._heading_rows], scores[~self._heading_rows])
                np.maximum.at(heading, self._owners[self._heading_rows], scores[self._heading_rows])
                meaning = meaning + text + HEADING_SHARE * np.maximum(heading, 0)
                similarity = np.maximum(text, heading)  # ends on the expanded wording
            if expanded == query:
                meaning = 2 * meaning
            candidates |= best(meaning, dense_k)
            for position in candidates:
                rows = np.flatnonzero(self._owners == position)
                closest[position] = self._passages[rows[np.argmax(scores[rows])]]
            fused = fused + meaning
        rows = [(position, float(fused[position]), float(keyword[position]), float(similarity[position]),
                 closest.get(position, ""))
                for position in candidates]
        return sorted(rows, key=lambda row: (-row[1], row[0]))

    def _similarity(self, query: str) -> np.ndarray:
        """Similarity of every embedded passage, on a scale where unrelated text is near zero."""
        embedder = self._get_embedder()
        if hasattr(embedder, "encode_query"):
            vector = embedder.encode_query(query)
        else:
            vector = np.asarray(embedder.encode([query], normalize_embeddings=True))[0]
        legal = self.chunks[0].source_type == SourceType.LEGAL
        floor = getattr(embedder, "similarity_floor" if legal else "upload_floor", 0.0)
        return (self._dense_vectors @ vector - floor) / (1 - floor)

    def term_coverage(self, terms: str, position: int) -> float:
        """Share of the terms found in a chunk. In the legal library, rare words count for more.
        An upload is too small for word rarity to mean anything."""
        idf = self._bm25.idf if self.chunks[position].source_type == SourceType.LEGAL else {}
        unseen = max(idf.values(), default=1.0)
        weights = {token: max(idf.get(token, unseen), 0.01) for token in set(_tokenize(terms))}
        found = self._bm25.doc_freqs[position]
        return sum(weight for token, weight in weights.items() if token in found) / (sum(weights.values()) or 1.0)


def _named_by_heading(query: str, chunk: Chunk) -> bool:
    """Whether the question asks for a provision by its heading, as "punishment for murder" does."""
    asked = set(_tokenize(query)) - _GENERIC
    heading = set(_tokenize(split_heading(chunk)[0])) - _GENERIC
    shared = len(asked & heading)
    return bool(shared) and 2 * shared / (len(asked) + len(heading)) >= HEADING_MATCH


_CLOSING = re.compile(
    r"[\s,.;:!?-]+(?:(?:so |and |now )?what (?:can|could|should|must|do) (?:i|we) do(?: now| next| about (?:it|this))?|"
    r"(?:please |can (?:you|anyone|someone) )help(?: me| us)?)\W*$", re.I,
)


def _without_closing(query: str) -> str:
    """Drop a closing "what can I do?". It says nothing about the law and blurs the question's meaning."""
    shorter = _CLOSING.sub("", query)
    return shorter if len(shorter.split()) >= 3 else query


def hybrid_search(
    index: HybridIndex,
    query: str,
    bm25_k: int = 20,
    dense_k: int = 20,
    top_k: int = 10,
    statuses: frozenset[DocumentStatus] | None = None,
) -> list[RetrievedChunk]:
    if index.is_empty():
        return []

    # Statutes rarely use everyday words. Uploaded files are searched as asked.
    terms = ""
    if index.chunks[0].source_type == SourceType.LEGAL:
        query = _without_closing(query)
        terms = statutory_terms(query)
    rows = index.rank(query, f"{query} {terms}".strip(), bm25_k, dense_k, statuses)
    if index.chunks[0].source_type == SourceType.LEGAL:
        rows = sorted(
            ((position, score + NAMED_BONUS * _named_by_heading(query, index.chunks[position]), *rest)
             for position, score, *rest in rows),
            key=lambda row: (-row[1], row[0]),
        )
    return [
        RetrievedChunk(
            chunk=index.chunks[position],
            bm25_score=keyword,
            dense_score=similarity,
            fused_score=score,
            lexical_overlap=index.term_coverage(terms or query, position) if bm25_k else 0.0,
            passage=passage,
        )
        for position, score, keyword, similarity, passage in rows[:top_k]
    ]
