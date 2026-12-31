"""Test the search on the law's own worked examples.

Many sections carry an "Illustration": a short story the legislature wrote to show the
section at work. Each story becomes a question whose right answer is the section it was
printed under, so neither the question nor the label comes from the author or from an AI.

The illustrations are removed from the searched text first. Otherwise the search would only
have to find the same words again. Sentences that state the result, such as "A has committed
theft", are removed from the question.

    python -m evaluation.illustrations            # the half kept for reporting
    python -m evaluation.illustrations --half dev # the half used while tuning
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from core.schemas import Chunk, DocumentStatus
from evaluation.search_quality import summarize
from rag.hybrid import _GENERIC, HybridIndex, _tokenize, hybrid_search, split_heading
from safety.abstention import retrieval_confidence, should_abstain

ACTS = {"BNS", "BNSS", "BSA", "ICA"}
PER_SECTION = 3  # so a section with twenty stories does not decide the score
_START = re.compile(r"^\W*Illustrations?\W*$", re.I)
_END = re.compile(r"^\W*(?:\(\d+\)|Explanation|Exception|Provided|CHAPTER\b|Of [a-z])")
_ITEM = re.compile(r"(?m)^\s*\([a-z]{1,2}\)\s+")
_RESULT = re.compile(
    r"\b(?:commit\w*|guilty|offences?|liable|section|sub-section|defined|punish\w*|abet\w*|void|voidable|"
    r"relevant|admissible|burden of proof|is (?:not )?(?:a|an) \w+(?: \w+)?\.$)", re.I)


def split_illustrations(text: str) -> tuple[str, list[str]]:
    """Return a section without its illustrations, and the illustrations."""
    kept, blocks, inside = [], [], False
    for line in text.split("\n"):
        if _START.match(line):
            inside = True
            blocks.append([])
        elif inside and not _END.match(line):
            blocks[-1].append(line)
        else:
            inside = False
            kept.append(line)
    stories = [story for block in blocks for story in _ITEM.split("\n".join(block)) if story.strip()]
    return "\n".join(kept), [" ".join(story.split()) for story in stories]


def as_question(story: str, heading: str = "") -> str | None:
    """The facts alone, without sentences that state the result or repeat the section's heading."""
    named = set(_tokenize(heading)) - _GENERIC
    sentences = re.split(r"(?<=[.;])\s+(?=[A-Z])", story)
    facts = " ".join(
        sentence for sentence in sentences
        if not _RESULT.search(sentence) and not (named and named <= set(_tokenize(sentence)))
    )
    return facts if len(facts.split()) >= 12 else None


def build(chunks: list[Chunk], half: str) -> tuple[list[Chunk], list[dict]]:
    stripped, questions = [], []
    for chunk in chunks:
        body, stories = split_illustrations(chunk.text)
        stripped.append(chunk.model_copy(update={"text": body}))
        if chunk.document_id not in ACTS or chunk.status != DocumentStatus.IN_FORCE:
            continue
        # The half is fixed by the section, so one section never sits in both.
        side = "dev" if hashlib.sha256(chunk.chunk_id.encode()).digest()[0] % 2 else "report"
        if side != half or chunk.section in {"1", "2"}:  # definitions list examples, not stories
            continue
        heading = split_heading(chunk)[0]
        usable = [(number, query) for number, story in enumerate(stories, 1) if (query := as_question(story, heading))]
        questions += [
            {"id": f"{chunk.chunk_id}#{number}", "query": query, "relevant": [chunk.chunk_id], "style": "illustration"}
            for number, query in usable[:PER_SECTION]
        ]
    return stripped, questions



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half", choices=["report", "dev"], default="report")
    parser.add_argument("--reranker", action="store_true", help="also use the optional GPU reranker")
    parser.add_argument("--output", type=Path, help="save every question and result as JSON")
    args = parser.parse_args()

    from core.config import load_config
    from ingest import index_path, load_index
    from rag.reranker import CANDIDATES, local_reranker, rerank
    from rag.semantic import MODEL, LocalEmbedder

    config = load_config()
    library = load_index(index_path(config.index_dir / "legal", "legal_global"))
    chunks, questions = build(library.chunks, args.half)
    keyword = HybridIndex("illustrations", None)
    keyword.add(chunks)
    hybrid = keyword.with_embeddings(MODEL, LocalEmbedder(config.models_dir / "embeddings"))
    reranker = local_reranker() if args.reranker else None
    if args.reranker and not reranker:
        raise SystemExit("Download the reranker first: python -m rag.reranker (it needs an NVIDIA GPU).")

    def ask(index, query, dense_k):
        results = hybrid_search(index, query, 50, dense_k, CANDIDATES, frozenset({DocumentStatus.IN_FORCE}))
        results = rerank(query, results, reranker) if reranker and dense_k else results[:5]
        refused = should_abstain(retrieval_confidence(results), config.retrieval.min_confidence)
        return [] if refused else [result.chunk.chunk_id for result in results]

    report = {}
    for name, index, dense_k in (("keyword", keyword, 0), ("hybrid", hybrid, 50)):
        rows = [{**question, "sources": (found := ask(index, question["query"], dense_k)), "abstained": not found}
                for question in questions]
        report[name] = {"summary": {**summarize(rows), "sections": len({row["relevant"][0] for row in rows})}, "questions": rows}
        print(name, json.dumps(report[name]["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
