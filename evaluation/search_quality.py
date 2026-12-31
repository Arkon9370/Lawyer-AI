"""Measure whether everyday questions reach the right provision.

Each question goes through the app's own API with no model selected, so the score
covers what a person sees. The question sets sit beside this file:

- human_questions.json holds real questions from Law Stack Exchange. The right section is the
  one a person cited in an answer there. Repealed sections were mapped to the current Act by an
  AI agent. It was opened once, after the search was finished. Quote this one.
- everyday_questions_sealed.json was written by an AI agent and was sealed for an earlier
  version. It has since been used for tuning.
- everyday_questions_tuning.json was used while tuning the search.

evaluation/illustrations.py adds a test built from the law's own worked examples. Once you
change the search after reading a result, that set is tuning data too.

Question titles in human_questions.json are by the Law Stack Exchange users named there,
under CC BY-SA 4.0. Each entry links to its question.

    python -m evaluation.search_quality --retrieval keyword hybrid
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

DEFAULT_QUESTIONS = Path(__file__).with_name("human_questions.json")


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row.get("relevant")]
    outside = [row for row in rows if not row.get("relevant")]

    def found(limit):
        return sum(bool(set(row["relevant"]) & set(row["sources"][:limit])) for row in answerable)

    return {
        "answerable": len(answerable),
        "right_provision_first": found(1),
        "right_provision_in_top_3": found(3),
        "right_provision_in_top_5": found(5),
        "refused_but_answerable": sum(row["abstained"] for row in answerable),
        "outside_the_library": len(outside),
        "correctly_refused": sum(row["abstained"] for row in outside),
    }


def run(client, questions: list[dict], retrieval: str, *, notes: bool = False, reranker: bool = False) -> list[dict]:
    headers = {"X-Workspace": client.post("/api/session").raise_for_status().json()["token"]}
    if retrieval != "keyword":
        client.post("/api/retrieval/semantic", headers=headers).raise_for_status()
        until = monotonic() + 600
        while (phase := client.get("/api/retrieval/semantic", headers=headers).json()["phase"]) != "ready":
            if phase == "failed" or monotonic() > until:
                raise SystemExit("Semantic search could not start. Check the log, or use --retrieval keyword.")
            sleep(0.5)
    rows = []
    for question in questions:
        # A question may not lean on the one before it.
        client.delete("/api/conversation", headers=headers).raise_for_status()
        answer = client.post("/api/answer", headers=headers, json={
            "query": question["query"], "retrieval": retrieval, "sources": "legal",
            "legal_editions": "auto", "handwritten_notes": notes, "reranker": reranker and retrieval != "keyword",
        }).raise_for_status().json()
        rows.append({
            **question, "retrieval": retrieval, "abstained": answer["abstained"],
            "sources": [source["chunk_id"] for source in answer["sources"]],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--retrieval", nargs="+", default=["keyword", "hybrid"], choices=["keyword", "semantic", "hybrid"])
    parser.add_argument("--handwritten-notes", action="store_true", help="also allow the hand-written summaries")
    parser.add_argument("--reranker", action="store_true", help="also use the optional GPU reranker")
    parser.add_argument("--without-vocabulary", action="store_true", help="switch off the everyday-to-statutory word map")
    parser.add_argument("--output", type=Path, help="save every question and result as JSON")
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    import rag.hybrid
    from app.web import build_web_app
    from core.config import load_config

    if args.without_vocabulary:
        rag.hybrid.statutory_terms = lambda query: ""
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    results = {}
    with TestClient(build_web_app(load_config()), base_url="http://127.0.0.1") as client:
        for retrieval in args.retrieval:
            rows = run(client, questions, retrieval, notes=args.handwritten_notes, reranker=args.reranker)
            results[retrieval] = {"summary": summarize(rows), "questions": rows}
            print(retrieval, json.dumps(results[retrieval]["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
