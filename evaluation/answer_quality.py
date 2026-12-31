"""Evaluate actual answers returned by a running Lawyer AI instance."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import median
from time import monotonic, sleep

import httpx


def score(case, result):
    answer = result["answer"]
    text = re.sub(r"\s+", " ", answer.lower())
    sources = [
        f"document:{source['source_filename']}" if source["source_type"] == "user_document" else source["chunk_id"]
        for source in result["sources"]
    ]
    expected = set(case.get("relevant", []))
    facts = case.get("facts", [])
    return {
        "answer": answer, "sources": sources, "abstained": result["abstained"],
        "top_source": bool(sources and sources[0] in expected),
        "any_expected_source": bool(expected.intersection(sources)),
        "fact_check": bool(facts) and all(any(option in text for option in term.split("|")) for term in facts),
        "expected_abstention": bool(case.get("abstain")),
        "unmatched_citations": [c["label"] for c in result["citations"] if not c["verified"]],
        "answer_kind": result.get("answer_kind"),
        "words": len(text.split()),
    }


def evaluate(client, cases, modes, models, *, reranker=False, notes=False):
    setup = client.post("/api/session").raise_for_status().json()
    headers = {"X-Workspace": setup["token"]}
    try:
        if {"semantic", "hybrid"}.intersection(modes):
            endpoint = "/api/retrieval/semantic"
            client.post(endpoint, headers=headers).raise_for_status()
            until = monotonic() + 300
            while True:
                status = client.get(endpoint, headers=headers).raise_for_status().json()
                if status["phase"] == "ready":
                    break
                if status["phase"] == "failed":
                    raise RuntimeError("Semantic setup failed. Check the server log for the embedding error.")
                if monotonic() >= until:
                    raise RuntimeError("Semantic setup did not finish.")
                sleep(1)
        if any(case.get("scope") == "uploads" for case in cases):
            client.post("/api/documents", headers=headers, data={"words": 100}, files={
                "upload": ("lease-fixture.txt", b"The tenant receives the security deposit refund within thirty calendar days.", "text/plain"),
            }).raise_for_status()
        rows = []
        for name in ["sources", *models]:
            for retrieval in modes:
                if name == "sources" and retrieval == "off":
                    continue
                for case in cases:
                    client.delete("/api/conversation", headers=headers).raise_for_status()
                    start = monotonic()
                    response = client.post("/api/answer", headers=headers, json={
                        "query": case["query"], "mode": "sources" if name == "sources" else "local",
                        "local_model": None if name == "sources" else name,
                        "sources": case.get("scope", "legal"), "retrieval": retrieval,
                        "legal_editions": case.get("editions", "auto"), "temperature": 0, "max_new_tokens": 160,
                        "reranker": reranker and retrieval != "off",
                        "handwritten_notes": notes,
                    }).raise_for_status().json()
                    rows.append({"model": name, "retrieval": retrieval, "case": case["id"],
                                 "seconds": round(monotonic() - start, 3), **score(case, response)})
                print(f"Finished {name} / {retrieval}", flush=True)
        return rows
    finally:
        client.delete("/api/session", headers=headers)


def summaries(rows):
    return {
        f"{model}/{mode}": {
            "factual_keyphrase_hits": sum(item["fact_check"] for item in group),
            "expected_source_first": sum(item["top_source"] for item in group),
            "expected_source_found": sum(item["any_expected_source"] for item in group),
            "correct_abstentions": sum(item["abstained"] and item["expected_abstention"] for item in group),
            "unmatched_citation_answers": sum(bool(item["unmatched_citations"]) for item in group),
            "wrong_abstentions": sum(item["abstained"] and not item["expected_abstention"] for item in group),
            "median_words": median(item["words"] for item in group),
        }
        for model, mode in sorted({(item["model"], item["retrieval"]) for item in rows})
        if (group := [item for item in rows if (item["model"], item["retrieval"]) == (model, mode)])
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7869")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("indian_law_cases.json"))
    parser.add_argument("--models", nargs="*", default=["smollm2-135m", "smollm2-360m"])
    parser.add_argument("--retrieval", nargs="+", default=["keyword", "semantic", "hybrid", "off"])
    parser.add_argument("--handwritten-notes", action="store_true",
                        help="use the hand-written summaries, some of which were written with these cases in view")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    with httpx.Client(base_url=args.url, timeout=90, trust_env=False) as client:
        rows = evaluate(client, cases, args.retrieval, args.models, notes=args.handwritten_notes)
    args.output.write_text(json.dumps({"summary": summaries(rows), "runs": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
