"""Retrieval evaluation: Recall@k, MRR, nDCG against a labeled benchmark.

Benchmark format (JSON list), see data/training/retrieval_benchmark.sample.json:
[
  {"query": "...", "relevant_chunk_ids": ["BNS_2023_S318::318"]},
  ...
]

This module only COMPUTES metrics from whatever benchmark file and index you
give it -- it does not contain any pre-baked scores. Run `evaluate.py` to
produce a real report against your actual corpus/index.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from rag.hybrid import HybridIndex, hybrid_search


def _dcg(relevances: list[int]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def evaluate_retrieval(
    index: HybridIndex,
    benchmark_path: str | Path,
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict:
    with open(benchmark_path) as f:
        benchmark = json.load(f)

    recall_hits = {k: 0 for k in k_values}
    reciprocal_ranks = []
    ndcgs = []

    for item in benchmark:
        query = item["query"]
        relevant = set(item["relevant_chunk_ids"])
        results = hybrid_search(index, query, bm25_k=20, dense_k=20, top_k=max(k_values))
        retrieved_ids = [rc.chunk.chunk_id for rc in results]

        for k in k_values:
            if relevant & set(retrieved_ids[:k]):
                recall_hits[k] += 1

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        relevances = [1 if cid in relevant else 0 for cid in retrieved_ids]
        ideal = sorted(relevances, reverse=True)
        dcg = _dcg(relevances)
        idcg = _dcg(ideal) or 1.0
        ndcgs.append(dcg / idcg)

    n = len(benchmark) or 1
    return {
        **{f"recall@{k}": recall_hits[k] / n for k in k_values},
        "mrr": sum(reciprocal_ranks) / n,
        "ndcg": sum(ndcgs) / n,
        "n_queries": len(benchmark),
    }
