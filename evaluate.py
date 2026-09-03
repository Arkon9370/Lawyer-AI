"""Run retrieval evaluation against a benchmark and print real, measured
metrics. No numbers here are hard-coded -- they're computed from whatever
corpus + benchmark file you pass.

Usage:
    python evaluate.py --corpus data/legal/sample_corpus.json \
                        --benchmark data/training/retrieval_benchmark.sample.json
"""
from __future__ import annotations

import argparse
import json

from legal.corpus import load_legal_corpus
from rag.hybrid import HybridIndex
from evaluation.retrieval import evaluate_retrieval
from core.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/legal/sample_corpus.json")
    parser.add_argument("--benchmark", default="data/training/retrieval_benchmark.sample.json")
    args = parser.parse_args()

    cfg = load_config()
    chunks = load_legal_corpus(args.corpus)

    index = HybridIndex(namespace="legal_eval", embedding_model_name=cfg.retrieval.embedding_model)
    index.add(chunks)

    metrics = evaluate_retrieval(index, args.benchmark)
    print(json.dumps(metrics, indent=2))
    print(
        "\nNOTE: this benchmark is a tiny sample matched to the placeholder "
        "sample_corpus.json for wiring/testing purposes only. It is NOT a "
        "measure of real-world legal retrieval quality. Point --corpus and "
        "--benchmark at a real, verified corpus and a real labeled benchmark "
        "before citing these numbers anywhere."
    )


if __name__ == "__main__":
    main()
