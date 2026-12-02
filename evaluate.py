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
from pathlib import Path

from legal.corpus import load_legal_corpus
from rag.hybrid import HybridIndex
from evaluation.retrieval import evaluate_retrieval
from core.config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus")
    parser.add_argument("--benchmark")
    parser.add_argument("--config", help="Path to a YAML configuration")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    corpus = Path(args.corpus) if args.corpus else cfg.data_dir / "legal" / "sample_corpus.json"
    benchmark = Path(args.benchmark) if args.benchmark else cfg.data_dir / "training" / "retrieval_benchmark.sample.json"
    if not corpus.is_file() or not benchmark.is_file():
        parser.error("Provide usable --corpus and --benchmark files. Demo files are included in the source distribution.")
    chunks = load_legal_corpus(corpus)

    index = HybridIndex(namespace="legal_eval", embedding_model_name=cfg.retrieval.embedding_model)
    index.add(chunks)

    metrics = evaluate_retrieval(index, benchmark)
    print(json.dumps(metrics, indent=2))
    if corpus.name == "sample_corpus.json" or benchmark.name == "retrieval_benchmark.sample.json":
        print("\nDemo evaluation on placeholder data. Use a verified corpus and labeled benchmark to assess retrieval quality.")


if __name__ == "__main__":
    main()
