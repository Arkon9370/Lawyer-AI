"""Centralized configuration for AI Lawyer.

All tunable values live here (or in configs/*.yaml, loaded on top of these
defaults). Nothing in the rest of the codebase should hard-code paths,
thresholds, or model names.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ModelConfig:
    base_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    adapter_dir: str = str(ROOT / "models_store" / "chatlawyer-lora")
    quantization: str = "4bit"  # 4bit | 8bit | none
    max_new_tokens: int = 512
    device: str = "auto"  # auto | cuda | cpu
    gguf_path: str | None = None  # optional CPU/llama.cpp path


@dataclass
class RetrievalConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    fusion_method: str = "rrf"  # reciprocal rank fusion
    min_confidence: float = 0.35  # below this -> abstain / ask clarifying question


@dataclass
class ChunkingConfig:
    legal_max_tokens: int = 350   # per clause/section chunk, upper bound
    user_doc_chunk_words: int = 350
    user_doc_overlap_words: int = 60


@dataclass
class MemoryConfig:
    recent_turns: int = 6
    summary_interval: int = 4  # re-summarize every N meaningful turns


@dataclass
class GenerationConfig:
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.1


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "indexes"
    conversations_dir: Path = ROOT / "conversations"

    server_name: str = "127.0.0.1"
    server_port: int = 7860
    share: bool = False  # NEVER set True by default: legal docs are sensitive


def load_config(path: str | None = None) -> AppConfig:
    """Load defaults, then overlay a YAML file if present."""
    cfg = AppConfig()
    yaml_path = path or os.environ.get("AI_LAWYER_CONFIG", str(ROOT / "configs" / "default.yaml"))
    p = Path(yaml_path)
    if not p.exists():
        return cfg
    with open(p) as f:
        overrides = yaml.safe_load(f) or {}
    for section, values in overrides.items():
        if hasattr(cfg, section) and isinstance(values, dict):
            sub = getattr(cfg, section)
            for k, v in values.items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
        elif hasattr(cfg, section):
            setattr(cfg, section, values)
    return cfg
