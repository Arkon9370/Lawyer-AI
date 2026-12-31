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
from platformdirs import user_data_path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CHECKOUT = (ROOT / "pyproject.toml").is_file() and (ROOT / "configs" / "default.yaml").is_file()


def workspace_dir() -> Path:
    """Preserve checkout paths, while installed builds use writable user storage."""
    override = os.environ.get("AI_LAWYER_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return ROOT if SOURCE_CHECKOUT else user_data_path("LawyerAI", appauthor=False)


@dataclass
class ModelConfig:
    base_model: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    adapter_dir: str = field(default_factory=lambda: str(workspace_dir() / "models_store" / "chatlawyer-lora"))
    quantization: str = "none"  # none | 4bit | 8bit (bitsandbytes on CUDA)
    max_new_tokens: int = 512
    device: str = "auto"  # Transformers: auto | cuda | mps | cpu
    gguf_path: str | None = None  # optional CPU/llama.cpp path
    explains_law: bool = True  # False for small models, which misread statutes. The app then quotes the law instead.


@dataclass
class RetrievalConfig:
    embedding_model: str | None = None
    dense_top_k: int = 50
    bm25_top_k: int = 50
    rerank_top_k: int = 5
    reranker_model: str | None = None
    min_confidence: float = 0.45  # below this -> abstain / ask clarifying question
    handwritten_notes: bool = False  # answer from legal/research.py when a note matches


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

    data_dir: Path = field(default_factory=lambda: workspace_dir() / "data")
    index_dir: Path = field(default_factory=lambda: workspace_dir() / "indexes")
    conversations_dir: Path = field(default_factory=lambda: workspace_dir() / "conversations")
    models_dir: Path = field(default_factory=lambda: workspace_dir() / "models_store")

    server_name: str = "127.0.0.1"
    server_port: int = 7860
    share: bool = False  # NEVER set True by default: legal docs are sensitive
    answer_mode: str = "sources"  # sources | model


def load_config(path: str | None = None) -> AppConfig:
    """Load defaults, then overlay a YAML file."""
    cfg = AppConfig()
    explicit_path = path or os.environ.get("AI_LAWYER_CONFIG")
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
    else:
        p = workspace_dir() / "config.yaml"
        if workspace_dir() == ROOT and not p.is_file() and SOURCE_CHECKOUT:
            p = ROOT / "configs" / "default.yaml"
    if not explicit_path and not p.exists():
        return cfg
    try:
        with p.open(encoding="utf-8") as f:
            overrides = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {p}: {exc}") from exc
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected a configuration mapping in {p}")
    sections = {"model", "retrieval", "chunking", "memory", "generation"}
    for section, values in overrides.items():
        if section in sections:
            if not isinstance(values, dict):
                raise ValueError(f"Expected a mapping for {section}")
            sub = getattr(cfg, section)
            for k, v in values.items():
                if k not in vars(sub):
                    raise ValueError(f"Unknown configuration setting: {section}.{k}")
                if (section == "model" and k in {"base_model", "adapter_dir", "gguf_path"}) or (
                    section == "retrieval" and k in {"embedding_model", "reranker_model"}
                ):
                    if (v is not None or k == "base_model") and (not isinstance(v, str) or not v.strip()):
                        raise ValueError(f"{section}.{k} must be a nonempty string")
                setattr(sub, k, v)
        elif section in vars(cfg):
            if isinstance(getattr(cfg, section), Path):
                if not isinstance(values, str) or not values.strip():
                    raise ValueError(f"{section} must be a directory path")
                values = (p.parent / Path(values).expanduser()).resolve()
            setattr(cfg, section, values)
        else:
            raise ValueError(f"Unknown configuration setting: {section}")
    for key in ("gguf_path", "adapter_dir"):
        value = getattr(cfg.model, key)
        if value:
            setattr(cfg.model, key, str((p.parent / Path(value).expanduser()).resolve()))
    for section, key in (
        (cfg.model, "base_model"),
        (cfg.retrieval, "embedding_model"),
        (cfg.retrieval, "reranker_model"),
    ):
        value = getattr(section, key)
        if value and (value.startswith((".", "~")) or (p.parent / value).is_dir()):
            setattr(section, key, str((p.parent / Path(value).expanduser()).resolve()))
    if cfg.answer_mode not in ("sources", "model"):
        raise ValueError("answer_mode must be sources or model")
    if not 0 <= cfg.retrieval.min_confidence <= 1:
        raise ValueError("retrieval.min_confidence must be between 0 and 1")
    if min(cfg.retrieval.bm25_top_k, cfg.retrieval.dense_top_k) < 0 or cfg.retrieval.rerank_top_k < 1:
        raise ValueError("Retrieval depths must be nonnegative and rerank_top_k must be positive")
    if not 0 <= cfg.chunking.user_doc_overlap_words < cfg.chunking.user_doc_chunk_words:
        raise ValueError("Document overlap must be nonnegative and smaller than the chunk size")
    if cfg.memory.recent_turns < 1:
        raise ValueError("memory.recent_turns must be positive")
    return cfg
