"""Optional second look at the best candidates with a cross-encoder.

It reads the question and a passage together, which helps with questions told as a
story. It needs an NVIDIA GPU to be usable: about a quarter of a second there, against
more than 20 seconds on a laptop CPU. Download it once (about 600 MB) with

    python -m rag.reranker
"""
from __future__ import annotations

import logging
from importlib.util import find_spec
from pathlib import Path
from shutil import which

from core.schemas import RetrievedChunk
from models.loader import LOADING

logger = logging.getLogger(__name__)
MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
REVISION = "f7481e6055501a30fb19d090657df9ec1f79ab2c"
FILES = ("config.json", "tokenizer.json", "model.safetensors")
CANDIDATES = 20
# How much this model's score adds to the search score. Chosen on the tuning questions.
SHARE = 0.3

_loaded: dict[str, tuple] = {}


def local_reranker() -> str | None:
    """The downloaded model's folder, if this machine can run it at a usable speed."""
    # Looking for the driver tool avoids importing PyTorch, which would slow every start by seconds.
    if not (which("nvidia-smi") and find_spec("torch") and find_spec("transformers")):
        return None
    from huggingface_hub import try_to_load_from_cache

    paths = [try_to_load_from_cache(MODEL, name, revision=REVISION) for name in FILES]
    return str(Path(paths[0]).parent) if all(isinstance(path, str) for path in paths) else None


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def _scores(model_name: str, pairs: list[tuple[str, str]]) -> list[float]:
    with LOADING:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if model_name not in _loaded:
        cuda = torch.cuda.is_available()
        with LOADING:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, torch_dtype=torch.float16 if cuda else torch.float32)
        _loaded[model_name] = AutoTokenizer.from_pretrained(model_name), model.to("cuda" if cuda else "cpu").eval()
    tokenizer, model = _loaded[model_name]
    questions, passages = zip(*pairs)
    batch = tokenizer(list(questions), list(passages), padding=True, truncation="only_second", max_length=320, return_tensors="pt")
    with torch.inference_mode():
        return model(**batch.to(model.device)).logits[:, 0].float().tolist()


def rerank(query: str, candidates: list[RetrievedChunk], model_name: str, top_k: int = 5) -> list[RetrievedChunk]:
    if not candidates:
        return []
    ours = MODEL.replace("/", "--") in model_name or model_name == MODEL
    if ours and not _cuda():
        return candidates[:top_k]
    question = " ".join(query.split()[:120])  # leave room for the passage
    try:
        scores = _scores(model_name, [(question, candidate.chunk.text[:1300]) for candidate in candidates])
    except RuntimeError:  # includes running out of GPU memory while another program uses it
        logger.warning("The reranker could not run. Keeping the search order.", exc_info=True)
        return candidates[:top_k]
    for candidate, score in zip(candidates, scores):
        candidate.rerank_score = score

    def key(candidate: RetrievedChunk) -> float:
        # Another model's scores are on another scale, so those decide the order alone.
        return candidate.fused_score + SHARE * candidate.rerank_score if ours else candidate.rerank_score

    return sorted(candidates, key=key, reverse=True)[:top_k]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    print("Saved to", snapshot_download(MODEL, revision=REVISION, token=False, allow_patterns=["*.json", "model.safetensors"]))
