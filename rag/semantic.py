"""Prepare the local embedding model and shared legal index on demand."""
from __future__ import annotations

import hashlib
import logging
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from zipfile import BadZipFile

import numpy as np

from models.loader import LOADING
from rag.hybrid import HybridIndex, embedding_passages

logger = logging.getLogger(__name__)
MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
CPU_WEIGHTS, CUDA_WEIGHTS = "onnx/model.onnx", "model.safetensors"
DIMENSIONS = 384
RECIPE = "bge-small-cls-320-v1"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # from the model card
# This model scores unrelated text near 0.35 to 0.6. The floor stretches the scale so that the
# refusal bar of 0.45 sits at a raw similarity of 0.64, chosen on the tuning questions.
SIMILARITY_FLOOR = 0.345
# A short clause such as "No pets are allowed" scores lower against "can I keep a dog" than a whole
# section does, and unrelated questions score lower still. For uploads the bar sits at 0.53.
UPLOAD_FLOOR = 0.142


def shipped_vectors(index_dir: Path) -> Path:
    return index_dir / "legal" / "legal_vectors.npz"


def weights_local(cache_dir: Path) -> bool:
    """Whether setup can finish without downloading anything."""
    from huggingface_hub import try_to_load_from_cache

    names = (CPU_WEIGHTS, "tokenizer.json")
    return _is_bundled(cache_dir, names) or all(
        isinstance(try_to_load_from_cache(MODEL, name, cache_dir=cache_dir, revision=REVISION), str) for name in names
    )


def _bundled(cache_dir: Path) -> Path:
    return cache_dir.parent / "checkpoints" / MODEL / REVISION


def _is_bundled(cache_dir: Path, names: tuple[str, ...]) -> bool:
    folder = _bundled(cache_dir)
    return all((folder / name).is_file() and (folder / name).stat().st_size > 1024 for name in names)


def _fingerprint(texts: list[str], label: str) -> str:
    digest = hashlib.sha256(label.encode())
    for value in texts:
        payload = value.encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _read_vectors(path: Path, key: str, count: int) -> np.ndarray | None:
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() == key:
                vectors = saved["vectors"].astype(np.float32)
                if vectors.shape == (count, DIMENSIONS) and np.isfinite(vectors).all():
                    return vectors
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass
    return None


class LocalEmbedder:
    similarity_floor, upload_floor = SIMILARITY_FLOOR, UPLOAD_FLOOR

    def __init__(self, cache_dir: Path, *, allow_cuda: bool = True):
        from tokenizers import Tokenizer

        self.device = "CPU"
        if allow_cuda and find_spec("torch") and find_spec("transformers"):
            try:
                tokenizer_path = self._load_cuda(cache_dir)
                if tokenizer_path is not None:
                    self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception:
                logger.warning("CUDA semantic setup failed. Using the CPU embedding model.", exc_info=True)
                tokenizer_path = None
        else:
            tokenizer_path = None
        if tokenizer_path is None:
            self.device = "CPU"
            self.tokenizer = Tokenizer.from_file(self._load_cpu(cache_dir))
        self.tokenizer.enable_truncation(max_length=320)
        self.tokenizer.enable_padding()

    def _load_cuda(self, cache_dir: Path) -> Path | None:
        with LOADING:
            import torch
            from transformers import AutoModel

        if not torch.cuda.is_available():
            return None
        from huggingface_hub import snapshot_download

        snapshot = _bundled(cache_dir)
        if not _is_bundled(cache_dir, (CUDA_WEIGHTS, "tokenizer.json")):
            snapshot = Path(snapshot_download(
                MODEL, revision=REVISION, token=False, allow_patterns=["config.json", "tokenizer.json", CUDA_WEIGHTS],
            ))
        with LOADING:
            self.model = AutoModel.from_pretrained(snapshot, local_files_only=True).to("cuda").eval()
        self.torch, self.target = torch, "cuda"
        self.device = "CUDA"
        return snapshot / "tokenizer.json"

    def _load_cpu(self, cache_dir: Path) -> str:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        cache = {"cache_dir": cache_dir, "revision": REVISION, "token": False}
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        if _is_bundled(cache_dir, (CPU_WEIGHTS, "tokenizer.json")):
            weights, tokenizer = (_bundled(cache_dir) / name for name in (CPU_WEIGHTS, "tokenizer.json"))
        else:
            weights, tokenizer = (hf_hub_download(MODEL, name, **cache) for name in (CPU_WEIGHTS, "tokenizer.json"))
        self.model = ort.InferenceSession(
            str(weights),
            sess_options=options, providers=["CPUExecutionProvider"],
        )
        return str(tokenizer)

    def encode_query(self, query: str) -> np.ndarray:
        try:
            return self.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        except RuntimeError:
            if self.device != "CUDA" or self.target == "cpu":
                raise
            logger.warning("The GPU could not embed the question. Continuing on the CPU.", exc_info=True)
            self.model, self.target = self.model.to("cpu"), "cpu"
            return self.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]

    def encode(self, texts: list[str], *, normalize_embeddings: bool, progress=None) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            indices = order[start:start + batch_size]
            batch = self.tokenizer.encode_batch([texts[index] for index in indices])
            inputs = {
                "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
                "attention_mask": np.array([item.attention_mask for item in batch], dtype=np.int64),
                "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
            }
            if self.device == "CUDA":
                torch = self.torch
                with torch.inference_mode():
                    tensors = {name: torch.as_tensor(value, device=self.target) for name, value in inputs.items()}
                    pooled = self.model(**tensors).last_hidden_state[:, 0].float().cpu().numpy()
            else:
                pooled = self.model.run(["last_hidden_state"], inputs)[0][:, 0]
            vectors[indices] = pooled
            if progress:
                progress(start + len(indices))
        if normalize_embeddings:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-9)
        return vectors


class SemanticSetup:
    def __init__(self, legal: HybridIndex, cache_dir: Path, shipped: Path | None = None):
        self.legal = legal
        self.shipped = shipped  # embeddings of the bundled library, see scripts/export_vectors.py
        self.cache_dir = cache_dir
        self.index: HybridIndex | None = None
        self.phase = "available"
        self.lock = Lock()
        self.device: str | None = None
        self.completed = 0
        self.total = 0
        self.cache_hit = False

    def status(self):
        with self.lock:
            return self._status()

    def _status(self):
        return {
            "phase": self.phase, "label": "BGE small v1.5 (English)", "download_mb": 134,
            "device": self.device, "completed": self.completed, "total": self.total,
            "cache_hit": self.cache_hit, "weights_local": weights_local(self.cache_dir),
        }

    def start(self):
        with self.lock:
            if self.phase in {"available", "failed"}:
                self.phase = "loading"
                self.completed = 0
                self.device = None
                self.cache_hit = False
                Thread(target=self._prepare, daemon=True, name="semantic-setup").start()
            return self._status()

    def _prepare(self):
        try:
            embedder = LocalEmbedder(self.cache_dir)
            with self.lock:
                self.phase = "indexing"
                self.device = embedder.device
            try:
                vectors, cache_hit = self._legal_vectors(embedder)
            except RuntimeError:
                if embedder.device != "CUDA":
                    raise
                logger.warning("CUDA embedding failed during indexing. Retrying on CPU.", exc_info=True)
                embedder = LocalEmbedder(self.cache_dir, allow_cuda=False)
                with self.lock:
                    self.device = embedder.device
                    self.completed = 0
                vectors, cache_hit = self._legal_vectors(embedder)
            index = self.legal.with_embeddings(MODEL, embedder, vectors=vectors)
        except Exception:
            logger.exception("Could not prepare local semantic search")
            with self.lock:
                self.phase = "failed"
            return
        with self.lock:
            self.index = index
            self.cache_hit = cache_hit
            self.phase = "ready"

    def _progress(self, completed: int):
        with self.lock:
            self.completed = completed

    def _legal_vectors(self, embedder: LocalEmbedder) -> tuple[np.ndarray, bool]:
        texts = embedding_passages(self.legal.chunks)[1]
        with self.lock:
            self.total = len(texts)
        key = _fingerprint(texts, f"{RECIPE}:{REVISION}")
        path = self.cache_dir / f"legal-vectors-{embedder.device.lower()}.npz"
        vectors = _read_vectors(path, key, len(texts))
        if vectors is None and self.shipped is not None:
            vectors = _read_vectors(self.shipped, _fingerprint(texts, RECIPE), len(texts))
        if vectors is not None:
            self._progress(len(texts))
            return vectors, True
        vectors = embedder.encode(texts, normalize_embeddings=True, progress=self._progress)
        if texts:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=self.cache_dir, delete=False) as output:
                    temporary = Path(output.name)
                    try:
                        np.savez(output, fingerprint=key, vectors=vectors)
                        output.close()
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not save legal embeddings in %s", self.cache_dir, exc_info=True)
        return vectors, False
