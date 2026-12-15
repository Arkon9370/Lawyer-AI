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

from rag.hybrid import HybridIndex

logger = logging.getLogger(__name__)
MODEL = "Qdrant/all-MiniLM-L6-v2-onnx"
REVISION = "d13954661f83248295ba75c1ed411eef3b7b936e"
CUDA_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CUDA_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSIONS = 384


class LocalEmbedder:
    def __init__(self, cache_dir: Path, *, allow_cuda: bool = True):
        from tokenizers import Tokenizer

        self.device = "CPU"
        self.revision = REVISION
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
            self.revision = REVISION
            self.tokenizer = Tokenizer.from_file(self._load_cpu(cache_dir))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()

    def _load_cuda(self, cache_dir: Path) -> Path | None:
        import torch

        if not torch.cuda.is_available():
            return None
        from huggingface_hub import snapshot_download
        from transformers import AutoModel

        snapshot = cache_dir.parent / "checkpoints" / CUDA_MODEL / CUDA_REVISION
        weights = snapshot / "model.safetensors"
        if not weights.is_file() or weights.stat().st_size < 1024:
            snapshot = Path(snapshot_download(
                CUDA_MODEL, revision=CUDA_REVISION, token=False,
                allow_patterns=["config.json", "tokenizer.json", "model.safetensors"],
            ))
        self.model = AutoModel.from_pretrained(snapshot, local_files_only=True).to("cuda").eval()
        self.torch = torch
        self.device = "CUDA"
        self.revision = CUDA_REVISION
        return snapshot / "tokenizer.json"

    def _load_cpu(self, cache_dir: Path) -> str:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        cache = {"cache_dir": cache_dir, "revision": REVISION, "token": False}
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        bundled = cache_dir.parent / "checkpoints" / MODEL / REVISION
        weights = bundled / "model.onnx"
        tokenizer = bundled / "tokenizer.json"
        if not (weights.is_file() and weights.stat().st_size > 1024 and tokenizer.is_file()):
            weights = Path(hf_hub_download(MODEL, "model.onnx", **cache))
            tokenizer = Path(hf_hub_download(MODEL, "tokenizer.json", **cache))
        self.model = ort.InferenceSession(
            str(weights),
            sess_options=options, providers=["CPUExecutionProvider"],
        )
        return str(tokenizer)

    def encode(self, texts: list[str], *, normalize_embeddings: bool, progress=None) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            indices = order[start:start + batch_size]
            batch = self.tokenizer.encode_batch([texts[index] for index in indices])
            mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
            inputs = {
                "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
            }
            if self.device == "CUDA":
                torch = self.torch
                with torch.inference_mode():
                    tensors = {name: torch.as_tensor(value, device="cuda") for name, value in inputs.items()}
                    output = self.model(**tensors).last_hidden_state
                    weights = tensors["attention_mask"].unsqueeze(-1)
                    pooled = ((output * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)).cpu().numpy()
            else:
                output, = self.model.run(["last_hidden_state"], inputs)
                weights = mask[..., None].astype(np.float32)
                pooled = (output * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)
            vectors[indices] = pooled
            if progress:
                progress(start + len(indices))
        if normalize_embeddings:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-9)
        return vectors


class SemanticSetup:
    def __init__(self, legal: HybridIndex, cache_dir: Path):
        self.legal = legal
        self.cache_dir = cache_dir
        self.index: HybridIndex | None = None
        self.phase = "available"
        self.lock = Lock()
        self.device: str | None = None
        self.completed = 0
        self.cache_hit = False

    def status(self):
        with self.lock:
            return self._status()

    def _status(self):
        return {
            "phase": self.phase, "label": "MiniLM L6 v2 (English)", "download_mb": 90,
            "device": self.device, "completed": self.completed, "total": len(self.legal.chunks),
            "cache_hit": self.cache_hit,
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
        chunks = self.legal.chunks
        fingerprint = hashlib.sha256(f"minilm-mean-256-v1:{embedder.revision}".encode())
        for chunk in chunks:
            for value in (chunk.chunk_id, chunk.text):
                payload = value.encode("utf-8")
                fingerprint.update(len(payload).to_bytes(8, "big"))
                fingerprint.update(payload)
        key = fingerprint.hexdigest()
        path = self.cache_dir / f"legal-vectors-{embedder.device.lower()}.npz"
        try:
            with np.load(path, allow_pickle=False) as saved:
                if saved["fingerprint"].item() == key:
                    vectors = saved["vectors"]
                    if vectors.shape == (len(chunks), DIMENSIONS) and vectors.dtype == np.float32 and np.isfinite(vectors).all():
                        self._progress(len(chunks))
                        return vectors, True
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
        vectors = embedder.encode([chunk.text for chunk in chunks], normalize_embeddings=True, progress=self._progress)
        if chunks:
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
