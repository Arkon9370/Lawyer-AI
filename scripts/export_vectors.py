"""Embed the bundled legal library, so a new checkout can use semantic search
without spending minutes on a CPU. Run it after rebuilding the legal index.

    python -m scripts.export_vectors
"""
from __future__ import annotations

import numpy as np

from core.config import load_config
from ingest import index_path, load_index
from rag.hybrid import embedding_passages
from rag.semantic import RECIPE, LocalEmbedder, _fingerprint, shipped_vectors


def main() -> None:
    config = load_config()
    index = load_index(index_path(config.index_dir / "legal", "legal_global"))
    texts = embedding_passages(index.chunks)[1]
    vectors = LocalEmbedder(config.models_dir / "embeddings").encode(texts, normalize_embeddings=True)
    output = shipped_vectors(config.index_dir)
    np.savez_compressed(output, fingerprint=_fingerprint(texts, RECIPE), vectors=vectors.astype(np.float16))
    print(f"Saved {len(texts)} embeddings to {output}")


if __name__ == "__main__":
    main()
