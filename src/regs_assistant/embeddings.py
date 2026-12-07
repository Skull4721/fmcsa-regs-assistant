"""Optional dense retrieval behind a small interface.

The default build runs with no embedder. ``HashingEmbedder`` is a dependency-free,
deterministic baseline (hashed character trigrams); it helps with spelling variants but is
not semantic. ``SentenceTransformerEmbedder`` is used only if the package and model are
already available locally; nothing is downloaded automatically.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HashingEmbedder:
    name = "hashing-trigram"

    def __init__(self, dims: int = 512) -> None:
        self.dims = dims

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        t = " ".join(text.lower().split())
        for i in range(len(t) - 2):
            h = int.from_bytes(hashlib.blake2b(t[i : i + 3].encode(), digest_size=4).digest(), "big")
            v[h % self.dims] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:  # pragma: no cover - needs a locally cached model
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name, local_files_only=True)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.encode(texts, normalize_embeddings=True)]


def embedder_from_name(name: str | None) -> Embedder | None:
    """Build an embedder from config. Returns None (BM25 only) when disabled or unavailable."""
    if not name or name.lower() in {"none", "off", "bm25"}:
        return None
    if name.lower() == "hashing":
        return HashingEmbedder()
    if name.lower().startswith("sentence-transformers"):
        model = name.split(":", 1)[1] if ":" in name else "all-MiniLM-L6-v2"
        try:  # pragma: no cover - depends on local environment
            return SentenceTransformerEmbedder(model)
        except Exception:  # noqa: BLE001 - missing package or model: fall back to BM25
            return None
    raise ValueError(f"unknown embedder {name!r}")
