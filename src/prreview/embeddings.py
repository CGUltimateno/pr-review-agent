"""Embedding backends.

The vector store only needs something with `embed(list[str]) -> list[list[float]]`,
so backends are interchangeable.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local embedding model. Downloads the model on first use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder.

    Not semantically smart, but needs no model download. Used in tests and
    for running offline. Texts that share identifiers end up close together.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _split_identifiers(text):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


def _split_identifiers(text: str) -> list[str]:
    """snake_case and camelCase names become separate lowercase words."""
    words: list[str] = []
    for tok in _TOKEN.findall(text):
        for part in tok.split("_"):
            words.extend(w.lower() for w in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", part))
    return words


def get_embedder(name: str = "sentence-transformers") -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder: {name}")
