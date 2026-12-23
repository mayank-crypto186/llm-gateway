"""Text embeddings for the semantic cache.

An embedder turns a prompt into a vector so that prompts with the same MEANING land close together. Two prompts
are "the same question" when their cosine similarity is above a threshold (chosen with evidence on Day 4).

Choices (benchmark them with scripts/embedding_bench.py):
  fastembed:<model>   local ONNX model, small install, no network hop        <- recommended starting point
  st:<model>          sentence-transformers (PyTorch), big install, same idea
  hashing             no model at all; a weak baseline used by tests and CI

Why local and not a provider embeddings API: the gateway would pay a network round trip (and a possible failure)
on EVERY request, hits and misses alike, and would depend on the very providers it is meant to protect users from.

Embedding is CPU work, so the async method runs it in a thread (`asyncio.to_thread`) and never blocks the event
loop that is serving other requests.
"""
import asyncio
import re
import zlib

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so cosine similarity is just a dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class BaseEmbedder:
    name: str
    dim: int

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    async def embed(self, texts: list[str]) -> np.ndarray:
        return await asyncio.to_thread(self.embed_sync, texts)


_STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "do", "does", "i", "me", "my", "you", "it",
              "and", "or", "for", "how", "what", "can", "your", "this", "that", "with"}


class HashingEmbedder(BaseEmbedder):
    """Bag of words and word pairs hashed into a fixed-size vector. No model, no download, deterministic.

    It only captures word overlap, not meaning, so it is a BASELINE: it shows what a real model must beat, and it
    lets tests and CI run without downloading anything.
    """

    def __init__(self, dim: int = 512):
        self.name = "hashing"
        self.dim = dim

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for f in features:
                h = zlib.crc32(f.encode())
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return l2_normalize(out)


class FastEmbedEmbedder(BaseEmbedder):
    """Local ONNX embeddings via the `fastembed` package (pip install fastembed)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding          # imported lazily: only needed if this embedder is used

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name)
        self.dim = int(self.embed_sync(["dimension probe"]).shape[1])

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


class SentenceTransformerEmbedder(BaseEmbedder):
    """PyTorch sentence-transformers (pip install sentence-transformers). Heavier install than fastembed."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.asarray(self._model.encode(texts, convert_to_numpy=True), dtype=np.float32))


def create_embedder(spec: str) -> BaseEmbedder:
    """spec: 'hashing', 'fastembed:<model>' or 'st:<model>' (model part optional)."""
    kind, _, model = spec.partition(":")
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model) if model else FastEmbedEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder spec: {spec!r} (use hashing, fastembed:<model> or st:<model>)")
