"""In-memory vector index: the prototype for the semantic cache lookup.

Brute-force cosine search over a numpy matrix. Fine for the first few thousand cached prompts (a search over
10,000 vectors of 384 numbers is a single matrix-vector product, around a millisecond). Day 2 decides where the
vectors really live (Redis vector search or pgvector) so they are shared between gateway instances and survive
restarts; this class defines the behavior that storage has to match.

Vectors must be L2-normalized (embedders already do this), so cosine similarity = dot product.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Match:
    score: float            # cosine similarity, 1.0 = same direction
    payload: Any            # whatever was stored with the vector (e.g. the cached response id)
    index: int


class InMemoryVectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._payloads: list[Any] = []

    def __len__(self) -> int:
        return len(self._payloads)

    def add(self, vector: np.ndarray, payload: Any) -> int:
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if vector.shape[1] != self.dim:
            raise ValueError(f"expected a {self.dim}-dimensional vector, got {vector.shape[1]}")
        self._vectors = np.vstack([self._vectors, vector])
        self._payloads.append(payload)
        return len(self._payloads) - 1

    def search(self, vector: np.ndarray, k: int = 1, threshold: float = 0.0) -> list[Match]:
        """Top-k most similar entries with score >= threshold, best first."""
        if not self._payloads:
            return []
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            raise ValueError(f"expected a {self.dim}-dimensional vector, got {vector.shape[0]}")
        scores = self._vectors @ vector
        order = np.argsort(-scores)[:k]
        return [Match(float(scores[i]), self._payloads[i], int(i)) for i in order if scores[i] >= threshold]
