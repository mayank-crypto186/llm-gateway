import numpy as np
import pytest

from app.embeddings import HashingEmbedder
from app.similarity import InMemoryVectorIndex


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=256)


@pytest.fixture
def index(embedder):
    idx = InMemoryVectorIndex(embedder.dim)
    prompts = {"reset": "how do I reset my password", "capital": "what is the capital of france",
               "docker": "install docker on ubuntu"}
    for key, text in prompts.items():
        idx.add(embedder.embed_sync([text])[0], payload=key)
    return idx


def test_empty_index_returns_nothing(embedder):
    assert InMemoryVectorIndex(embedder.dim).search(embedder.embed_sync(["anything"])[0]) == []


def test_exact_text_is_the_top_match_with_score_one(index, embedder):
    [m] = index.search(embedder.embed_sync(["what is the capital of france"])[0], k=1)
    assert m.payload == "capital" and m.score == pytest.approx(1.0, abs=1e-5)


def test_results_are_sorted_best_first(index, embedder):
    matches = index.search(embedder.embed_sync(["how do I reset my password"])[0], k=3)
    assert [m.payload for m in matches][0] == "reset"
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)


def test_threshold_filters_weak_matches(index, embedder):
    q = embedder.embed_sync(["completely unrelated gardening question"])[0]
    assert index.search(q, k=3, threshold=0.8) == []


def test_k_limits_results(index, embedder):
    assert len(index.search(embedder.embed_sync(["docker"])[0], k=2)) == 2


def test_dimension_mismatch_is_rejected(index):
    with pytest.raises(ValueError):
        index.add(np.zeros(10), "x")
    with pytest.raises(ValueError):
        index.search(np.zeros(10))


def test_len_counts_entries(index):
    assert len(index) == 3
