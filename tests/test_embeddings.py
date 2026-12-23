import numpy as np
import pytest

from app.embeddings import HashingEmbedder, create_embedder, l2_normalize


def test_vectors_are_normalized_and_have_the_right_shape():
    e = HashingEmbedder(dim=128)
    v = e.embed_sync(["hello world", "another prompt", ""])
    assert v.shape == (3, 128) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v[:2], axis=1), 1.0, atol=1e-5)
    assert np.all(v[2] == 0)                     # empty text gives a zero vector, not NaN


def test_same_text_gives_identical_vectors():
    e = HashingEmbedder()
    a, b = e.embed_sync(["How do I reset my password?"]), e.embed_sync(["How do I reset my password?"])
    assert np.allclose(a, b)


def test_casing_and_punctuation_do_not_matter():
    e = HashingEmbedder()
    v = e.embed_sync(["How do I reset my password?", "how do i RESET my password"])
    assert float(v[0] @ v[1]) > 0.99


def test_word_overlap_scores_higher_than_unrelated_text():
    e = HashingEmbedder()
    v = e.embed_sync(["write a python function to reverse a string",
                      "give me python code that reverses a string",
                      "why does it rain in the summer"])
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])


async def test_async_embed_matches_sync():
    e = HashingEmbedder()
    assert np.allclose(await e.embed(["a b c"]), e.embed_sync(["a b c"]))


def test_l2_normalize_handles_zero_rows():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.all(out[1] == 0)


def test_create_embedder():
    assert create_embedder("hashing").name == "hashing"
    with pytest.raises(ValueError):
        create_embedder("nonsense")
