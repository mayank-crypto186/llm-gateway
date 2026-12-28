from pathlib import Path

import pytest

from scripts.dataset_tools import load, mine, norm, split, stats, validate
from app.embeddings import HashingEmbedder

DATA = Path(__file__).resolve().parents[1] / "data" / "paraphrase_pairs.jsonl"


def pair(a, b, label, category=None):
    p = {"a": a, "b": b, "label": label}
    if category:
        p["category"] = category
    return p


# ---------- the real dataset ----------

def test_real_dataset_is_valid_and_big_enough():
    pairs = load(str(DATA))
    errors, _ = validate(pairs)
    assert errors == []
    assert len(pairs) >= 150
    assert sum(p["label"] for p in pairs) >= 60
    assert sum(1 - p["label"] for p in pairs) >= 80


def test_real_dataset_covers_every_failure_category():
    cats = {p["category"] for p in load(str(DATA))}
    assert {"entity_swap", "number_change", "opposite", "time", "platform_language", "intent_change",
            "format_constraint", "scope_change", "unrelated", "rephrase", "typo"} <= cats


def test_real_split_has_no_text_in_both_sets():
    dev, test = split(load(str(DATA)))
    dev_texts = {norm(t) for p in dev for t in (p["a"], p["b"])}
    test_texts = {norm(t) for p in test for t in (p["a"], p["b"])}
    assert dev_texts.isdisjoint(test_texts)
    assert len(dev) + len(test) == len(load(str(DATA)))
    assert {p["label"] for p in test} == {0, 1}


# ---------- validate ----------

def test_valid_pairs_pass():
    errors, _ = validate([pair("How do I reset my password?", "I forgot my password, how do I reset it?", 1, "rephrase"),
                          pair("What is the capital of France?", "What is the capital of Spain?", 0, "entity_swap")])
    assert errors == []


@pytest.mark.parametrize("bad, fragment", [
    ({"a": "x", "b": "", "label": 1}, "missing or empty"),
    ({"a": "x y", "b": "z w", "label": 2}, "label must be 0 or 1"),
    ({"a": "Same text", "b": "same   text", "label": 1}, "identical"),
    ({"a": "a b c", "b": "a b d", "label": 0, "category": "rephrase"}, "paraphrase category but label is 0"),
    ({"a": "a b c", "b": "a b d", "label": 1, "category": "entity_swap"}, "different-meaning category but label is 1"),
])
def test_validate_catches_errors(bad, fragment):
    errors, _ = validate([bad])
    assert any(fragment in e for e in errors)


def test_duplicate_pairs_are_caught_in_either_order():
    errors, _ = validate([pair("alpha beta", "gamma delta", 0), pair("Gamma delta", "ALPHA beta", 0)])
    assert any("duplicate of line 1" in e for e in errors)


def test_suspicious_labels_produce_warnings_not_errors():
    _, warnings = validate([pair("What causes rain?", "Tips for woodworking beginners", 1, "rephrase")])
    assert any("share almost no words" in w for w in warnings)
    _, warnings = validate([pair("please reset my router now", "please reset my router now!", 0, "entity_swap")])
    assert any("nearly identical" in w for w in warnings)


def test_lopsided_balance_is_a_warning():
    pairs = [pair(f"question number {i} about topic a", f"something else entirely {i} regarding b", 0, "unrelated")
             for i in range(10)] + [pair("how do i bake bread", "ways to bake bread at home", 1, "rephrase")]
    _, warnings = validate(pairs)
    assert any("lopsided" in w for w in warnings)


# ---------- split ----------

def test_split_is_deterministic():
    pairs = load(str(DATA))
    assert split(pairs) == split(pairs)


def test_pairs_sharing_a_prompt_land_in_the_same_set():
    pairs = [pair("shared prompt", f"variant {i}", 0) for i in range(30)] + \
            [pair(f"other {i} one", f"other {i} two", 0) for i in range(30)]
    dev, test = split(pairs)
    in_dev = [p for p in dev if p["a"] == "shared prompt"]
    in_test = [p for p in test if p["a"] == "shared prompt"]
    assert (len(in_dev) == 30 and not in_test) or (len(in_test) == 30 and not in_dev)


def test_split_fraction_is_roughly_respected():
    pairs = [pair(f"left {i}", f"right {i}", i % 2) for i in range(400)]
    dev, test = split(pairs, test_fraction=0.3)
    assert 0.2 < len(test) / len(pairs) < 0.4


# ---------- mining ----------

def test_mine_returns_only_unlabeled_pairs_in_the_similarity_band():
    prompts = ["how do i reset my password", "how do i reset my router", "how do i reset my password please",
               "what is the capital of france"]
    known = {frozenset([norm("how do i reset my password"), norm("how do i reset my router")])}
    out = mine(prompts, HashingEmbedder(), known, low=0.3, high=0.99, limit=10)
    texts = {frozenset([p["a"], p["b"]]) for p in out}
    assert frozenset(["how do i reset my password", "how do i reset my router"]) not in texts     # already labeled
    assert frozenset(["how do i reset my password", "what is the capital of france"]) not in texts  # too different
    assert all(p["label"] is None and 0.3 <= p["similarity"] <= 0.99 for p in out)
    assert [p["similarity"] for p in out] == sorted((p["similarity"] for p in out), reverse=True)


def test_mine_respects_the_limit():
    prompts = [f"how do i reset my {x}" for x in ["password", "router", "phone", "laptop", "email", "account"]]
    assert len(mine(prompts, HashingEmbedder(), set(), low=0.0, high=1.0, limit=3)) == 3


def test_stats_summarizes_categories():
    text = stats([pair("a b", "c d", 1, "rephrase"), pair("e f", "g h", 0, "unrelated")])
    assert "2 pairs: 1 paraphrases, 1 different" in text and "| rephrase | 1 | 0 |" in text


@pytest.mark.parametrize("value", [False, True, 0.0, 1.0, "1", None])
def test_non_integer_labels(value):
    errors, _ = validate([pair("one", "two", value)])
    assert any("label must be" in err for err in errors)


@pytest.mark.parametrize("fraction", [-0.1, 0, 1, 1.1, float("nan"), float("inf")])
def test_invalid_test_fraction(fraction):
    with pytest.raises(ValueError, match="test_fraction"):
        split([], fraction)


def test_supplied_splits_match_complete_dataset():
    pairs = load(DATA)
    dev, test = split(pairs)
    assert dev == load(DATA.with_name("dev.jsonl"))
    assert test == load(DATA.with_name("test.jsonl"))
    assert validate(dev + test)[0] == []
    assert len(validate(pairs)[1]) == 5


def test_transitive_prompt_group_is_indivisible():
    chain = [pair("A", "B", 0), pair("c", "D", 0), pair(" b ", " C ", 0)]
    dev, test = split(chain)
    assert sorted([len(dev), len(test)]) == [0, 3]
    assert validate(chain + chain[:1])[0] == ["line 4: duplicate of line 1"]


def test_mining_deduplicates_normalized_candidates_and_known_pairs():
    prompts = ["First  prompt", "first prompt", "FIRST  PROMPT", "second", "Second", "third"]
    known = {frozenset([" SECOND ", "First   Prompt"])}
    rows = mine(prompts, HashingEmbedder(), known, 0, 1, 10)
    assert sorted((r["a"], r["b"]) for r in rows) == [
        ("First  prompt", "third"), ("second", "third"),
    ]
    assert mine(prompts, HashingEmbedder(), known, 0, 1, 1) == rows[:1]


def test_mining_rejects_normalized_self_pairs_before_embedding():
    assert mine(["Foo bar", "FOO   BAR", " foo bar "], None, set(), 0, 1, 5) == []
