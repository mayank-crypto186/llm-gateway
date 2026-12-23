from scripts.embedding_bench import load_pairs, recommend, sweep


def test_perfect_separation_reaches_f1_one_with_a_safe_threshold():
    scores = [0.95, 0.9, 0.88, 0.60, 0.55, 0.4]
    labels = [1, 1, 1, 0, 0, 0]
    rows = sweep(scores, labels)
    best = max(rows, key=lambda r: r["f1"])
    assert best["f1"] == 1.0 and best["fp"] == 0 and best["fn"] == 0
    rec = recommend(rows, min_precision=0.98)
    assert rec["recall"] == 1.0 and 0.60 < rec["threshold"] <= 0.88


def test_recommend_prefers_precision_over_recall():
    # a look-alike question scores 0.93, higher than one real paraphrase (0.85)
    scores = [0.97, 0.93, 0.85, 0.93, 0.5]
    labels = [1, 1, 1, 0, 0]
    rec = recommend(sweep(scores, labels), min_precision=0.98)
    assert rec["fp"] == 0
    assert rec["threshold"] > 0.93                  # must sit above the false positive, giving up recall
    assert rec["recall"] < 1.0


def test_recommend_returns_none_when_no_threshold_is_safe():
    scores = [0.6, 0.95]
    labels = [1, 0]                                 # the only paraphrase scores below the only non-paraphrase
    assert recommend(sweep(scores, labels), min_precision=0.98) is None


def test_sweep_counts_add_up():
    rows = sweep([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0])
    for r in rows:
        assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == 4


def test_starter_dataset_is_well_formed_and_balanced_enough():
    pairs = load_pairs("data/paraphrase_pairs.jsonl")
    assert len(pairs) >= 40
    assert {p["label"] for p in pairs} == {0, 1}
    assert all(p["a"].strip() and p["b"].strip() and p["a"] != p["b"] for p in pairs)
    assert sum(p["label"] for p in pairs) >= 15


def test_benchmark_runs_end_to_end_with_the_hashing_baseline():
    from scripts.embedding_bench import evaluate

    result = evaluate("hashing", load_pairs("data/paraphrase_pairs.jsonl"), 0.98, runs=5)
    assert result["dim"] == 512
    assert result["speed"]["p50_ms"] >= 0
    assert 0 <= result["best_f1"] <= 1
    assert len(result["worst_false_positives"]) == 3
