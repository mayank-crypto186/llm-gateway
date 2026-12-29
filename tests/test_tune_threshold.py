import csv
import json

from scripts import embedding_bench as bench, tune_threshold as tune

import numpy as np
import pytest

from scripts.tune_threshold import (choose_model, first_zero_fp_threshold, render_report, run_tuning, wilson)


class TableEmbedder:
    """Looks vectors up in a table built so every pair has exactly the cosine similarity we chose."""

    dim = 64

    def __init__(self, name, table, delay_s=0.0):
        self.name, self.table, self.delay_s = name, table, delay_s

    def embed_sync(self, texts):
        return np.stack([self.table[t] for t in texts]).astype(np.float32)


def make_world(n_para, n_diff, para_cos, diff_cos, seed):
    """Build labeled pairs and a text->vector table with the requested cosine for each pair."""
    rng = np.random.default_rng(seed)
    pairs, table = [], {}
    specs = [(1, c) for c in np.linspace(*para_cos, n_para)] + [(0, c) for c in np.linspace(*diff_cos, n_diff)]
    for i, (label, c) in enumerate(specs):
        base = rng.normal(size=64)
        base /= np.linalg.norm(base)
        other = rng.normal(size=64)
        other -= other @ base * base
        other /= np.linalg.norm(other)
        a, b = f"seed{seed} pair{i} first", f"seed{seed} pair{i} second"
        table[a], table[b] = base, c * base + np.sqrt(1 - c * c) * other
        pairs.append({"a": a, "b": b, "label": label,
                      "category": "rephrase" if label else "entity_swap"})
    return pairs, table


def factory_for(table_by_model):
    def factory(spec):
        table, delay = table_by_model[spec]
        return TableEmbedder(spec, table, delay)
    return factory


def run(models, dev, test, factory, **kw):
    defaults = dict(min_precision=0.98, max_p95_ms=50, margin=0.01, runs=3)
    defaults.update(kw)
    # Synthetic worlds have their own holdout. Identity tests call run_tuning directly.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tune, "reviewed_test", lambda: test)
        patch.setattr(tune, "CANONICAL_TEST_SHA256", tune.dataset_fingerprint(test))
        return run_tuning(models, dev, test, factory=factory, **defaults)


@pytest.fixture
def separable():
    """Paraphrases score 0.88..0.99 and different questions 0.30..0.80, so a good threshold exists."""
    dev, t1 = make_world(30, 40, (0.88, 0.99), (0.30, 0.80), seed=1)
    test, t2 = make_world(15, 20, (0.88, 0.99), (0.30, 0.80), seed=2)
    return dev, test, {**t1, **t2}


# ---------- statistics ----------

def test_wilson_interval_for_zero_errors_is_not_zero():
    lo, hi = wilson(0, 24)
    assert lo == 0.0 and 0.10 < hi < 0.20            # "0 of 24" still allows an error rate of roughly 14%


def test_wilson_interval_contains_the_estimate():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    assert wilson(0, 0) == (0.0, 1.0)


def test_more_data_gives_a_tighter_interval():
    narrow, wide = wilson(50, 100), wilson(5, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


# ---------- the full method ----------

def test_a_good_model_is_chosen_checked_on_test_and_passes(separable):
    dev, test, table = separable
    o = run(["good"], dev, test, factory_for({"good": (table, 0)}))
    assert o["winner"]["model"] == "good"
    assert 0.80 < o["threshold"] < 0.95
    assert o["test"]["at_threshold"]["fp"] == 0
    assert o["passed"] is True
    assert o["test_fpr_ci"][1] > 0                      # an upper bound exists even with zero false positives


def test_the_margin_raises_the_threshold(separable):
    dev, test, table = separable
    f = factory_for({"good": (table, 0)})
    plain = run(["good"], dev, test, f, margin=0.0)["threshold"]
    safer = run(["good"], dev, test, f, margin=0.03)["threshold"]
    assert safer == pytest.approx(plain + 0.03, abs=1e-9)


def test_the_better_model_wins(separable):
    dev, test, table = separable
    weak_dev, weak_t1 = make_world(30, 40, (0.60, 0.99), (0.30, 0.95), seed=1)      # overlapping scores
    weak_test, weak_t2 = make_world(15, 20, (0.60, 0.99), (0.30, 0.95), seed=2)
    o = run(["weak", "good"], dev, test, factory_for({"good": (table, 0), "weak": ({**weak_t1, **weak_t2}, 0)}))
    # both embedders are evaluated on the same (dev, test) texts; the weak table has different vectors for them
    assert o["winner"]["model"] == "good"
    results = {r["model"]: r for r in o["dev_results"]}
    assert results["good"]["recommended"]["recall"] >= (results["weak"]["recommended"] or {"recall": 0})["recall"] - 1e-9


def test_no_model_meets_the_target_means_do_not_enable_the_cache():
    dev, t1 = make_world(20, 30, (0.70, 0.95), (0.60, 0.99), seed=3)       # look-alikes outscore real paraphrases
    test, t2 = make_world(10, 15, (0.70, 0.95), (0.60, 0.99), seed=4)
    o = run(["bad"], dev, test, factory_for({"bad": ({**t1, **t2}, 0)}))
    assert o["winner"] is None and o["test"] is None
    assert "should not be enabled yet" in render_report(o)


@pytest.fixture
def controlled_latency(monkeypatch):
    def measure(model, texts, runs):
        return {"p50_ms": model.delay_s * 1000, "p95_ms": model.delay_s * 1000}
    monkeypatch.setattr(bench, "time_embedder", measure)


def test_slow_models_are_excluded_by_the_latency_budget(separable, controlled_latency):
    dev, test, table = separable
    f = factory_for({"fast": (table, 0), "slow": (table, 0.06)})
    o = run(["slow", "fast"], dev, test, f, max_p95_ms=20)
    assert o["winner"]["model"] == "fast"
    assert run(["slow"], dev, test, f, max_p95_ms=20)["winner"] is None


def test_ties_go_to_the_faster_model(separable, controlled_latency):
    dev, test, table = separable
    f = factory_for({"fast": (table, 0), "slow": (table, 0.03)})
    assert run(["slow", "fast"], dev, test, f, max_p95_ms=50)["winner"]["model"] == "fast"


def test_choose_model_returns_none_for_no_candidates():
    assert choose_model([], 50) is None
    assert choose_model([{"recommended": None, "speed": {"p95_ms": 1}}], 50) is None


def test_missing_optional_packages_are_reported_not_fatal(separable):
    dev, test, table = separable

    def factory(spec):
        if spec == "needs-package":
            raise ImportError("No module named 'fastembed'")
        return TableEmbedder(spec, table)

    o = run(["needs-package", "good"], dev, test, factory)
    assert o["winner"]["model"] == "good"
    assert any("fastembed" in s for s in o["skipped"])


def test_first_zero_fp_threshold(separable):
    dev, test, table = separable
    o = run(["good"], dev, test, factory_for({"good": (table, 0)}))
    zero = first_zero_fp_threshold(o["winner"]["sweep"])
    assert zero is not None and zero <= o["winner"]["recommended"]["threshold"]


# ---------- report ----------

def test_report_contains_every_section_and_the_settings(separable):
    dev, test, table = separable
    report = render_report(run(["good"], dev, test, factory_for({"good": (table, 0)})))
    for part in ["# Semantic cache: model and threshold tuning", "## 1. Models compared", "## 2. Choice",
                 "## 3. Held-out test result", "95% interval", "## 4. Settings for the gateway",
                 "SEMANTIC_CACHE_MODEL=good", "SEMANTIC_CACHE_THRESHOLD=", "PASS", "| category |"]:
        assert part in report


def test_failed_held_out_precision_omits_settings(separable):
    dev, test, table = separable
    # Force one negative TEST pair to match without changing DEV scores.
    table[test[-1]["b"]] = table[test[-1]["a"]]
    outcome = run(["good"], dev, test, factory_for({"good": (table, 0)}))
    assert outcome["winner"]["model"] == "good"
    assert 0 < outcome["test"]["at_threshold"]["precision"] < outcome["min_precision"]
    report = render_report(outcome)
    assert "Held-out validation failed" in report
    assert "Semantic cache reuse must remain disabled" in report
    assert "Settings for the gateway" not in report
    assert "SEMANTIC_CACHE_MODEL" not in report
    assert "SEMANTIC_CACHE_THRESHOLD" not in report


def test_report_lists_false_positives_when_they_exist():
    dev, t1 = make_world(30, 40, (0.88, 0.99), (0.30, 0.80), seed=5)
    # one look-alike in the test set scores above any sensible threshold
    test, t2 = make_world(15, 20, (0.88, 0.99), (0.30, 0.80), seed=6)
    test[-1]["category"] = "number_change"
    rng = np.random.default_rng(0)
    a, b = test[-1]["a"], test[-1]["b"]
    v = t2[a]
    other = rng.normal(size=64)
    other -= other @ v * v
    other /= np.linalg.norm(other)
    t2[b] = 0.995 * v + np.sqrt(1 - 0.995 ** 2) * other
    o = run(["m"], dev, test, factory_for({"m": ({**t1, **t2}, 0)}))
    assert o["test"]["at_threshold"]["fp"] == 1
    report = render_report(o)
    assert "False positives on the test set" in report and "[number_change]" in report


def test_unrounded_recall_beats_speed():
    def result(recall, latency):
        return {"recommended": {"recall": recall}, "speed": {"p95_ms": latency}}
    better = result(0.804, 50)
    assert choose_model([result(0.801, 1), better, result(0.9, 50.01)], 50) is better
    assert choose_model([result(0, 1)], 50) is None


def test_test_only_scored_once_at_exact_margin(monkeypatch, separable):
    dev, test, table = separable
    calls = []
    for name in ("sweep", "recommend", "time_embedder", "pair_scores"):
        original = getattr(bench, name)

        def spy(*args, func=original, label=name, **kwargs):
            calls.append(label)
            if label == "time_embedder":
                assert set(args[1]) == bench._prompts(dev)
            if label == "pair_scores" and args[1] is dev:
                return [0.875] * 30 + [0.5] * 40
            if label == "pair_scores" and args[1] is test:
                return [0.872] * 15 + [0.874] * 20
            return func(*args, **kwargs)
        monkeypatch.setattr(bench, name, spy)
    monkeypatch.setattr(bench, "print_report", lambda *_: pytest.fail("unexpected report"))
    o = run(["good"], dev, test, factory_for({"good": (table, 0)}), margin=0.003)
    assert calls == ["pair_scores", "time_embedder", "sweep", "recommend", "pair_scores"]
    assert o["threshold"] == 0.873
    result = o["test"]
    assert not {"recommended", "sweep", "best_f1", "speed"} & result.keys()
    assert result["at_threshold"]["fn"] == len(result["missed_pairs"]) == 15
    assert result["at_threshold"]["fp"] == len(result["false_positive_pairs"]) == 20
    report = render_report(o)
    assert "good at 0.873" in report and "FAIL" in report
    assert "SEMANTIC_CACHE_" not in report
    assert "0.872 [rephrase]" in report and test[14]["b"] in report
    assert "0.874 [entity_swap]" in report and test[-1]["a"] in report


@pytest.mark.parametrize("args", [
    {"max_p95_ms": 51}, {"min_precision": .97}, {"min_precision": -0.01}, {"min_precision": 1.1}, {"min_precision": float("nan")},
    {"max_p95_ms": 0}, {"max_p95_ms": float("inf")}, {"max_p95_ms": True},
    {"margin": -0.001}, {"margin": 1.1}, {"margin": float("nan")},
    {"runs": True}, {"runs": 0}, {"runs": 1.5},
])
def test_invalid_settings_before_embedding(separable, args):
    dev, test, _ = separable
    with pytest.raises(ValueError):
        run(["m"], dev, test, lambda _: pytest.fail("model started"), **args)


def test_normalized_overlap_before_embedding(separable):
    dev, test, _ = separable
    test[0]["b"] = "  " + dev[-1]["a"].upper().replace(" ", "   ")
    with pytest.raises(ValueError, match="overlap"):
        run(["m"], dev, test, lambda _: pytest.fail("model started"))


@pytest.mark.parametrize("invalid", [[], [{"a": "one", "b": "two", "label": True}],
                                      [{"a": "one", "b": "two", "label": 1}]])
def test_validate_both_splits_first(separable, invalid):
    dev, test, _ = separable
    for left, right in [(dev, invalid), (invalid, test)]:
        with pytest.raises(ValueError):
            run(["m"], left, right, lambda _: pytest.fail("model started"))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1.1, -1.1, True, "0.7", 1j])
def test_invalid_test_scores_still_rejected(monkeypatch, separable, bad):
    dev, test, table = separable
    score = bench.pair_scores
    monkeypatch.setattr(bench, "pair_scores", lambda e, p: [bad] * len(p) if p is test else score(e, p))
    with pytest.raises(ValueError, match="scores"):
        run(["m"], dev, test, factory_for({"m": (table, 0)}))


@pytest.mark.parametrize("scores", [[], [0.8], np.ones((35, 1))])
def test_malformed_test_shape(monkeypatch, separable, scores):
    dev, test, table = separable
    score = bench.pair_scores
    monkeypatch.setattr(bench, "pair_scores", lambda e, p: scores if p is test else score(e, p))
    with pytest.raises(ValueError):
        run(["m"], dev, test, factory_for({"m": (table, 0)}))


def test_margin_cap_and_undefined_precision(monkeypatch, separable):
    dev, test, table = separable
    monkeypatch.setattr(bench, "pair_scores",
                        lambda e, p: [1] * 30 + [0.99] * 40 if p is dev else [0.999] * len(p))
    o = run(["m"], dev, test, factory_for({"m": (table, 0)}))
    assert o["threshold"] == 1 and o["capped"]
    assert o["test"]["at_threshold"]["precision"] is None and not o["passed"]
    report = render_report(o)
    assert "undefined" in report and "FAIL" in report and "14%" in report
    assert "m at 1.0" in report and "SEMANTIC_CACHE_" not in report


def test_missing_dependency_cli_writes_no_settings(tmp_path, monkeypatch):
    def unavailable(spec):
        raise ImportError("optional model missing")

    monkeypatch.setattr("app.embeddings.create_embedder", unavailable)
    path = tmp_path / "report.md"
    assert tune.main(["--models", "missing", "--out", str(path)]) == 1
    report = path.read_text(encoding="utf8")
    assert "the semantic cache should not be enabled yet" in report
    assert "optional model missing" in report and "SEMANTIC_CACHE_" not in report


@pytest.mark.parametrize("positive, negative, target, reason", [
    ([0.805, 0.805], 0.2, 0.98, "undefined precision"),
    ([0.805, 0.805], 0.9, 0.98, "zero recall"),
    ([0.805, 0.95], 0.9, 0.98, "precision below target"),
    ([0.805, 0.95], 0.2, 0.98, None),
])
def test_exact_final_dev_gate(monkeypatch, separable, positive, negative, target, reason):
    _, test, table = separable
    # 50/51 qualifies initially even with a false positive at the 98% gate.
    dev, more = make_world(50, 40, (.88, .99), (.3, .8), seed=3)
    table.update(more)
    calls = []
    original = tune.evaluate

    def track(model, pairs, *args, **kwargs):
        calls.append(("dev" if pairs is dev else "test", kwargs.get("threshold")))
        return original(model, pairs, *args, **kwargs)

    def scores(embedder, pairs):
        if pairs is dev:
            return positive + [0.805] * 48 + [negative] + [0.1] * 39
        assert reason is None, "TEST scored after a failed DEV check"
        return [0.95] * 15 + [0.1] * 20

    monkeypatch.setattr(tune, "evaluate", track)
    monkeypatch.setattr(bench, "pair_scores", scores)
    outcome = run(["m"], dev, test, factory_for({"m": (table, 0)}), min_precision=target)
    assert outcome["dev_results"][0]["recommended"]["threshold"] == 0.8
    assert calls[:2] == [("dev", None), ("dev", 0.81)]
    report = render_report(outcome)
    if reason:
        assert len(calls) == 2
        assert outcome["winner"] is None
        assert outcome["test"] is None and not outcome["passed"]
        assert reason in report and "TEST was not evaluated" in report
        assert "SEMANTIC_CACHE_" not in report
    else:
        assert calls[2:] == [("test", 0.81)]
        assert outcome["winner"]["recommended"]["threshold"] == 0.8
        assert outcome["passed"] and outcome["final_dev"]["recall"] == 1 / 50
        assert "SEMANTIC_CACHE_THRESHOLD=0.81" in report


@pytest.mark.parametrize("leader, runner, selected, test_passes", [
    (0.805, 0.917, "runner", True),
    (0.807, 0.917, "leader", True),
    (0.805, 0.915, None, False),
    (0.807, 0.917, "leader", False),
])
def test_ranked_dev_fallback(monkeypatch, separable, leader, runner, selected, test_passes):
    dev, test, table = separable
    calls = []
    original = tune.evaluate

    def track(model, pairs, *args, **kwargs):
        calls.append((model, "DEV" if pairs is dev else "TEST", kwargs.get("threshold")))
        return original(model, pairs, *args, **kwargs)

    def scores(embedder, pairs):
        if pairs is test:
            assert embedder.name == selected
            return [0.99] * 15 + [0.1 if test_passes else 0.99] * 20
        # The leader has 30/30 initial recall; the runner has 29/30.
        positives = [leader] * 30 if embedder.name == "leader" else [runner] * 29 + [0.1]
        return positives + [0.4] * 40

    monkeypatch.setattr(tune, "evaluate", track)
    monkeypatch.setattr(bench, "pair_scores", scores)
    models = ["runner", "leader"]
    result = run(models, dev, test, factory_for({m: (table, 0) for m in models}), margin=0.006)
    expected = [("runner", "DEV", None), ("leader", "DEV", None), ("leader", "DEV", 0.806)]
    expected.append(("runner", "DEV", 0.916))
    if selected:
        expected.append((selected, "TEST", 0.806 if selected == "leader" else 0.916))
        assert result["winner"]["model"] == selected
    else:
        assert result["winner"] is result["test"] is result["threshold"] is None
        assert [r["model"] for r in result["rejected"]] == ["leader", "runner"]
        assert "No model qualified" in render_report(result)
    assert calls == expected
    assert result["passed"] is test_passes
    assert ("SEMANTIC_CACHE_" in render_report(result)) is test_passes


def test_candidate_order_preserves_small_recall_differences_and_breaks_ties_by_p95():
    def candidate(recall, latency):
        return {"recommended": {"recall": recall}, "speed": {"p95_ms": latency}}

    fast = candidate(0.8001, 1)
    leader = candidate(0.8002, 40)
    tied = candidate(0.8002, 50)
    slow = candidate(1, 51)
    assert tune._ranked_candidates([fast, tied, slow, leader], 50) == [leader, tied, fast]


def test_canonical_and_renamed_reformatted_test(tmp_path):
    dev = bench.load_pairs("data/dev.jsonl")
    test = bench.load_pairs("data/test.jsonl")
    copy = tmp_path / "alternate.jsonl"
    copy.write_bytes(bench.HELD_OUT.read_bytes())
    for rows in (test, bench.load_pairs(copy)):
        assert tune.dataset_fingerprint(rows) == tune.CANONICAL_TEST_SHA256
    copy.write_text("\n".join(json.dumps(dict(reversed(list(p.items()))), separators=(",", ":"))
                              for p in test), encoding="utf-8")
    calls = []

    def unavailable(spec):
        calls.append(spec)
        raise ImportError("synthetic")

    run_tuning(["m"], dev, bench.load_pairs(copy), factory=unavailable)
    assert calls == ["m"]


@pytest.mark.parametrize("change", ["dev", "label", "a", "b", "category", "note", "drop"])
def test_substituted_test_rejected_before_initialization(change, tmp_path):
    test = bench.load_pairs("data/test.jsonl")
    if change == "dev":
        test = bench.load_pairs("data/dev.jsonl")
    elif change == "drop":
        test.pop()
    elif change == "label":
        test[0]["label"] = 1 - test[0]["label"]
        assert tune.dataset_fingerprint(test) != tune.CANONICAL_TEST_SHA256
        test[0]["category"] = "rephrase" if test[0]["label"] else "entity_swap"
    elif change == "category":
        test[0]["category"] = "replacement" if not test[0]["label"] else "casual_formal"
    else:
        test[0][change] = "replacement"
    alternate = tmp_path / "test.jsonl"
    alternate.write_text("\n".join(map(json.dumps, test)), encoding="utf-8")
    dev, _ = make_world(2, 2, (0.9, 1), (0.1, 0.3), seed=99)
    with pytest.raises(ValueError, match="fingerprint"):
        run_tuning(["m"], dev, bench.load_pairs(alternate),
                   factory=lambda _: pytest.fail("initialized before identity check"))


def test_rank_after_margin_not_before(monkeypatch, separable):
    dev, test, table = separable
    seen = []

    def score(embedder, pairs):
        if pairs is test:
            seen.append(embedder.name)
            return [.98] * 15 + [.1] * 20
        if embedder.name == "early":
            return [.805] * 29 + [.95] + [.1] * 40
        return [.939] * 29 + [.1] * 41

    monkeypatch.setattr(bench, "pair_scores", score)
    result = run(["early", "late"], dev, test, factory_for({"early": (table, 0), "late": (table, 0)}), margin=.006)
    assert seen == ["late"]
    assert result["winner"]["model"] == "late"
    assert result["dev_results"][0]["final_dev"]["recall"] == 1 / 30


@pytest.mark.parametrize("suffix", ["csv", "json", "jsonl"])
def test_pair_formats(tmp_path, suffix):
    rows = bench.reviewed_test()
    path = tmp_path / ("copy." + suffix)
    with path.open("w", encoding="utf8", newline="") as handle:
        if suffix == "csv":
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        elif suffix == "json":
            json.dump({"pairs": rows}, handle)
        else:
            for row in rows:
                print(json.dumps(row), file=handle)
    assert tune.read_pairs(path) == rows


def test_identity_policy():
    rows = bench.reviewed_test()
    changed = rows.copy()
    changed[0] = dict(rows[0], a="  " + rows[0]["a"].upper())
    assert tune.dataset_fingerprint(changed) == tune.CANONICAL_TEST_SHA256
    changed[0] = dict(rows[0], a=rows[0]["b"], b=rows[0]["a"])
    assert tune.dataset_fingerprint(changed) != tune.CANONICAL_TEST_SHA256
    assert tune.dataset_fingerprint(rows[::-1]) != tune.CANONICAL_TEST_SHA256


def test_evidence_screen():
    def check(pos=100, neg=268, hard=10, fp=0):
        return tune.evidence(dict(at_threshold=dict(tp=pos, tn=neg-fp, fp=fp, fn=0),
                                  hard_negatives=hard))
    assert check()["sufficient"] and check()["fpr_upper"] <= .01
    for weak in [check(99), check(neg=267), check(hard=9), check(fp=1)]:
        assert not weak["sufficient"]


def test_gateway_input_path(monkeypatch):
    seen = []
    original = bench.vector_literal

    def observe(vector, dim):
        seen.append(dim)
        return original(vector, dim)

    monkeypatch.setattr(bench, "vector_literal", observe)
    model = TableEmbedder("m", {"A B": np.ones(64), "c": np.ones(64) * 2})
    assert bench.pair_scores(model, [{"a": " A  B ", "b": "c"}])[0] == pytest.approx(1)
    assert seen == [64, 64]
    for value in [np.zeros(64), np.ones(63), np.ones((1, 64)), np.full(64, np.nan)]:
        model.table["c"] = value
        with pytest.raises(ValueError):
            bench.pair_scores(model, [{"a": "A B", "b": "c"}])


@pytest.fixture
def exported(tmp_path, monkeypatch):
    dev = tune.read_pairs("data/dev.jsonl")
    test = bench.reviewed_test()
    directory = tmp_path / "scores"
    monkeypatch.setattr(bench, "pair_scores", lambda e, p: [.979 if r["label"] else .2 for r in p])
    result = run_tuning(["hashing"], dev, test, runs=2, margin=.006, scores_out=directory)
    assert result["passed"] and not result["test_evidence"]["sufficient"]
    return dict(models=["hashing"], dev_pairs=dev, test_pairs=test, runs=2, margin=.006, dimensions=[512],
                scores_in=directory, factory=lambda _: pytest.fail("initialized during replay"))


@pytest.mark.parametrize("fields,cell", [
    ({}, ""), ({"note": ""}, ""), ({"note": None}, ""),
    ({"note": '  exact, "text"\nnext  '}, '  exact, "text"\nnext  '),
])
def test_note_export_replay_preserves_identity(tmp_path, monkeypatch, fields, cell):
    dev = tune.read_pairs("data/dev.jsonl")
    dev[0].pop("note", None)
    dev[0].update(fields)
    original = json.dumps(dev)
    fingerprint = tune.dataset_fingerprint(dev)
    directory = tmp_path / "scores"
    monkeypatch.setattr(bench, "pair_scores", lambda e, p: [.979 if r["label"] else .2 for r in p])
    args = dict(models=["hashing"], dev_pairs=dev, test_pairs=bench.reviewed_test(), margin=.006)
    live = run_tuning(**args, scores_out=directory)
    with (directory / "dev-0.csv").open(encoding="utf8", newline="") as handle:
        assert next(csv.DictReader(handle))["note"] == cell
    replay = run_tuning(**args, scores_in=directory, dimensions=[512],
                        factory=lambda _: pytest.fail("model initialized during replay"))
    assert replay["passed"] and replay["final_dev"] == live["final_dev"]
    assert json.dumps(dev) == original
    assert tune.dataset_fingerprint(dev) == fingerprint
    if fields == {"note": None}:
        dev[0]["note"] = ""
        with pytest.raises(ValueError, match="metadata"):
            run_tuning(**args, scores_in=directory, dimensions=[512])


@pytest.mark.parametrize("note", [True, False, 0, 1.5, [], {}])
def test_invalid_notes_rejected_before_embedding(tmp_path, note):
    dev = tune.read_pairs("data/dev.jsonl")
    test = bench.reviewed_test()
    dev[-1]["note"] = note
    for suffix, body in [("json", json.dumps(dev)), ("jsonl", "\n".join(map(json.dumps, dev)))]:
        path = tmp_path / ("pairs." + suffix)
        path.write_text(body, encoding="utf8")
        with pytest.raises(ValueError, match="note must be a string or null"):
            tune.read_pairs(path)

    def forbidden(_):
        pytest.fail("initialized before note validation")

    for threshold in (None, .9):
        with pytest.raises(ValueError, match="note must be a string or null"):
            bench.evaluate("hashing", dev, .98, 1, threshold=threshold, factory=forbidden)
    with pytest.raises(ValueError, match="note must be a string or null"):
        run_tuning(["hashing"], dev, test, factory=forbidden)
    test[-1]["note"] = note
    with pytest.raises(ValueError, match="note must be a string or null"):
        run_tuning(["hashing"], dev[:-1], test, factory=forbidden)


def test_replay_and_canonical_integrity(exported, monkeypatch, tmp_path):
    result = run_tuning(**exported)
    assert result["passed"] and result["replayed"]
    assert result["test"]["at_threshold"]["fp"] == 0
    altered = tmp_path / "changed.jsonl"
    altered.write_bytes(bench.HELD_OUT.read_bytes() + b" ")
    monkeypatch.setattr(bench, "HELD_OUT", altered)
    with pytest.raises(ValueError, match="integrity"):
        run_tuning(**exported)


@pytest.mark.parametrize("field", [
    "model", "revision", "dimension", "source_mode", "fingerprint", "normalization",
    "timing_runs", "threshold", "a", "label", "similarity", "p95_ms",
])
def test_replay_rejects_changed_row(exported, field):
    path = exported["scores_in"] / ("dev-0.csv" if field == "p95_ms" else "test.csv")
    with path.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[-1][field] = "nan" if field == "similarity" else "changed"
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        run_tuning(**exported)


@pytest.mark.parametrize("change", ["duplicate", "incomplete", "overlap", "substitute"])
def test_replay_checks_raw_pairs_before_scoring(exported, change):
    rows = exported["test_pairs"]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "incomplete":
        rows.pop()
    elif change == "overlap":
        exported["dev_pairs"][0]["a"] = rows[0]["a"].upper()
    else:
        rows[0]["b"] = "different prompt"
    with pytest.raises(ValueError):
        run_tuning(**exported)


@pytest.mark.parametrize("text", ["[]", "[null]", '[{"a":1,"a":2}]', "{}"])
def test_invalid_pair_file(tmp_path, text):
    path = tmp_path / "pairs.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        bench._validate_dataset(tune.read_pairs(path))


def test_no_replay_threshold_substitution(exported):
    exported["margin"] = .005
    with pytest.raises(ValueError, match="metadata"):
        run_tuning(**exported)


def test_two_run_p95_is_the_slower_measurement(monkeypatch):
    ticks = iter([0, .001, 1, 1.1, 2, 3])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    speed = bench.time_embedder(TableEmbedder("m", {"a": np.ones(64)}), ["a"], 2)
    assert speed["p95_ms"] == pytest.approx(100)
    assert speed["p95_ms"] >= speed["p50_ms"]


def test_length_limit_rejects_whole_split(exported):
    exported["dev_pairs"][0]["a"] = "x" * 2001
    with pytest.raises(ValueError, match="2000"):
        run_tuning(**exported)


@pytest.mark.parametrize("value", ["", "unspecified", "revision with spaces"])
def test_bad_replay_revision(exported, value):
    exported.update(models=["fastembed:example"], revisions=[value])
    with pytest.raises(ValueError, match="revision"):
        run_tuning(**exported)
