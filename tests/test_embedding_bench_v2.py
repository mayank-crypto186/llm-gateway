import json
import sys

import numpy as np
import pytest

from scripts import embedding_bench as bench
from scripts.embedding_bench import category_breakdown, evaluate, load_pairs


def test_category_breakdown_counts_mistakes_per_category():
    pairs = [{"label": 0, "category": "entity_swap"}, {"label": 0, "category": "entity_swap"},
             {"label": 1, "category": "rephrase"}, {"label": 1, "category": "rephrase"}]
    out = category_breakdown(pairs, scores=[0.95, 0.5, 0.9, 0.6], threshold=0.9)
    assert out["entity_swap"] == {"pairs": 2, "false_positives": 1, "misses": 0}
    assert out["rephrase"] == {"pairs": 2, "false_positives": 0, "misses": 1}


def test_evaluate_at_a_fixed_threshold_reports_metrics_and_breakdown(tmp_path):
    pairs = load_pairs("data/paraphrase_pairs.jsonl")
    result = evaluate("hashing", pairs, 0.98, runs=3, threshold=0.9)
    assert result["threshold_used"] == 0.9
    assert abs(result["at_threshold"]["threshold"] - 0.9) < 1e-9
    assert sum(r["pairs"] for r in result["by_category"].values()) == len(pairs)


def test_exact_threshold_has_one_prediction_per_pair(monkeypatch):
    pairs = [{"a": f"one {i}", "b": "two", "label": label,
              "category": ("rephrase", "time", "typo", "opposite")[i]}
             for i, label in enumerate([1, 0, 1, 0])]
    monkeypatch.setattr(bench, "pair_scores", lambda *_: [0.873, 0.874, 0.872, 0.871])
    result = evaluate("hashing", pairs, 0.98, runs=1, threshold=0.873)
    assert result["at_threshold"] == {
        "threshold": 0.873, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
        "precision": 0.5, "recall": 0.5, "fpr": 0.5,
    }
    cats = result["by_category"]
    assert cats["time"]["false_positives"] == cats["typo"]["misses"] == 1
    assert sum(c["false_positives"] for c in cats.values()) == result["at_threshold"]["fp"]
    assert sum(c["misses"] for c in cats.values()) == result["at_threshold"]["fn"]


def test_fixed_cli_never_selects_on_labels(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("selection in fixed mode")

    for name in ("sweep", "recommend", "print_report"):
        monkeypatch.setattr(bench, name, forbidden)
    monkeypatch.setattr(bench, "pair_scores", lambda *_: np.array([0.75, 0.9], dtype=np.float32))
    data, out = tmp_path / "test.jsonl", tmp_path / "metrics.json"
    data.write_bytes(bench.HELD_OUT.read_bytes())
    monkeypatch.setattr(sys, "argv", ["bench", "--pairs", str(data), "--out", str(out), "--runs", "1"])
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2
    assert "held-out prompt overlap" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", sys.argv + ["--threshold", "0.750000001"])
    for label in (0, 1):
        data.write_text(json.dumps({"a": "one", "b": "two", "label": label}) + "\n"
                        + json.dumps({"a": "three", "b": "four", "label": 1 - label}))
        bench.main()
        result, = json.loads(out.read_text())
        assert result["threshold_used"] == 0.750000001
        assert result["at_threshold"]["fn" if label else "tn"] == 1
        assert not {"recommended", "best_f1", "sweep"} & result.keys()
        output = capsys.readouterr().out.lower()
        assert "fixed-threshold evaluation" in output
        assert "recommend" not in output and "best f1" not in output

@pytest.mark.parametrize("runs", ["0", "-1"])
def test_cli_rejects_invalid_runs(monkeypatch, runs):
    monkeypatch.setattr(
        sys, "argv",
        ["bench", "--runs", runs],
    )

    with pytest.raises(SystemExit) as err:
        bench.main()

    assert err.value.code == 2


@pytest.mark.parametrize(
    "precision",
    ["-0.1", "1.1", "nan", "inf", "-inf"],
)
def test_cli_rejects_invalid_min_precision(monkeypatch, precision):
    monkeypatch.setattr(
        sys, "argv",
        ["bench", "--min-precision", precision],
    )

    with pytest.raises(SystemExit) as err:
        bench.main()

    assert err.value.code == 2


def test_cli_rejects_held_out_without_threshold(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["bench", "--pairs", "data/dev.jsonl", "--held-out"],
    )

    with pytest.raises(SystemExit) as err:
        bench.main()

    assert err.value.code == 2



def test_renamed_holdout_requires_fixed_threshold(tmp_path, monkeypatch, capsys):
    copy = tmp_path / "development.jsonl"
    copy.write_bytes(bench.HELD_OUT.read_bytes())
    monkeypatch.setattr(sys, "argv", ["bench", "--pairs", str(copy), "--runs", "1"])
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2
    assert "held-out prompt overlap" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", sys.argv + ["--threshold", "0.87"])
    bench.main()
    assert "Fixed-threshold evaluation" in capsys.readouterr().out


def test_full_source_cannot_be_tuned():
    with pytest.raises(ValueError, match="held-out prompt overlap"):
        evaluate("hashing", load_pairs("data/paraphrase_pairs.jsonl"), 0.98, 1)


def test_one_normalized_prompt_on_opposite_side_blocks_tuning():
    pairs = load_pairs("data/dev.jsonl")
    prompt = load_pairs(bench.HELD_OUT)[0]["a"]
    pairs[0]["b"] = "  " + "   ".join(prompt.upper().split())
    with pytest.raises(ValueError, match="held-out prompt overlap"):
        evaluate("hashing", pairs, 0.98, 1)


@pytest.mark.parametrize("threshold", [None, 0.8])
@pytest.mark.parametrize("labels", [[], [0], [1], [True, 0]])
def test_invalid_evaluation_data(labels, threshold):
    pairs = [{"a": str(i), "b": "sample", "label": v} for i, v in enumerate(labels)]
    with pytest.raises(ValueError, match="empty dataset|both classes|label must"):
        evaluate("hashing", pairs, 0.98, 1, threshold)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), -float("inf"), True])
def test_api_rejects_invalid_parameters(value):
    pairs = load_pairs("data/dev.jsonl")
    with pytest.raises(ValueError, match="threshold"):
        evaluate("hashing", pairs, 0.98, 1, value)
    with pytest.raises(ValueError, match="min_precision"):
        evaluate("hashing", pairs, value, 1)
    with pytest.raises(ValueError, match="min_precision"):
        bench.recommend([], value)


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf"])
def test_cli_rejects_invalid_threshold(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["bench", "--threshold", value])
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2


def test_no_matches_have_undefined_precision(capsys):
    row, = bench.sweep([0.3, 0.2], [0, 1], [1.0])
    assert row["precision"] is None and row["f1"] == 0
    assert bench.recommend([row], 0.0) is None
    result = evaluate("hashing", [{"a": "one", "b": "two", "label": 1},
                                  {"a": "three", "b": "four", "label": 0}], 1, 1, 1)
    assert result["at_threshold"]["precision"] is None
    bench.print_threshold_report([result], "sample")
    assert "undefined (no matches)" in capsys.readouterr().out


def test_development_data_named_test_jsonl_can_be_tuned(tmp_path, monkeypatch, capsys):
    path = tmp_path / "test.jsonl"
    path.write_bytes(bench.HELD_OUT.with_name("dev.jsonl").read_bytes())
    monkeypatch.setattr(sys, "argv", ["bench", "--pairs", str(path), "--runs", "1"])
    bench.main()
    assert "Precision target" in capsys.readouterr().out


@pytest.mark.parametrize("scores, labels, message", [
    ([], [], "non-empty"),
    ([], [0, 1], "non-empty"),
    ([0.1], [], "non-empty"),
    ([0.1], [0, 1], "equal lengths"),
    ([0.1, 0.2, 0.3], [0, 1], "equal lengths"),
    ([[0.1], [0.2]], [0, 1], "one-dimensional"),
    ([0.1, 0.2], [[0], [1]], "one-dimensional"),
])
def test_sweep_rejects_invalid_shapes(scores, labels, message):
    with pytest.raises(ValueError, match=message):
        bench.sweep(scores, labels)


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_sweep_rejects_nonfinite_scores(score):
    with pytest.raises(ValueError, match="scores must be finite"):
        bench.sweep([0.1, score], [0, 1])


@pytest.mark.parametrize("labels", [
    [0, 0], [1, 1], [0, 1, 2], [-1, 1], [False, 1], [0, True], [0.0, 1.0], ["0", "1"],
])
def test_sweep_requires_both_integer_classes(labels):
    with pytest.raises(ValueError, match="both integer classes"):
        bench.sweep([0.5] * len(labels), labels)


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.nan, np.inf, -np.inf, True])
def test_sweep_checks_every_threshold(bad):
    with pytest.raises(ValueError, match="threshold"):
        bench.sweep([0.2, 0.8], [0, 1], [0.0, 1.0, bad])


def test_sweep_rejects_empty_thresholds():
    with pytest.raises(ValueError, match="^thresholds must be non-empty$"):
        bench.sweep([0.3, 0.8], [0, 1], thresholds=[])


@pytest.fixture
def score_pairs():
    return [{"a": "alpha", "b": "beta", "label": 0},
            {"a": "gamma", "b": "delta", "label": 1}]


@pytest.mark.parametrize("threshold", [None, 0.85], ids=["development", "fixed"])
@pytest.mark.parametrize("scores, message", [
    ([np.nan, 0.9], "finite"),
    ([np.inf, 0.9], "finite"),
    ([-np.inf, 0.9], "finite"),
    (np.array([[0.8], [0.9]]), "one-dimensional"),
    ([], "non-empty"),
    ([0.8], "equal lengths"),
    ([0.8, 0.9, 1], "equal lengths"),
    ([0.8, 1.0000011], "within"),
    ([-1.0000011, 0.9], "within"),
    (["0.8", 0.9], "numeric"),
    ([True, 0.9], "numeric"),
    ([0.8, 1j], "numeric"),
])
def test_invalid_scores_rejected_before_evaluation(monkeypatch, score_pairs, scores, message, threshold):
    monkeypatch.setattr(bench, "pair_scores", lambda *_: scores)
    monkeypatch.setattr(bench, "sweep", lambda *_: pytest.fail("invalid scores reached sweep"))
    with pytest.raises(ValueError, match=message):
        evaluate("hashing", score_pairs, 0.98, runs=1, threshold=threshold)


@pytest.mark.parametrize("scores", [[[0.8], [0.9]], [0.8], [np.nan, 0.9], [0.8, 1.01]])
def test_public_metrics_reject_invalid_cosines(score_pairs, scores):
    with pytest.raises(ValueError):
        bench.sweep(scores, [0, 1])
    with pytest.raises(ValueError):
        category_breakdown(score_pairs, scores, 0.85)


@pytest.mark.parametrize("threshold", [None, 1.0], ids=["development", "fixed"])
@pytest.mark.parametrize("error", [0.0, 0.9e-6, 1e-6])
def test_cosine_limits_and_roundoff(monkeypatch, score_pairs, threshold, error):
    monkeypatch.setattr(bench, "pair_scores", lambda *_: [-1 - error, 1 + error])
    result = evaluate("hashing", score_pairs, 0.98, runs=1, threshold=threshold)
    if threshold is None:
        assert result["recommended"]["threshold"] == 1.0
        assert result["mean_different_score"] == -1.0
        assert result["mean_paraphrase_score"] == 1.0
    metrics = result["at_threshold"]
    assert metrics["tp"] == metrics["tn"] == 1
    assert sum(metrics[k] for k in ("tp", "fp", "tn", "fn")) == len(score_pairs)
