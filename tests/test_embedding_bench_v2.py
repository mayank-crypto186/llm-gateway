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
    pairs = [{"a": "one", "b": "two", "label": label, "category": str(i)}
             for i, label in enumerate([1, 0, 1, 0])]
    monkeypatch.setattr(bench, "pair_scores", lambda *_: [0.873, 0.874, 0.872, 0.871])
    result = evaluate("hashing", pairs, 0.98, runs=1, threshold=0.873)
    assert result["at_threshold"] == {
        "threshold": 0.873, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
        "precision": 0.5, "recall": 0.5, "fpr": 0.5,
    }
    cats = result["by_category"]
    assert cats["1"]["false_positives"] == cats["2"]["misses"] == 1
    assert sum(c["false_positives"] for c in cats.values()) == result["at_threshold"]["fp"]
    assert sum(c["misses"] for c in cats.values()) == result["at_threshold"]["fn"]


def test_fixed_cli_never_selects_on_labels(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("selection in fixed mode")

    for name in ("sweep", "recommend", "print_report"):
        monkeypatch.setattr(bench, name, forbidden)
    monkeypatch.setattr(bench, "pair_scores", lambda *_: np.array([0.75], dtype=np.float32))
    data, out = tmp_path / "test.jsonl", tmp_path / "metrics.json"
    monkeypatch.setattr(sys, "argv", ["bench", "--pairs", str(data), "--out", str(out), "--runs", "1"])
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2
    monkeypatch.setattr(sys, "argv", sys.argv + ["--threshold", "0.750000001"])
    for label in (0, 1):
        data.write_text(json.dumps({"a": "one", "b": "two", "label": label}))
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

