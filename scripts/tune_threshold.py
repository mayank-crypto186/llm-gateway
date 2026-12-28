"""Pick the embedding model and similarity threshold for the semantic cache, then check the choice on held-out data.

    python -m scripts.tune_threshold --models fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 \
        --dev data/dev.jsonl --test data/test.jsonl --out semantic-cache-run.md

Select on DEV only. A margin above the remaining headroom is capped at 1.0.
A passing TEST point estimate does not authorize production reuse.
"""
import argparse
import hashlib
from fractions import Fraction
import json
import math
from pathlib import Path

from scripts.embedding_bench import _prompts, _unit_interval, _validate_dataset, evaluate, load_pairs
from scripts.dataset_tools import norm


# Pinned from data/test.jsonl. Review updates per docs/semantic_cache_tuning.md.
CANONICAL_TEST_SHA256 = "67e3b0698fbd5509db99afc3e50e6185c9b72e8978a2411efd8147e8d9a3852f"


def dataset_fingerprint(pairs: list[dict]) -> str:
    """Preserve row order and all fields, normalizing only prompt identities."""
    rows = [dict(p, a=norm(p["a"]), b=norm(p["b"])) for p in pairs]
    encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n (better than the plain formula for small n)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _ranked_candidates(results: list[dict], max_p95_ms: float) -> list[dict]:
    ok = [r for r in results if r["recommended"]
          and r["recommended"]["recall"] > 0
          and 0 <= r["speed"]["p95_ms"] <= max_p95_ms]
    return sorted(ok, key=lambda r: (-r["recommended"]["recall"], r["speed"]["p95_ms"]))


def choose_model(results: list[dict], max_p95_ms: float) -> dict | None:
    """Return the initial DEV leader before margin qualification."""
    return next(iter(_ranked_candidates(results, max_p95_ms)), None)


def _dev_failure(metrics, min_precision):
    reasons = []
    if metrics["precision"] is None:
        reasons.append("undefined precision (no predicted matches)")
    elif metrics["precision"] < min_precision:
        reasons.append("precision below target")
    if metrics["recall"] <= 0:
        reasons.append("zero recall")
    return "; ".join(reasons)


def first_zero_fp_threshold(sweep_rows: list[dict]) -> float | None:
    """Lowest threshold at which no different-meaning dev pair is treated as a match."""
    zero = [r["threshold"] for r in sweep_rows if r["fp"] == 0]
    return min(zero) if zero else None


def run_tuning(models, dev_pairs, test_pairs, min_precision=0.98, max_p95_ms=50.0,
               margin=0.01, runs=30, factory=None):
    _unit_interval("min_precision", min_precision)
    _unit_interval("margin", margin)
    if (isinstance(max_p95_ms, bool) or not isinstance(max_p95_ms, (int, float))
            or not math.isfinite(max_p95_ms) or max_p95_ms <= 0):
        raise ValueError("max_p95_ms must be finite and positive")
    if type(runs) is not int or runs < 1:
        raise ValueError("runs must be a positive integer")
    _validate_dataset(dev_pairs)
    _validate_dataset(test_pairs)
    if not _prompts(dev_pairs).isdisjoint(_prompts(test_pairs)):
        raise ValueError("DEV and TEST overlap on normalized prompts")
    if dataset_fingerprint(test_pairs) != CANONICAL_TEST_SHA256:
        raise ValueError("TEST fingerprint does not match canonical data/test.jsonl")

    dev_results, skipped = [], []
    for spec in models:
        try:
            dev_results.append(evaluate(spec, dev_pairs, min_precision, runs, factory=factory))
        except ImportError as exc:
            skipped.append(f"{spec}: {exc}")

    outcome = {
        "dev_results": dev_results, "skipped": skipped, "winner": None, "rejected": [],
        "threshold": None, "test": None, "passed": False,
        "min_precision": min_precision, "max_p95_ms": max_p95_ms, "margin": margin,
        "dev_size": len(dev_pairs), "test_size": len(test_pairs),
    }
    for candidate in _ranked_candidates(dev_results, max_p95_ms):
        # Apply the margin to this candidate's own threshold, without grid rounding.
        adjusted = Fraction(str(candidate["recommended"]["threshold"])) + Fraction(str(margin))
        threshold = min(1.0, float(adjusted))
        final_dev = evaluate(candidate["model"], dev_pairs, min_precision, runs,
                             threshold=threshold, factory=factory)["at_threshold"]
        reason = _dev_failure(final_dev, min_precision)
        if reason:
            outcome["rejected"].append({"model": candidate["model"], "threshold": threshold,
                                        "final_dev": final_dev, "reason": reason})
            continue
        outcome.update(winner=candidate, threshold=threshold, capped=adjusted > 1, final_dev=final_dev)
        break
    else:
        return outcome

    # TEST is outside the selection loop. Its result cannot trigger fallback.
    test = evaluate(candidate["model"], test_pairs, min_precision, runs,
                    threshold=threshold, factory=factory)
    m = test["at_threshold"]
    outcome.update(
        test=test,
        test_precision_ci=wilson(m["tp"], m["tp"] + m["fp"]),
        test_fpr_ci=wilson(m["fp"], m["fp"] + m["tn"]),
        test_recall_ci=wilson(m["tp"], m["tp"] + m["fn"]),
        passed=m["precision"] is not None and m["precision"] >= min_precision,
    )
    return outcome


def pct(value):
    return "undefined" if value is None else f"{value:.2%}"


def render_report(o):
    lines = [
        "# Semantic cache: model and threshold tuning", "",
        f"Select on {o['dev_size']} DEV pairs. Require precision >= {pct(o['min_precision'])} "
        f"and p95 <= {o['max_p95_ms']} ms. Add {o['margin']} to the chosen threshold, "
        "capping the result at 1.0. Only the winner is scored on TEST.", "",
        "## 1. Models compared on DEV", "",
        "Max precision covers DEV thresholds with positive recall. A dash means no qualifying threshold.", "",
        "| Model | Dim | p50 ms | p95 ms | Max precision | Threshold | Precision | Recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in o["dev_results"]:
        rec = result["recommended"] or {}
        best = max((r["precision"] for r in result["sweep"] if r["recall"] > 0), default=None)
        speed = result["speed"]
        lines.append(
            f"| {result['model']} | {result['dim']} | {speed['p50_ms']:.3f} | "
            f"{speed['p95_ms']:.3f} | {pct(best)} | {rec.get('threshold', '-')} | "
            f"{pct(rec['precision']) if rec else '-'} | {pct(rec['recall']) if rec else '-'} |"
        )
    for skipped in o["skipped"]:
        lines.append(f"\nSkipped {skipped}")
    for rejected in o["rejected"]:
        lines.append(f"\nFinal DEV validation failed for {rejected['model']} at "
                     f"{rejected['threshold']}: {rejected['reason']}.")

    lines += ["", "For example, even with 0 false positives among 24 negative examples, the upper 95% Wilson "
              "bound is still approximately 14%. A small sample cannot establish production safety."]
    winner = o["winner"]
    if winner is None:
        lines += ["", "No model qualified, so the semantic cache should not be enabled yet. "
                  "TEST was not evaluated."]
        return "\n".join(lines) + "\n"

    threshold = o["threshold"]
    dev = o["final_dev"]
    lines += ["", "## 2. Choice", "",
              f"{winner['model']} at {threshold} (DEV threshold {winner['recommended']['threshold']}"
              f" plus margin{', capped at 1.0' if o['capped'] else ''}).", "",
              f"Final DEV precision {pct(dev['precision'])}, recall {pct(dev['recall'])}."]

    test = o["test"]
    m = test["at_threshold"]
    lines += ["", f"## 3. Held-out test result ({o['test_size']} pairs)", "",
              "| Metric | Estimate | 95% interval (Wilson) |", "|---|---|---|"]
    for key, name in (("precision", "Precision"), ("recall", "Recall"), ("fpr", "False-positive rate")):
        lo, hi = o[f"test_{key}_ci"]
        interval = f"{pct(lo)} to {pct(hi)}" if m[key] is not None else "N/A (no predicted matches)"
        lines.append(f"| {name} | {pct(m[key])} | {interval} |")
    lines += ["", f"TP {m['tp']}, FP {m['fp']}, TN {m['tn']}, FN {m['fn']}.",
              f"Observed precision target **{'PASS' if o['passed'] else 'FAIL'}**. "
              "Even a PASS does not justify enabling production semantic reuse.", "",
              "| category | pairs | false positives | misses |", "|---|---|---|---|"]
    for cat, row in sorted(test["by_category"].items()):
        lines.append(f"| {cat} | {row['pairs']} | {row['false_positives']} | {row['misses']} |")
    for key, title in (("false_positive_pairs", "False positives"), ("missed_pairs", "Missed paraphrases")):
        lines += ["", f"### {title} on the test set", ""]
        if not test[key]:
            lines.append("None")
        for pair in test[key]:
            lines.append(f"- {pair['score']} [{pair['category']}] {pair['a']!r} vs {pair['b']!r}")
    if o["passed"]:
        lines += ["", "## 4. Settings for the gateway (offline candidate only)", "", "```",
                  f"SEMANTIC_CACHE_MODEL={winner['model']}", f"SEMANTIC_CACHE_THRESHOLD={threshold}", "```"]
    else:
        lines += ["", "**Held-out validation failed. Semantic cache reuse must remain disabled.**"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--min-precision", type=float, default=0.98)
    ap.add_argument("--max-p95-ms", type=float, default=50.0)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", default="docs/semantic_cache_tuning.md")
    ap.add_argument("--json", help="also write the raw results here")
    args = ap.parse_args(argv)

    try:
        outcome = run_tuning(args.models, load_pairs(args.dev), load_pairs(args.test),
                             args.min_precision, args.max_p95_ms, args.margin, args.runs)
    except ValueError as exc:
        ap.error(str(exc))
    report = render_report(outcome)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(outcome, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"report written to {args.out}")
    return 0 if outcome["winner"] is not None and outcome.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
