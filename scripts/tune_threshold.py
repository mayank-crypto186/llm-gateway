"""Pick the embedding model and similarity threshold for the semantic cache, then check the choice on held-out data.

    python -m scripts.tune_threshold --models fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 \
        --revisions BGE_REV MINI_REV --dev data/dev.jsonl --test data/test.jsonl --out semantic-cache-run.md

Select on DEV only. A margin above the remaining headroom is capped at 1.0.
A passing TEST point estimate does not authorize production reuse.
"""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import NormalDist

from scripts.embedding_bench import _prompts, _unit_interval, _validate_dataset, evaluate, reviewed_test
from scripts.tuning_io import (
    CANONICAL_TEST_SHA256, dataset_fingerprint, metadata, read_pairs, read_scores, write_scores,
)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n (better than the plain formula for small n)."""
    if type(n) is not int or type(k) is not int or not 0 <= k <= n:
        raise ValueError("invalid Wilson counts")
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


def evidence(result):
    m = result["at_threshold"]
    z = NormalDist().inv_cdf(0.95)
    need = math.ceil(z * z * 99)
    pos, neg = m["tp"] + m["fn"], m["tn"] + m["fp"]
    upper = wilson(m["fp"], neg, z)[1]
    hard = result["hard_negatives"]
    enough = (pos >= 100 and neg >= need and hard >= 10 and not m["fp"]
              and upper <= .01 and m["tp"] > 0)
    return dict(sufficient=enough, positives=pos, negatives=neg, needed_negatives=need,
                hard_negatives=hard, fpr_upper=upper, recall_lower=wilson(m["tp"], pos, z)[0])


def run_tuning(models, dev_pairs, test_pairs, min_precision=0.98, max_p95_ms=50.0,
               margin=0.01, runs=30, factory=None, *, scores_in=None, scores_out=None,
               revisions=None, dimensions=None):
    _unit_interval("min_precision", min_precision)
    _unit_interval("margin", margin)
    if (isinstance(max_p95_ms, bool) or not isinstance(max_p95_ms, (int, float))
            or not math.isfinite(max_p95_ms) or max_p95_ms <= 0):
        raise ValueError("max_p95_ms must be finite and positive")
    if min_precision < .98 or max_p95_ms > 50:
        raise ValueError("require precision >= 0.98 and p95 <= 50 ms")
    if type(runs) is not int or runs < 1:
        raise ValueError("runs must be a positive integer")
    _validate_dataset(dev_pairs)
    _validate_dataset(test_pairs)
    if not _prompts(dev_pairs).isdisjoint(_prompts(test_pairs)):
        raise ValueError("DEV and TEST overlap on normalized prompts")
    canonical = reviewed_test()
    if any(dataset_fingerprint(rows) != CANONICAL_TEST_SHA256 for rows in (canonical, test_pairs)):
        raise ValueError("TEST fingerprint does not match canonical data/test.jsonl")
    # Always score reviewed text, even for a normalized copy.
    test_pairs = canonical
    for split in (dev_pairs, test_pairs):
        if any(len(row[key]) > 2000 for row in split for key in ("a", "b")):
            raise ValueError("prompt exceeds gateway default of 2000 characters")
    if not models or len(set(models)) != len(models):
        raise ValueError("expected distinct models")
    if scores_in and scores_out:
        raise ValueError("cannot export replayed scores")
    if revisions is None:
        revisions = ["hashing-v1" if m == "hashing" else "unspecified" for m in models]
    if len(revisions) != len(models) or (dimensions is not None and len(dimensions) != len(models)):
        raise ValueError("supply one revision and dimension per model")
    for model, revision in zip(models, revisions, strict=True):
        if model in ("st", "fastembed") or model.endswith(":") or model.startswith("hashing:"):
            raise ValueError("use full model identifiers")
        if model.startswith(("st:", "fastembed:")) and revision == "unspecified":
            raise ValueError("supply --revisions for real models")
    if scores_in or scores_out:
        if "unspecified" in revisions or (scores_in and dimensions is None):
            raise ValueError("score exchange requires revisions and replay requires dimensions")
        if any(m != "hashing" and not m.startswith(("st:", "fastembed:")) for m in models):
            raise ValueError("use explicit model identifiers for score exchange")
    if scores_out:
        Path(scores_out).mkdir(parents=True, exist_ok=False)

    dev_scores = {}

    def measure(spec, pairs, threshold=None, expected_dim=None):
        index = models.index(spec)
        revision = revisions[index]
        initial = threshold is None
        filename = f"dev-{index}.csv" if initial else "test.csv"
        replay = None
        if scores_in:
            meta = metadata(spec, revision, dimensions[index], pairs, threshold, runs)
            replay = read_scores(Path(scores_in) / filename, pairs, meta)
        scores = []
        result = evaluate(spec, pairs, min_precision, runs, threshold=threshold,
                          factory=factory, replay=replay, capture=scores)
        if dimensions is not None and result["dim"] != dimensions[index]:
            raise ValueError("model dimension mismatch")
        meta = metadata(spec, revision, result["dim"], pairs, threshold, runs)
        result["metadata"] = meta
        if initial:
            dev_scores[spec] = scores
        elif result["dim"] != expected_dim:
            raise ValueError("model dimension changed on TEST")
        if scores_out:
            write_scores(Path(scores_out) / filename, pairs, scores, meta, result.get("speed"))
        return result

    dev_results, skipped = [], []
    for spec in models:
        try:
            dev_results.append(measure(spec, dev_pairs))
        except ImportError as exc:
            skipped.append(f"{spec}: {exc}")

    outcome = {
        "dev_results": dev_results, "skipped": skipped, "winner": None, "rejected": [],
        "threshold": None, "test": None, "passed": False,
        "min_precision": min_precision, "max_p95_ms": max_p95_ms, "margin": margin,
        "dev_size": len(dev_pairs), "test_size": len(test_pairs),
    }
    outcome["replayed"] = bool(scores_in)
    qualified = []
    eligible = _ranked_candidates(dev_results, max_p95_ms)
    for result in dev_results:
        if result not in eligible:
            result["excluded"] = ("no qualifying precision with positive recall"
                                  if not result["recommended"] else "p95 outside latency budget")
    for candidate in eligible:
        # Apply the margin to this candidate's own threshold, without grid rounding.
        adjusted = Fraction(str(candidate["recommended"]["threshold"])) + Fraction(str(margin))
        threshold = min(1.0, float(adjusted))
        # Re-evaluate the same observations, without another model load or timing run.
        spec = candidate["model"]
        fixed = evaluate(spec, dev_pairs, min_precision, runs, threshold=threshold,
                         replay=(candidate["dim"], dev_scores[spec], candidate["speed"]))
        final_dev = fixed["at_threshold"]
        candidate["final_dev"] = final_dev
        candidate["evidence"] = evidence(fixed)
        reason = _dev_failure(final_dev, min_precision)
        if reason:
            outcome["rejected"].append({"model": candidate["model"], "threshold": threshold,
                                        "final_dev": final_dev, "reason": reason})
            continue
        qualified.append((candidate, threshold, adjusted > 1))
    if not qualified:
        return outcome

    qualified.sort(key=lambda item: (-item[0]["final_dev"]["recall"], item[0]["speed"]["p95_ms"]))
    candidate, threshold, capped = qualified[0]
    outcome.update(winner=candidate, threshold=threshold, capped=capped, final_dev=candidate["final_dev"])

    # Only the locked winner can read TEST scores. A failure never triggers fallback.
    test = measure(candidate["model"], test_pairs, threshold, candidate["dim"])
    outcome["test_evidence"] = evidence(test)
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
    lines += ["", "### Final DEV qualification", "",
              "Rank by adjusted recall, then lower p95. Semantic cache reuse remains disabled."]
    if o["replayed"]:
        lines.append("Replayed scores and timings are supplied evidence, not authenticated measurements.")
    for result in o["dev_results"]:
        if "excluded" in result:
            lines.append(f"- {result['model']} excluded: {result['excluded']}.")
        else:
            final = result["final_dev"]
            lines.append(f"- {result['model']} at {final['threshold']}: precision "
                         f"{pct(final['precision'])}, recall {pct(final['recall'])}.")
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
    lines += ["", "### Evidence checks", "",
              "Require 100 positives, 268 negatives, 10 negatives scoring >= 0.80, "
              "positive recall, zero false positives and a one-sided 95% FPR upper bound <= 1%."]
    for split, check in (("DEV", winner["evidence"]), ("TEST", o["test_evidence"])):
        verdict = "meets evidence screen" if check["sufficient"] else "insufficient evidence"
        lines.append(f"- {split}: {verdict}. {check['positives']} positives, {check['negatives']} negatives, "
                     f"{check['hard_negatives']} hard negatives. FPR upper bound {pct(check['fpr_upper'])}.")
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
    ap.add_argument("--out", default="semantic-cache-run.md")
    ap.add_argument("--json", help="also write the raw results here")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--scores-out", type=Path, help="new directory for score CSVs")
    group.add_argument("--scores-in", type=Path, help="replay exported directory offline")
    ap.add_argument("--revisions", nargs="+")
    ap.add_argument("--dimensions", nargs="+", type=int)
    args = ap.parse_args(argv)

    outputs = [Path(path).resolve() for path in (args.out, args.json) if path]
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        ap.error("choose distinct new report paths")
    try:
        outcome = run_tuning(args.models, read_pairs(args.dev), read_pairs(args.test),
                             args.min_precision, args.max_p95_ms, args.margin, args.runs,
                             scores_in=args.scores_in, scores_out=args.scores_out,
                             revisions=args.revisions, dimensions=args.dimensions)
    except (OSError, ValueError, csv.Error) as exc:
        ap.error(str(exc))
    report = render_report(outcome)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            if path == outputs[0]:
                handle.write(report)
            else:
                json.dump(outcome, handle, indent=2, allow_nan=False)
    print(report)
    print(f"report written to {args.out}")
    return 0 if outcome["winner"] is not None and outcome.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
