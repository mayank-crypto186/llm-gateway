"""Benchmark embedding models for the semantic cache.

    python -m scripts.embedding_bench --models hashing fastembed:BAAI/bge-small-en-v1.5 \
        fastembed:sentence-transformers/all-MiniLM-L6-v2 --pairs data/dev.jsonl

Development mode reports the following. With --threshold, only fixed-threshold evaluation results are recorded:
  - speed: load time, latency for one prompt (p50/p95), and batch throughput.
  - quality: how well cosine similarity separates real paraphrases from look-alike questions.
  - a recommended threshold.

Workflow:
    python -m scripts.dataset_tools split data/paraphrase_pairs.jsonl
    python -m scripts.embedding_bench --models <models> --pairs data/dev.jsonl
    python -m scripts.embedding_bench --models <winner> --pairs data/test.jsonl --threshold 0.87 --held-out

The held-out test set must only be evaluated once, using a threshold selected on dev.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from app.semantic_cache import normalize_prompt, vector_literal
from scripts.dataset_tools import load as load_pairs, norm, validate
from scripts.tuning_io import CANONICAL_TEST_SHA256, dataset_fingerprint, validate_notes


HELD_OUT = Path(__file__).resolve().parents[1] / "data" / "test.jsonl"
TEST_FILE_SHA256 = "e2c8d62d1fb815659fa7626dd6ac5a52da70ffb058b48198f37ab6d40a39ea6a"


def reviewed_test():
    raw = HELD_OUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_FILE_SHA256:
        raise ValueError("canonical TEST file integrity check failed")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


COSINE_TOLERANCE = 1e-6  # Allow small rounding errors in normalized dot products.


def _unit_interval(name, value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 <= value <= 1 or not math.isfinite(value)):
        raise ValueError(f"{name} must be finite and between 0 and 1")


def _validate_dataset(pairs):
    if not pairs:
        raise ValueError("empty dataset")
    errors, _ = validate(pairs)
    if errors:
        raise ValueError(errors[0])
    validate_notes(pairs)
    if {pair["label"] for pair in pairs} != {0, 1}:
        raise ValueError("evaluation requires both classes")


def _prompts(pairs):
    return {norm(pair[field]) for pair in pairs for field in ("a", "b")}


def pair_scores(embedder, pairs: list[dict]) -> np.ndarray:
    """Use the gateway prompt and pgvector serialization path once per unique prompt."""
    validate_notes(pairs)
    vectors = {}

    def unit(text):
        key = normalize_prompt(text)
        if key not in vectors:
            batch = np.asarray(embedder.embed_sync([key]))
            if batch.shape != (1, embedder.dim):
                raise ValueError("unexpected embedding shape")
            literal = vector_literal(batch[0], embedder.dim)
            values = np.asarray(json.loads(literal), dtype=np.float32).astype(np.float64)
            vectors[key] = values / np.linalg.norm(values)
        return vectors[key]

    return np.array([math.fsum(unit(p["a"]) * unit(p["b"])) for p in pairs])


def _validate_scores(scores, expected_count: int) -> np.ndarray:
    """Return one finite real cosine per pair, clipping only roundoff at ±1."""
    # Preserve mixed Python inputs so True cannot be promoted to 1.0.
    values = np.asarray(scores, dtype=object)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if not values.size:
        raise ValueError("scores must be non-empty")
    if values.size != expected_count:
        raise ValueError("scores and input pairs must have equal lengths")
    if any(isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
           for v in values):
        raise ValueError("scores must be real numeric values")
    try:
        values = values.astype(np.float64)
    except OverflowError as exc:
        raise ValueError("scores must be within [-1, 1]") from exc
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if np.any(np.abs(values) > 1 + COSINE_TOLERANCE):
        raise ValueError("cosine scores must be within [-1, 1] (tolerance 1e-6)")
    return np.clip(values, -1.0, 1.0)


def _metrics(predicted, labels, threshold):
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def sweep(scores, labels, thresholds=None) -> list[dict]:
    """Calculate metrics for each candidate threshold."""
    # Preserve mixed input types until validation (e.g. [False, 1]).
    labels = np.asarray(labels, dtype=object)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not labels.size:
        raise ValueError("labels must be non-empty")
    scores = _validate_scores(scores, labels.size)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
           for v in labels) or set(labels) != {0, 1}:
        raise ValueError("labels must contain both integer classes 0 and 1 only")
    labels = labels.astype(np.int8)

    if thresholds is None:
        thresholds = np.round(np.arange(0.50, 1.0001, 0.01), 2)
    else:
        thresholds = list(thresholds)
        if not thresholds:
            raise ValueError("thresholds must be non-empty")

    rows = []

    for threshold in thresholds:
        _unit_interval("threshold", threshold)
        predicted = scores >= threshold
        row = _metrics(predicted, labels, threshold)

        precision = row["precision"] or 0.0
        recall = row["recall"]

        row["f1"] = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        rows.append(row)

    return rows


def recommend(rows: list[dict], min_precision: float = 0.98) -> dict | None:
    """Choose the highest-recall threshold meeting minimum precision."""
    _unit_interval("min_precision", min_precision)
    valid = [
        row for row in rows
        if row["precision"] is not None and row["precision"] >= min_precision and row["recall"] > 0
    ]

    if not valid:
        return None

    return max(valid, key=lambda row: (row["recall"], row["threshold"]))


def category_breakdown(pairs: list[dict], scores, threshold: float) -> dict:
    """Calculate errors per category at a fixed threshold."""
    validate_notes(pairs)
    _unit_interval("threshold", threshold)
    predictions = _validate_scores(scores, len(pairs)) >= threshold
    return _breakdown(pairs, predictions)


def _breakdown(pairs, predictions):
    output = {}

    for pair, predicted_same in zip(pairs, predictions, strict=True):
        category = pair.get("category") or "unknown"

        row = output.setdefault(
            category,
            {"pairs": 0, "false_positives": 0, "misses": 0},
        )

        row["pairs"] += 1

        if predicted_same and pair["label"] == 0:
            row["false_positives"] += 1
        elif not predicted_same and pair["label"] == 1:
            row["misses"] += 1

    return output


def time_embedder(embedder, texts: list[str], runs: int = 30) -> dict:
    """Measure embedding latency and batch throughput."""
    embedder.embed_sync(texts[:2])

    singles = []

    for i in range(runs):
        start = time.perf_counter()
        embedder.embed_sync([texts[i % len(texts)]])
        singles.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    embedder.embed_sync(texts)
    batch_seconds = time.perf_counter() - start

    singles.sort()

    return {
        "p50_ms": statistics.median(singles),
        "p95_ms": singles[math.ceil(0.95 * len(singles)) - 1],
        "batch_per_s": len(texts) / batch_seconds if batch_seconds else float("inf"),
    }


def evaluate(
    spec: str,
    pairs: list[dict],
    min_precision: float,
    runs: int,
    threshold: float | None = None,
    factory=None,
    replay=None,
    capture=None,
) -> dict:
    from app.embeddings import create_embedder

    _unit_interval("min_precision", min_precision)
    if type(runs) is not int or runs < 1:
        raise ValueError("runs must be a positive integer")
    _validate_dataset(pairs)
    if threshold is not None:
        _unit_interval("threshold", threshold)
    else:
        held_out = reviewed_test()
        _validate_dataset(held_out)
        if not _prompts(pairs).isdisjoint(_prompts(held_out)):
            raise ValueError("held-out prompt overlap requires --threshold")

    labels = np.array([pair["label"] for pair in pairs])
    if replay is None:
        start = time.perf_counter()
        embedder = (factory or create_embedder)(spec)
        load_seconds = time.perf_counter() - start
        dim = embedder.dim
        raw_scores = pair_scores(embedder, pairs)
    else:
        dim, raw_scores, speed = replay
        load_seconds = None
    scores = _validate_scores(raw_scores, len(pairs))
    if capture is not None:
        capture.extend(scores.tolist())
    common = {
        "model": spec, "dim": dim, "load_s": load_seconds,
        "hard_negatives": int(np.sum((labels == 0) & (scores >= 0.80))),
    }

    # Fixed-threshold mode must never inspect alternative thresholds.
    if threshold is not None:
        predicted = scores >= threshold
        false_positives, misses = [], []
        for pair, score, match in zip(pairs, scores, predicted, strict=True):
            if match != pair["label"]:
                errors = false_positives if match else misses
                errors.append({
                    "a": pair["a"], "b": pair["b"], "score": float(score),
                    "category": pair.get("category") or "unknown",
                })

        return {
            **common,
            "mode": "fixed_threshold",
            "threshold_used": threshold,
            "at_threshold": _metrics(predicted, labels, threshold),
            "by_category": _breakdown(pairs, predicted),
            "false_positive_pairs": false_positives,
            "missed_pairs": misses,
        }

    # Development-only threshold selection.
    if replay is None:
        texts = sorted({normalize_prompt(p[field]) for p in pairs for field in ("a", "b")})
        speed = time_embedder(embedder, texts, runs)
    common["speed"] = speed
    rows = sweep(scores, labels)
    positive_scores = scores[labels == 1]
    negative_scores = scores[labels == 0]

    recommended = recommend(rows, min_precision)
    used = recommended["threshold"] if recommended else None

    return {
        **common,
        "mode": "development",
        "threshold_used": used,
        "at_threshold": recommended,
        "by_category": (
            category_breakdown(pairs, scores, used)
            if used is not None else None
        ),
        "mean_paraphrase_score": float(positive_scores.mean()),
        "mean_different_score": float(negative_scores.mean()),
        "max_different_score": float(negative_scores.max()),
        "min_paraphrase_score": float(positive_scores.min()),
        "best_f1": max(row["f1"] for row in rows),
        "recommended": recommended,
        "sweep": rows,
        "worst_false_positives": [
            {
                "a": pair["a"],
                "b": pair["b"],
                "score": round(float(score), 3),
            }
            for pair, score in sorted(
                zip(pairs, scores),
                key=lambda item: -item[1],
            )
            if pair["label"] == 0
        ][:3],
    }


def print_report(results: list[dict], min_precision: float) -> None:
    print(
        f"\nPrecision target for the recommended threshold: "
        f">= {min_precision}\n"
    )

    print(
        "| model | dim | load s | p50 ms | p95 ms | "
        "paraphrase avg | different avg | different max | "
        "best F1 | threshold | recall there |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")

    for result in results:
        recommendation = result["recommended"]

        threshold = (
            recommendation["threshold"]
            if recommendation else "none"
        )

        recall = (
            f"{recommendation['recall']:.0%}"
            if recommendation else "-"
        )

        print(
            f"| {result['model']} | {result['dim']} | "
            f"{result['load_s']} | "
            f"{result['speed']['p50_ms']:.1f} | "
            f"{result['speed']['p95_ms']:.1f} | "
            f"{result['mean_paraphrase_score']:.2f} | "
            f"{result['mean_different_score']:.2f} | "
            f"{result['max_different_score']:.2f} | "
            f"{result['best_f1']:.2f} | {threshold} | {recall} |"
        )

    for result in results:
        print(
            f"\nHighest-scoring look-alikes that are NOT the same "
            f"question ({result['model']}):"
        )

        for pair in result["worst_false_positives"]:
            print(
                f"  {pair['score']:.3f}  "
                f"{pair['a']!r}  vs  {pair['b']!r}"
            )


def print_threshold_report(results: list[dict], pairs_path: str) -> None:
    for result in results:
        metrics = result["at_threshold"]

        if metrics is None:
            continue

        precision = metrics["precision"]
        precision_text = "undefined (no matches)" if precision is None else f"{precision:.1%}"

        print(
            f"\n{result['model']} at threshold "
            f"{result['threshold_used']} on {pairs_path}: "
            f"TP {metrics['tp']}, FP {metrics['fp']}, "
            f"TN {metrics['tn']}, FN {metrics['fn']}, "
            f"precision {precision_text}, "
            f"recall {metrics['recall']:.1%}, "
            f"false positives {metrics['fp']} of "
            f"{metrics['fp'] + metrics['tn']} different-meaning "
            f"pairs ({metrics['fpr']:.1%})"
        )

        print(
            "| category | pairs | false positives | misses |\n"
            "|---|---|---|---|"
        )

        for category, row in sorted(result["by_category"].items()):
            print(
                f"| {category} | {row['pairs']} | "
                f"{row['false_positives']} | {row['misses']} |"
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--models", nargs="+", default=["hashing"])
    parser.add_argument("--pairs", default="data/dev.jsonl")
    parser.add_argument("--min-precision", type=float, default=0.98)
    parser.add_argument("--runs", type=int, default=30)

    parser.add_argument(
        "--threshold",
        type=float,
        help="evaluate at this fixed threshold",
    )

    parser.add_argument(
        "--held-out",
        action="store_true",
        help="explicitly mark this run as held-out evaluation",
    )

    parser.add_argument(
        "--out",
        help="write evaluation results to this JSON file",
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    if args.held_out and args.threshold is None:
        parser.error("--held-out requires --threshold")

    try:
        pairs = load_pairs(args.pairs)
        if args.held_out:
            _validate_dataset(pairs)
            if len(args.models) != 1 or dataset_fingerprint(pairs) != CANONICAL_TEST_SHA256:
                raise ValueError("held-out mode requires one model and canonical TEST pairs")
            pairs = reviewed_test()
    except ValueError as exc:
        parser.error(str(exc))

    results = []

    for spec in args.models:
        try:
            results.append(
                evaluate(
                    spec,
                    pairs,
                    args.min_precision,
                    args.runs,
                    args.threshold,
                )
            )
        except ValueError as exc:
            parser.error(str(exc))
        except ImportError as exc:
            print(
                f"skipping {spec}: {exc} "
                "(pip install fastembed / sentence-transformers)"
            )

    if args.threshold is None:
        print_report(results, args.min_precision)
    else:
        print(f"Fixed-threshold evaluation at {args.threshold}")

    print_threshold_report(results, args.pairs)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        print(f"\nfull results written to {args.out}")


if __name__ == "__main__":
    main()
