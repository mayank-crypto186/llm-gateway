"""Benchmark embedding models for the semantic cache.

    python -m scripts.embedding_bench --models hashing fastembed:BAAI/bge-small-en-v1.5 \
        fastembed:sentence-transformers/all-MiniLM-L6-v2 --pairs data/dev.jsonl

Development mode reports the following. With --threshold, only fixed-threshold evaluation and speed are recorded:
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
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from scripts.dataset_tools import load as load_pairs, valid_label


def pair_scores(embedder, pairs: list[dict]) -> np.ndarray:
    """Cosine similarity of each pair."""
    a = embedder.embed_sync([p["a"] for p in pairs])
    b = embedder.embed_sync([p["b"] for p in pairs])
    return np.sum(a * b, axis=1)


def _metrics(predicted, labels, threshold):
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 1.0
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
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)

    thresholds = (
        np.round(np.arange(0.50, 1.0001, 0.01), 2)
        if thresholds is None else thresholds
    )

    rows = []

    for threshold in thresholds:
        predicted = scores >= threshold
        row = _metrics(predicted, labels, threshold)

        precision = row["precision"]
        recall = row["recall"]

        row["f1"] = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        rows.append(row)

    return rows


def recommend(rows: list[dict], min_precision: float = 0.98) -> dict | None:
    """Choose the highest-recall threshold meeting minimum precision."""
    valid = [
        row for row in rows
        if row["precision"] >= min_precision and row["recall"] > 0
    ]

    if not valid:
        return None

    return max(valid, key=lambda row: (row["recall"], row["threshold"]))


def category_breakdown(pairs: list[dict], scores, threshold: float) -> dict:
    """Calculate errors per category at a fixed threshold."""
    predictions = np.asarray(scores, dtype=np.float64) >= threshold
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
        "p95_ms": singles[int(0.95 * (len(singles) - 1))],
        "batch_per_s": len(texts) / batch_seconds if batch_seconds else float("inf"),
    }


def evaluate(
    spec: str,
    pairs: list[dict],
    min_precision: float,
    runs: int,
    threshold: float | None = None,
) -> dict:
    from app.embeddings import create_embedder

    if any(not valid_label(pair.get("label")) for pair in pairs):
        raise ValueError("label must be integer 0 or 1")

    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("threshold must be finite")

    start = time.perf_counter()
    embedder = create_embedder(spec)
    load_seconds = time.perf_counter() - start

    labels = np.array([pair["label"] for pair in pairs])

    # Use float64 to avoid threshold rounding from float32 scores.
    scores = np.asarray(pair_scores(embedder, pairs), dtype=np.float64)

    texts = sorted({
        text
        for pair in pairs
        for text in (pair["a"], pair["b"])
    })

    common = {
        "model": spec,
        "dim": embedder.dim,
        "load_s": round(load_seconds, 2),
        "speed": time_embedder(embedder, texts, runs),
    }

    # Fixed-threshold mode must never inspect alternative thresholds.
    if threshold is not None:
        predicted = scores >= threshold

        return {
            **common,
            "mode": "fixed_threshold",
            "threshold_used": threshold,
            "at_threshold": _metrics(predicted, labels, threshold),
            "by_category": _breakdown(pairs, predicted),
        }

    # Development-only threshold selection.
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

        print(
            f"\n{result['model']} at threshold "
            f"{result['threshold_used']} on {pairs_path}: "
            f"TP {metrics['tp']}, FP {metrics['fp']}, "
            f"TN {metrics['tn']}, FN {metrics['fn']}, "
            f"precision {metrics['precision']:.1%}, "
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

    if (
        not math.isfinite(args.min_precision)
        or not 0.0 <= args.min_precision <= 1.0
    ):
        parser.error("--min-precision must be between 0 and 1")

    if args.held_out and args.threshold is None:
        parser.error("--held-out requires --threshold")

    if (
        Path(args.pairs).resolve().name.lower() == "test.jsonl"
        and args.threshold is None
    ):
        parser.error("held-out test.jsonl requires --threshold")

    pairs = load_pairs(args.pairs)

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
