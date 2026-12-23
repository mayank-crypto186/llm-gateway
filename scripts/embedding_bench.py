"""Benchmark embedding models for the semantic cache.

    python -m scripts.embedding_bench --models hashing fastembed:BAAI/bge-small-en-v1.5 \
        st:sentence-transformers/all-MiniLM-L6-v2 --pairs data/paraphrase_pairs.jsonl

For every model it reports:
  - speed: load time, latency for one prompt (p50/p95), and batch throughput. This latency is paid on every
    request that reaches the cache, so smaller is better.
  - quality: how well cosine similarity separates real paraphrases from look-alike questions that need a
    DIFFERENT answer, over a threshold sweep.
  - a recommended threshold.

How to read the quality numbers: a false positive (two different questions treated as the same) serves the
user the WRONG cached answer, which is much worse than a miss (just a normal provider call). So the recommended
threshold is the one with the highest recall among thresholds that keep precision at or above --min-precision.
"""
import argparse
import json
import statistics
import time

import numpy as np


def load_pairs(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_scores(embedder, pairs: list[dict]) -> np.ndarray:
    """Cosine similarity of each pair (vectors are normalized, so it is a row-wise dot product)."""
    a = embedder.embed_sync([p["a"] for p in pairs])
    b = embedder.embed_sync([p["b"] for p in pairs])
    return np.sum(a * b, axis=1)


def sweep(scores, labels, thresholds=None) -> list[dict]:
    """Confusion counts and metrics for 'treat as the same question when score >= threshold'."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    thresholds = np.round(np.arange(0.50, 1.0001, 0.01), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        predicted = scores >= t
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        tn = int(np.sum(~predicted & (labels == 0)))
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": precision, "recall": recall, "fpr": fpr, "f1": f1})
    return rows


def recommend(rows: list[dict], min_precision: float = 0.98) -> dict | None:
    """Highest-recall threshold whose precision is at least min_precision (ties: the higher, safer threshold)."""
    ok = [r for r in rows if r["precision"] >= min_precision and r["recall"] > 0]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["recall"], r["threshold"]))


def time_embedder(embedder, texts: list[str], runs: int = 30) -> dict:
    embedder.embed_sync(texts[:2])                                  # warm-up
    singles = []
    for i in range(runs):
        t = time.perf_counter()
        embedder.embed_sync([texts[i % len(texts)]])
        singles.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    embedder.embed_sync(texts)
    batch_s = time.perf_counter() - t
    singles.sort()
    return {"p50_ms": statistics.median(singles), "p95_ms": singles[int(0.95 * (len(singles) - 1))],
            "batch_per_s": len(texts) / batch_s if batch_s else float("inf")}


def evaluate(spec: str, pairs: list[dict], min_precision: float, runs: int) -> dict:
    from app.embeddings import create_embedder

    t = time.perf_counter()
    embedder = create_embedder(spec)
    load_s = time.perf_counter() - t

    labels = [p["label"] for p in pairs]
    scores = pair_scores(embedder, pairs)
    rows = sweep(scores, labels)
    texts = sorted({s for p in pairs for s in (p["a"], p["b"])})
    pos, neg = scores[np.array(labels) == 1], scores[np.array(labels) == 0]
    return {
        "model": spec, "dim": embedder.dim, "load_s": round(load_s, 2),
        "speed": time_embedder(embedder, texts, runs),
        "mean_paraphrase_score": float(pos.mean()), "mean_different_score": float(neg.mean()),
        "max_different_score": float(neg.max()), "min_paraphrase_score": float(pos.min()),
        "best_f1": max(r["f1"] for r in rows),
        "recommended": recommend(rows, min_precision), "sweep": rows,
        "worst_false_positives": [
            {"a": p["a"], "b": p["b"], "score": round(float(s), 3)}
            for p, s in sorted(zip(pairs, scores), key=lambda x: -x[1]) if p["label"] == 0][:3],
    }


def print_report(results: list[dict], min_precision: float) -> None:
    print(f"\nPrecision target for the recommended threshold: >= {min_precision}\n")
    print("| model | dim | load s | p50 ms | p95 ms | paraphrase avg | different avg | different max | best F1 | threshold | recall there |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        rec = r["recommended"]
        print(f"| {r['model']} | {r['dim']} | {r['load_s']} | {r['speed']['p50_ms']:.1f} | {r['speed']['p95_ms']:.1f} "
              f"| {r['mean_paraphrase_score']:.2f} | {r['mean_different_score']:.2f} | {r['max_different_score']:.2f} "
              f"| {r['best_f1']:.2f} | {rec['threshold'] if rec else 'none'} | {f'{rec['recall']:.0%}' if rec else '-'} |")
    for r in results:
        print(f"\nHighest-scoring look-alikes that are NOT the same question ({r['model']}):")
        for fp in r["worst_false_positives"]:
            print(f"  {fp['score']:.3f}  {fp['a']!r}  vs  {fp['b']!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["hashing"])
    p.add_argument("--pairs", default="data/paraphrase_pairs.jsonl")
    p.add_argument("--min-precision", type=float, default=0.98)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--out", help="write full results (including the threshold sweep) to this JSON file")
    args = p.parse_args()

    pairs = load_pairs(args.pairs)
    results = []
    for spec in args.models:
        try:
            results.append(evaluate(spec, pairs, args.min_precision, args.runs))
        except ImportError as exc:
            print(f"skipping {spec}: {exc} (pip install fastembed / sentence-transformers)")
    print_report(results, args.min_precision)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nfull results written to {args.out}")


if __name__ == "__main__":
    main()
