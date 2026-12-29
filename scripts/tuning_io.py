"""Pair formats and strict, reproducible offline score interchange."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from app.semantic_cache import MAX_DIM, NORMALIZATION
from scripts.dataset_tools import norm


# Pinned from data/test.jsonl. Review updates per docs/semantic_cache_tuning.md.
CANONICAL_TEST_SHA256 = "67e3b0698fbd5509db99afc3e50e6185c9b72e8978a2411efd8147e8d9a3852f"


def dataset_fingerprint(pairs: list[dict]) -> str:
    """Preserve row order and all fields, normalizing only prompt identities."""
    rows = [dict(p, a=norm(p["a"]), b=norm(p["b"])) for p in pairs]
    encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _unique(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("duplicate JSON field")
    return result


def _csv(handle):
    reader = csv.DictReader(handle, strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)):
        raise ValueError("duplicate CSV column")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("invalid CSV row width")
    return rows


def _csv_note(pair):
    """Canonicalize only the CSV cell, never the fingerprinted pair."""
    note = pair.get("note")
    if note is None:
        return ""
    if not isinstance(note, str):
        raise ValueError("note must be a string or null")
    return note


def validate_notes(pairs):
    for pair in pairs:
        _csv_note(pair)


def read_pairs(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() == ".csv":
            rows = _csv(handle)
            for row in rows:
                if row.get("label") not in ("0", "1"):
                    raise ValueError("CSV label must be 0 or 1")
                row["label"] = int(row["label"])
                if row.get("note") == "":
                    del row["note"]
        elif path.suffix.lower() == ".jsonl":
            rows = [json.loads(line, object_pairs_hook=_unique) for line in handle if line.strip()]
        elif path.suffix.lower() == ".json":
            rows = json.load(handle, object_pairs_hook=_unique)
            if isinstance(rows, dict):
                rows = rows.get("pairs")
        else:
            raise ValueError("expected JSONL, JSON or CSV")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected a list of pairs")
    if any(set(row) - {"a", "b", "category", "label", "note"} for row in rows):
        raise ValueError("unexpected pair fields")
    validate_notes(rows)
    return rows


def metadata(model, revision, dimension, pairs, threshold, runs):
    for name in (model, revision):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]*", name):
            raise ValueError("invalid model or revision")
    if type(dimension) is not int or not 1 <= dimension <= MAX_DIM:
        raise ValueError("invalid dimension")
    if model == "hashing" and (dimension != 512 or revision != "hashing-v1"):
        raise ValueError("unexpected hashing metadata")
    # Unlike leakage identity, bind the actual case-sensitive inputs.
    raw = json.dumps(pairs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(model=model, revision=revision, dimension=str(dimension),
                normalization=NORMALIZATION, timing_runs=str(runs),
                fingerprint=hashlib.sha256(raw.encode()).hexdigest(),
                source_mode="development" if threshold is None else "fixed",
                threshold="" if threshold is None else str(threshold))


def _row(pair, meta):
    return {**meta, "a": pair["a"], "b": pair["b"], "label": str(pair["label"]),
            "category": pair.get("category") or "", "note": _csv_note(pair)}


def write_scores(path, pairs, scores, meta, speed):
    validate_notes(pairs)
    timing = {key: speed[key] for key in ("p50_ms", "p95_ms")} if speed else {}
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, [*_row(pairs[0], meta), *timing, "similarity"])
        writer.writeheader()
        for pair, score in zip(pairs, scores, strict=True):
            writer.writerow({**_row(pair, meta), **timing, "similarity": score})


def read_scores(path, pairs, meta):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = _csv(handle)
    if len(rows) != len(pairs):
        raise ValueError("score count mismatch")
    timing = {}
    if meta["source_mode"] == "development":
        timing = {key: rows[0].get(key, "") for key in ("p50_ms", "p95_ms")}
    scores = []
    for pair, row in zip(pairs, rows, strict=True):
        scores.append(float(row.pop("similarity", "")))
        if row != {**_row(pair, meta), **timing}:
            raise ValueError("score metadata or pair mismatch")
    speed = {key: float(value) for key, value in timing.items()}
    if speed and not (0 < speed["p50_ms"] <= speed["p95_ms"] < math.inf):
        raise ValueError("invalid replay timings")
    # evaluate() applies the same shape, finiteness and cosine checks as live scoring.
    return int(meta["dimension"]), scores, speed
