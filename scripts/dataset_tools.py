
"""Tools for building and checking the labeled paraphrase dataset behind the semantic cache threshold.

    python -m scripts.dataset_tools validate data/paraphrase_pairs.jsonl
    python -m scripts.dataset_tools split data/paraphrase_pairs.jsonl
    python -m scripts.dataset_tools mine prompts.txt --embedder fastembed:BAAI/bge-small-en-v1.5

Each line of the dataset is JSON:
{"a": ..., "b": ..., "label": 1 or 0, "category": ...}

label 1 = one cached answer would be correct and acceptable for both prompts.
label 0 = the correct answer differs, even slightly.

When unsure, label 0: a wrong cache hit costs far more than a miss.

Why split: pick the threshold on dev, then measure ONCE on test.
A threshold tuned and scored on the same pairs looks better than it will on real traffic.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict

POSITIVE_CATEGORIES = {
    "rephrase",
    "word_order",
    "casual_formal",
    "abbreviation_format",
    "typo",
}


def load(path: str) -> list[dict]:
    """Load JSONL dataset."""
    pairs = []

    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

    return pairs


def write(path: str, pairs: list[dict]) -> None:
    """Write pairs as JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for pair_data in pairs:
            f.write(json.dumps(pair_data, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def words(text: str) -> set[str]:
    """Extract lowercase alphanumeric words."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def valid_label(value) -> bool:
    """Accept only integer labels 0 and 1, excluding booleans."""
    return type(value) is int and value in (0, 1)


def validate(pairs: list[dict]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings).

    Errors mean the dataset must not be used until fixed.
    Warnings indicate suspicious pairs that need human review.
    """
    errors = []
    warnings = []
    seen = {}

    for i, p in enumerate(pairs, start=1):
        where = f"line {i}"

        if not isinstance(p, dict):
            errors.append(f"{where}: each pair must be a JSON object")
            continue

        if (
            not isinstance(p.get("a"), str)
            or not isinstance(p.get("b"), str)
            or not p["a"].strip()
            or not p["b"].strip()
        ):
            errors.append(f"{where}: missing or empty text")
            continue

        if not valid_label(p.get("label")):
            errors.append(
                f"{where}: label must be 0 or 1, got {p.get('label')!r}"
            )

        cat = p.get("category")

        if cat is not None and not isinstance(cat, str):
            errors.append(f"{where}: category must be a string")
            continue

        if not cat:
            warnings.append(
                f"{where}: no category "
                "(per-category analysis will lump it into 'unknown')"
            )

        if norm(p["a"]) == norm(p["b"]):
            errors.append(f"{where}: both texts are identical")

        key = frozenset([norm(p["a"]), norm(p["b"])])

        if key in seen:
            errors.append(f"{where}: duplicate of line {seen[key]}")

        seen[key] = i

        label = p.get("label")

        if cat in POSITIVE_CATEGORIES and label == 0:
            errors.append(
                f"{where}: category {cat!r} is a paraphrase category "
                "but label is 0"
            )

        if cat and cat not in POSITIVE_CATEGORIES and label == 1:
            errors.append(
                f"{where}: category {cat!r} is a different-meaning "
                "category but label is 1"
            )

        overlap = len(words(p["a"]) & words(p["b"])) / max(
            1, len(words(p["a"]) | words(p["b"]))
        )

        if label == 1 and overlap < 0.10:
            warnings.append(
                f"{where}: labeled paraphrase but the texts share "
                "almost no words, double-check it"
            )

        if (
            label == 0
            and overlap > 0.85
            and cat not in {"opposite", "number_change", "time"}
        ):
            warnings.append(
                f"{where}: labeled different but the texts are nearly "
                "identical, double-check it"
            )

    labels = Counter(
        p["label"]
        for p in pairs
        if isinstance(p, dict) and valid_label(p.get("label"))
    )

    if (
        labels[1]
        and labels[0]
        and min(labels[1], labels[0]) / max(labels[1], labels[0]) < 0.4
    ):
        warnings.append(
            f"label balance is lopsided "
            f"({labels[1]} paraphrases vs {labels[0]} different)"
        )

    return errors, warnings


def stats(pairs: list[dict]) -> str:
    """Summarize dataset labels and categories."""
    cats = defaultdict(lambda: [0, 0])

    for p in pairs:
        if not isinstance(p, dict) or not valid_label(p.get("label")):
            continue

        category = p.get("category") or "unknown"
        if not isinstance(category, str):
            category = "unknown"

        cats[category][p["label"]] += 1

    valid_pairs = [
        p for p in pairs
        if isinstance(p, dict) and valid_label(p.get("label"))
    ]

    lines = [
        f"{len(pairs)} pairs: "
        f"{sum(p['label'] for p in valid_pairs)} paraphrases, "
        f"{sum(1 - p['label'] for p in valid_pairs)} different",
        "",
        "| category | paraphrase | different |",
        "|---|---|---|",
    ]

    lines += [
        f"| {category} | {positive} | {negative} |"
        for category, (negative, positive) in sorted(cats.items())
    ]

    return "\n".join(lines)


def split(
    pairs: list[dict],
    test_fraction: float = 0.3,
) -> tuple[list[dict], list[dict]]:
    """Create a deterministic dev/test split with no shared prompts.

    Pairs sharing a prompt are kept together using connected components.
    """

    if (
        isinstance(test_fraction, bool)
        or not isinstance(test_fraction, (int, float))
        or not math.isfinite(test_fraction)
        or not 0 < test_fraction < 1
    ):
        raise ValueError("test_fraction must be strictly between 0 and 1")

    # Refuse malformed pairs instead of silently creating a bad split.
    errors, _ = validate(pairs)
    if errors:
        raise ValueError(
            "cannot split invalid dataset: " + "; ".join(errors)
        )

    parent = {}

    def find(x):
        parent.setdefault(x, x)

        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    for p in pairs:
        parent[find(norm(p["a"]))] = find(norm(p["b"]))

    groups = defaultdict(list)

    for p in pairs:
        groups[find(norm(p["a"]))].append(p)

    dev = []
    test = []

    for root in sorted(groups):
        bucket = (
            int(hashlib.sha256(root.encode()).hexdigest(), 16) % 1000
        ) / 1000

        (test if bucket < test_fraction else dev).extend(groups[root])

    return dev, test


def mine(
    prompts: list[str],
    embedder,
    known: set[frozenset],
    low: float,
    high: float,
    limit: int,
) -> list[dict]:
    """Find unlabeled prompt pairs in a similarity band."""

    if (
        isinstance(low, bool)
        or not isinstance(low, (int, float))
        or not math.isfinite(low)
    ):
        raise ValueError("low must be a finite number")

    if (
        isinstance(high, bool)
        or not isinstance(high, (int, float))
        or not math.isfinite(high)
    ):
        raise ValueError("high must be a finite number")

    if not 0 <= low <= high <= 1:
        raise ValueError("require 0 <= low <= high <= 1")

    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    # Embed the first spelling once per normalized identity. Each i < j
    # then represents exactly one unordered pair of distinct identities.
    display = {}
    for prompt in prompts:
        if isinstance(prompt, str) and prompt.strip():
            display.setdefault(norm(prompt), prompt.strip())
    prompts = list(display.values())
    identities = list(display)
    known = {frozenset(map(norm, pair)) for pair in known}

    if len(prompts) < 2 or limit == 0:
        return []

    vecs = embedder.embed_sync(prompts)
    sims = vecs @ vecs.T

    out = []

    for i in range(len(prompts)):
        for j in range(i + 1, len(prompts)):
            similarity = float(sims[i, j])

            key = frozenset((identities[i], identities[j]))

            if (
                low <= similarity <= high
                and key not in known
            ):
                out.append(
                    {
                        "a": prompts[i],
                        "b": prompts[j],
                        "label": None,
                        "category": None,
                        "similarity": round(similarity, 3),
                    }
                )

    out.sort(key=lambda p: -p["similarity"])

    return out[:limit]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    sub = ap.add_subparsers(dest="cmd", required=True)

    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("path")

    split_parser = sub.add_parser("split")
    split_parser.add_argument("path")
    split_parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.3,
    )
    split_parser.add_argument(
        "--dev-out",
        default="data/dev.jsonl",
    )
    split_parser.add_argument(
        "--test-out",
        default="data/test.jsonl",
    )

    mine_parser = sub.add_parser("mine")
    mine_parser.add_argument(
        "prompts_file",
        help="text file with one prompt per line",
    )
    mine_parser.add_argument(
        "--embedder",
        default="hashing",
    )
    mine_parser.add_argument(
        "--known",
        default="data/paraphrase_pairs.jsonl",
    )
    mine_parser.add_argument("--low", type=float, default=0.75)
    mine_parser.add_argument("--high", type=float, default=0.97)
    mine_parser.add_argument("--limit", type=int, default=100)
    mine_parser.add_argument(
        "--out",
        default="data/candidates.jsonl",
    )

    args = ap.parse_args(argv)

    if args.cmd == "validate":
        pairs = load(args.path)
        errors, warnings = validate(pairs)

        if not errors:
            print(stats(pairs))

        for warning in warnings:
            print("WARNING:", warning)

        for error in errors:
            print("ERROR:", error)

        print(
            "\nOK"
            if not errors
            else f"\n{len(errors)} error(s): fix them before using this dataset"
        )

        return 1 if errors else 0

    if args.cmd == "split":
        pairs = load(args.path)
        errors, _ = validate(pairs)

        if errors:
            print(
                "refusing to split an invalid dataset; run validate first"
            )
            return 1

        if not 0 < args.test_fraction < 1:
            ap.error(
                "--test-fraction must be strictly between 0 and 1"
            )

        dev, test = split(pairs, args.test_fraction)

        write(args.dev_out, dev)
        write(args.test_out, test)

        for name, part in (("dev", dev), ("test", test)):
            print(
                f"{name}: {len(part)} pairs "
                f"({sum(p['label'] for p in part)} paraphrases, "
                f"{sum(1 - p['label'] for p in part)} different)"
            )

        return 0

    from app.embeddings import create_embedder

    known_pairs = load(args.known)

    known_errors, _ = validate(known_pairs)
    if known_errors:
        print("known dataset is invalid; refusing to mine")
        return 1

    if not 0 <= args.low <= args.high <= 1:
        ap.error("require 0 <= --low <= --high <= 1")

    if args.limit < 0:
        ap.error("--limit must be non-negative")

    known = {
        frozenset([norm(p["a"]), norm(p["b"])])
        for p in known_pairs
    }

    with open(args.prompts_file, encoding="utf-8") as f:
        prompts = f.read().splitlines()

    candidates = mine(
        prompts,
        create_embedder(args.embedder),
        known,
        args.low,
        args.high,
        args.limit,
    )

    write(args.out, candidates)

    print(
        f"{len(candidates)} candidate pairs written to {args.out}. "
        "Fill in label (1/0) and category by hand, then append the "
        "finished lines to the dataset and run validate."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
