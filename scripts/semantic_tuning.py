"""Offline semantic threshold analysis. Never enables or configures the gateway."""
import argparse
import asyncio
import csv
import hashlib
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = ROOT / "data" / "test.jsonl"
# Reviewed 44-pair TEST split from PR #47; update only with a reviewed dataset change.
CANONICAL_TEST_SHA256 = "e34224e1ab55ca52314172610e552445b0472fd55bbd6f741e10f50197720bc4"
GRID = (.80, .85, .90, .92, .94, .95, .96, .97, .98, .99, 1.0)
DEFAULT_THRESHOLD = .95
DEFAULT_MAX_CHARS = 2000
TOLERANCE = 1e-6
STEP = Decimal("0.005")


class DataError(ValueError):
    pass


class EmbeddingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    same: bool
    category: str = "unknown"


@dataclass(frozen=True)
class Score:
    pair: Pair
    similarity: float


def identity(text):
    # Dataset leakage identity, not the gateway's exact prompt identity.
    return " ".join(text.lower().split())


def parse_label(value):
    if type(value) in (bool, int, float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        value = value.strip().lower().replace("-", "_").replace(" ", "_")
        if value in {"1", "true", "same", "paraphrase", "duplicate", "equivalent", "positive", "same_meaning"}:
            return True
        if value in {"0", "false", "different", "not_same", "not_duplicate", "negative", "distinct", "different_meaning"}:
            return False
    raise DataError("invalid pair label")


def read_records(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            if path.suffix.lower() == ".csv":
                return list(csv.DictReader(handle))
            if path.suffix.lower() == ".jsonl":
                return [json.loads(line) for line in handle if line.strip()]
            if path.suffix.lower() == ".json":
                data = json.load(handle)
                data = data.get("pairs") if isinstance(data, dict) else data
                if isinstance(data, list):
                    return data
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as exc:
        raise DataError(f"cannot read {path.name}: {type(exc).__name__}") from exc
    raise DataError("expected JSONL, JSON pair list, or CSV")


def record_pair(row):
    if not isinstance(row, dict):
        raise DataError("expected a pair object")

    def pick(*names):
        found = [row[name] for name in names if name in row]
        if len(found) > 1:
            raise DataError("ambiguous pair fields")
        return found[0] if found else None

    a = pick("a", "text_a", "sentence1", "question1")
    b = pick("b", "text_b", "sentence2", "question2")
    label = parse_label(pick("label", "same", "is_paraphrase", "is_duplicate"))
    cat = row.get("category") or "unknown"
    if not isinstance(a, str) or not isinstance(b, str) or not a.strip() or not b.strip():
        raise DataError("pair text must be nonempty strings")
    if not isinstance(cat, str):
        raise DataError("category must be text")
    # Preserve original text for the gateway's length and normalization rules.
    if identity(a) == identity(b):
        raise DataError("self-pair under normalized dataset identity")
    return Pair(a, b, label, cat)


def require_classes(pairs):
    if {p.same for p in pairs} != {True, False}:
        raise DataError("need both same-meaning and different-meaning pairs")


def unique_pairs(pairs, *, reject_duplicates=False):
    seen = {}
    for pair in pairs:
        key = frozenset((identity(pair.a), identity(pair.b)))
        if key in seen:
            if seen[key].same != pair.same:
                raise DataError("contradictory duplicate pair")
            if reject_duplicates:
                raise DataError("duplicate score record")
        else:
            seen[key] = pair
    result = list(seen.values())
    require_classes(result)
    return result


def load_pairs(path):
    raw = [record_pair(row) for row in read_records(path)]
    pairs = unique_pairs(raw)
    return pairs, len(raw) - len(pairs)


def guard_development(pairs, *, held_out=None):
    # Missing or modified canonical holdout must fail closed, including CSV replay.
    test = load_reviewed_holdout(held_out)
    protected = {identity(t) for p in test for t in (p.a, p.b)}
    if any(identity(t) in protected for p in pairs for t in (p.a, p.b)):
        raise DataError("held-out prompt overlap: use one fixed --threshold or --check")



def normalized_pair_fingerprint(pairs):
    """Identify labelled pairs independently of path, JSON formatting and order."""
    rows = []
    for p in pairs:
        a, b = sorted((identity(p.a), identity(p.b)))
        rows.append((a, b, p.same, p.category))
    packed = json.dumps(sorted(rows), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def load_reviewed_holdout(path=None):
    """Fail closed if the on-disk holdout differs from the reviewed fingerprint."""
    canonical, duplicates = load_pairs(HELD_OUT if path is None else path)
    if duplicates:
        raise DataError("canonical held-out dataset contains duplicate pairs")
    if normalized_pair_fingerprint(canonical) != CANONICAL_TEST_SHA256:
        raise DataError("canonical held-out dataset fingerprint mismatch; review data/test.jsonl")
    return canonical


def guard_held_out(pairs):
    """Require the complete reviewed labelled holdout, not merely a fixed threshold."""
    load_reviewed_holdout()
    if normalized_pair_fingerprint(pairs) != CANONICAL_TEST_SHA256:
        raise DataError("--held-out requires the complete canonical data/test.jsonl dataset")
    return CANONICAL_TEST_SHA256


def valid_similarity(value):
    if isinstance(value, bool):
        raise DataError("similarity must be numeric")
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataError("invalid similarity") from exc
    if not math.isfinite(value) or not -1-TOLERANCE <= value <= 1+TOLERANCE:
        raise DataError("similarity must be finite and within cosine bounds")
    return min(1.0, max(-1.0, value))


def threshold_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise DataError("threshold must be in (0, 1]")
    return float(value)


def unit_vector(values):
    # Stable even for very large/small vectors; values were quantized for pgvector.
    if not values or any(not math.isfinite(x) for x in values):
        raise DataError("invalid vector")
    peak = max(map(abs, values))
    if peak == 0:
        raise DataError("zero vector")
    scaled = [x / peak for x in values]
    length = math.sqrt(math.fsum(x*x for x in scaled))
    return [x / length for x in scaled]


def cosine(a, b):
    if len(a) != len(b):
        raise DataError("vector dimensions differ")
    return valid_similarity(math.fsum(x*y for x, y in zip(unit_vector(a), unit_vector(b), strict=True)))


async def score_pairs(embedder, pairs, timeout=30.0):
    # Reuse B's actual preprocessing and float32 serialization, never a fake factory
    # or an independently selected gateway model.
    import numpy as np
    from app.semantic_cache import normalize_prompt, vector_literal

    vectors = {}
    dim = embedder.dim
    for pair in pairs:
        for text in (pair.a, pair.b):
            normalized = normalize_prompt(text)
            if normalized in vectors:
                continue
            try:
                batch = np.asarray(await asyncio.wait_for(embedder.embed([normalized]), timeout))
                if batch.shape != (1, dim):
                    raise ValueError("unexpected embedding shape")
                values = json.loads(vector_literal(batch[0], dim))
                vectors[normalized] = unit_vector(values)
            except Exception as exc:
                raise EmbeddingError(f"embedding failed ({type(exc).__name__}); no partial report") from exc
    return [
        Score(p, valid_similarity(math.fsum(x*y for x, y in zip(
            vectors[normalize_prompt(p.a)], vectors[normalize_prompt(p.b)], strict=True
        ))))
        for p in pairs
    ]


def wilson(k, n, confidence=.95):
    """Approximate one-sided Wilson bounds; not a deployment guarantee."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or not .5 < confidence < 1:
        raise DataError("invalid Wilson parameters")
    if not n:
        return 0., 1.
    z = statistics.NormalDist().inv_cdf(confidence)
    p = k/n
    denom = 1 + z*z/n
    center = p + z*z/(2*n)
    width = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0., (center-width)/denom), min(1., (center+width)/denom)


def min_negatives_for(max_fp_rate=.01, confidence=.95):
    if not 0 < max_fp_rate < 1 or not .5 < confidence < 1:
        raise DataError("invalid evidence requirements")
    z = statistics.NormalDist().inv_cdf(confidence)
    required = z*z * (1/max_fp_rate - 1)
    if not math.isfinite(required):
        raise DataError("false-hit target too small")
    return max(1, math.ceil(required))


def metrics(scored, threshold, confidence=.95):
    threshold = threshold_value(threshold)
    tp = fp = tn = fn = 0
    for item in scored:
        hit = valid_similarity(item.similarity) >= threshold
        if item.pair.same:
            tp += int(hit)
            fn += int(not hit)
        else:
            fp += int(hit)
            tn += int(not hit)
    pos, neg = tp+fn, fp+tn
    return dict(threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                positives=pos, negatives=neg,
                recall=tp/pos if pos else None, recall_lower=wilson(tp,pos,confidence)[0] if pos else None,
                precision=tp/(tp+fp) if tp+fp else None,
                fpr=fp/neg if neg else None, fpr_upper=wilson(fp,neg,confidence)[1] if neg else None)


def recommend(scored, *, current=DEFAULT_THRESHOLD, margin=.02, floor=.90,
              confidence=.95, max_fp_rate=.01, hard_level=.80, min_hard=10):
    require_classes([s.pair for s in scored])
    current, floor, hard_level = map(threshold_value, (current, floor, hard_level))
    if not math.isfinite(margin) or not 0 <= margin <= 1 or type(min_hard) is not int or min_hard < 0:
        raise DataError("invalid recommendation options")
    need = min_negatives_for(max_fp_rate, confidence)
    pos = [valid_similarity(s.similarity) for s in scored if s.pair.same]
    neg = [valid_similarity(s.similarity) for s in scored if not s.pair.same]
    max_neg = max(neg)
    hard = sum(v >= hard_level for v in neg)
    notes = []
    if len(neg) < need:
        notes.append(f"Need at least {need} negatives; got {len(neg)} (one-sided Wilson bound).")
    if hard < min_hard:
        notes.append(f"Need at least {min_hard} score-hard negatives; got {hard}.")
    if len(pos) < 100:
        notes.append(f"Need at least 100 positive pairs; got {len(pos)}.")
    raw = max(Decimal(str(floor)), Decimal(str(max_neg)) + Decimal(str(margin)))
    candidate = (raw/STEP).to_integral_value(rounding=ROUND_CEILING)*STEP
    if candidate <= Decimal(str(max_neg)):
        candidate += STEP
    rec = dict(verdict="unsafe", candidate=None, selected=None, max_negative=max_neg,
               min_positive=min(pos), hard_negatives=hard, needed_negatives=need, notes=notes)
    if candidate > 1:
        notes.append("No threshold in (0,1] meets the requested margin and strictly excludes observed negatives.")
        return rec
    candidate = float(candidate)
    evidence = metrics(scored, candidate, confidence)
    enough = (not notes and evidence["fp"] == 0 and evidence["fpr_upper"] <= max_fp_rate
              and evidence["precision"] is not None and evidence["precision"] >= .98
              and evidence["recall"] > 0)
    selected = candidate if enough else max(candidate, current, DEFAULT_THRESHOLD)
    final = metrics(scored, selected, confidence)
    if not enough:
        notes.append("Weak evidence: keep at least the current default; do not change configuration.")
    if not final["tp"]:
        notes.append("No positive hits at selected threshold; no useful reuse established.")
    rec.update(verdict="development_candidate" if enough else "weak_evidence",
               candidate=candidate, selected=selected, metrics=final)
    return rec


def fingerprint(pairs):
    # Include original texts and labels in replay provenance.
    packed = sorted(json.dumps(asdict(p), sort_keys=True, ensure_ascii=False) for p in pairs)
    return hashlib.sha256(json.dumps(packed, ensure_ascii=False).encode("utf-8")).hexdigest()


META = ("model", "revision", "dimension", "normalization", "source_mode", "fingerprint")
FIELDS = ("a", "b", "label", "category", "similarity", *META)


def write_scores(path, scored, metadata):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for s in scored:
            writer.writerow(dict(a=s.pair.a, b=s.pair.b, label=int(s.pair.same),
                                 category=s.pair.category, similarity=format(s.similarity, ".17g"), **metadata))


def load_scores(path):
    records = read_records(path)
    if not records:
        raise DataError("empty scores file")
    if any(not isinstance(row, dict) or not set(FIELDS) <= row.keys() for row in records):
        raise DataError("scores CSV lacks required metadata")
    meta = {k: records[0][k] for k in META}
    if any(not isinstance(v, str) or not v.strip() for v in meta.values()):
        raise DataError("missing score provenance")
    if not meta["dimension"].isdigit() or int(meta["dimension"]) <= 0 or meta["source_mode"] not in {"development","fixed"}:
        raise DataError("invalid score provenance")
    if any(any(row[k] != meta[k] for k in META) for row in records):
        raise DataError("mixed score provenance")
    scored = [Score(record_pair(row), valid_similarity(row["similarity"])) for row in records]
    pairs = unique_pairs([s.pair for s in scored], reject_duplicates=True)
    if fingerprint(pairs) != meta["fingerprint"]:
        raise DataError("scores dataset fingerprint mismatch")
    return scored, meta


def make_report(scored, meta, *, fixed=None, current=.95, margin=.02, floor=.90,
                confidence=.95, max_fp_rate=.01, hard_level=.80, min_hard=10,
                thresholds=GRID, held_out=False):
    pairs = [s.pair for s in scored]
    require_classes(pairs)
    held_out_fingerprint = None
    if held_out:
        if fixed is None:
            raise DataError("--held-out requires --threshold or --check")
        held_out_fingerprint = guard_held_out(pairs)
        if meta["source_mode"] != "fixed":
            raise DataError("held-out scores must originate from fixed-threshold evaluation")
    if fixed is None:
        guard_development([s.pair for s in scored])
        if meta["source_mode"] != "development":
            raise DataError("fixed-threshold scores cannot be used for tuning")
        rec = recommend(scored, current=current, margin=margin, floor=floor, confidence=confidence,
                        max_fp_rate=max_fp_rate, hard_level=hard_level, min_hard=min_hard)
        chosen = rec["selected"] if rec["selected"] is not None else current
        grid = sorted(set((*thresholds, current, chosen)))
    else:
        rec, chosen, grid = None, threshold_value(fixed), [fixed]
    categories = {c: metrics([s for s in scored if s.pair.category == c], chosen, confidence)
                  for c in sorted({s.pair.category for s in scored})}
    report = dict(mode="fixed_threshold" if fixed is not None else "development",
                  metadata=meta, confidence=confidence, production_reuse_authorized=False,
                  metrics=metrics(scored, chosen, confidence),
                  thresholds=[metrics(scored, t, confidence) for t in grid],
                  categories=categories, recommendation=rec)
    if held_out_fingerprint is not None:
        report["held_out_verified"] = True
        report["held_out_normalized_fingerprint"] = held_out_fingerprint
    if fixed is None:
        report["closest_wrong"] = [
            dict(a=s.pair.a, b=s.pair.b, category=s.pair.category, similarity=s.similarity)
            for s in sorted((s for s in scored if not s.pair.same), key=lambda s:-s.similarity)[:10]
        ]
    return report


def render_markdown(report):
    def rate(v):
        return "undefined" if v is None else f"{v:.2%}"

    def cell(v):
        return str(v).replace("|", r"\|").replace("\n", " ").replace("\r", " ").replace("<", "&lt;").replace(">", "&gt;")

    meta = report["metadata"]
    confidence = report["confidence"]
    lines = [
        "## Offline semantic threshold evaluation", "",
        f"- Mode: {report['mode']}",
        f"- Model: {cell(meta['model'])}; revision: {cell(meta['revision'])}; dimension: {cell(meta['dimension'])}",
        f"- Dataset fingerprint: {meta['fingerprint']}",
        f"- Approximate one-sided Wilson bounds, {confidence:.0%} confidence.",
        "- This offline tool never enables production semantic reuse.", "",
        "| Threshold | TP / positive | FP / negative | Precision | Recall | Recall lower | FPR upper |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if report.get("held_out_verified"):
        lines.insert(3, "- Held-out identity: verified against canonical data/test.jsonl "
                        f"({report['held_out_normalized_fingerprint']}).")
    for m in report["thresholds"]:
        lines.append(f"| {m['threshold']:.4f} | {m['tp']}/{m['positives']} | {m['fp']}/{m['negatives']} | "
                     f"{rate(m['precision'])} | {rate(m['recall'])} | {rate(m['recall_lower'])} | {rate(m['fpr_upper'])} |")
    rec = report["recommendation"]
    if rec is not None:
        lines += ["", f"Development verdict: **{rec['verdict']}**; review threshold: {rec['selected']}."]
        lines += [f"- {note}" for note in rec["notes"]]
    lines += ["", "| Category | TP / positive | FP / negative |", "|---|---:|---:|"]
    for cat, m in report["categories"].items():
        lines.append(f"| {cell(cat)} | {m['tp']}/{m['positives']} | {m['fp']}/{m['negatives']} |")
    if report.get("closest_wrong"):
        lines += ["", "Closest different-meaning pairs (development only):"]
        for s in report["closest_wrong"]:
            lines.append(f"- {s['similarity']:.6f} [{cell(s['category'])}]: {cell(s['a'])} / {cell(s['b'])}")
    lines += ["", "Pairwise metrics do not measure live cache accuracy. Development-selected thresholds need independent fixed evaluation."]
    return "\n".join(lines) + "\n"


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise DataError(message)


def parse_args(argv):
    p = ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("pairs", nargs="?")
    source.add_argument("--scores-in")
    source.add_argument("--pair", nargs=2)
    p.add_argument("--model", help="actual app.embeddings model spec (e.g. hashing)")
    p.add_argument("--revision", help="record an explicit model artifact revision; mandatory for non-hashing")
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("--timeout", type=float, default=30.)
    p.add_argument("--keep-at-least", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--margin", type=float, default=.02)
    p.add_argument("--floor", type=float, default=.90)
    p.add_argument("--max-fp-rate", type=float, default=.01)
    p.add_argument("--confidence", type=float, default=.95)
    p.add_argument("--hard-level", type=float, default=.80)
    p.add_argument("--min-hard", type=int, default=10)
    p.add_argument("--thresholds", type=lambda s: tuple(float(t) for t in s.split(",")), default=GRID)
    fixed = p.add_mutually_exclusive_group()
    fixed.add_argument("--threshold", type=float)
    fixed.add_argument("--check", type=float)
    p.add_argument("--held-out", action="store_true",
                   help="require the complete canonical labelled test dataset and a fixed threshold")
    p.add_argument("--scores-out")
    p.add_argument("--markdown")
    p.add_argument("--json")
    return p.parse_args(argv)


async def run(args):
    if args.max_chars < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise DataError("invalid max-chars or timeout")
    current = max(DEFAULT_THRESHOLD, threshold_value(args.keep_at_least))
    fixed = args.threshold if args.threshold is not None else args.check
    if fixed is not None:
        threshold_value(fixed)
    if args.held_out and fixed is None:
        raise DataError("--held-out requires --threshold or --check")
    if not .5 < args.confidence < 1 or not 0 < args.max_fp_rate < 1:
        raise DataError("invalid confidence or false-hit target")
    if not math.isfinite(args.margin) or not 0 <= args.margin <= 1 or args.min_hard < 0:
        raise DataError("invalid margin or minimum hard negatives")
    for t in (*args.thresholds, args.floor, args.hard_level):
        threshold_value(t)
    if args.pair and (fixed is not None or args.held_out or any((args.scores_out,args.markdown,args.json))):
        raise DataError("--pair is diagnostic only")
    if any(Path(p).suffix.lower() != ".csv" for p in (args.scores_in, args.scores_out) if p):
        raise DataError("score input and output must be CSV files")
    output_paths = [Path(p).resolve() for p in (args.scores_out,args.markdown,args.json) if p]
    forbidden = {HELD_OUT.resolve(), (ROOT/"data/dev.jsonl").resolve(), (ROOT/"data/paraphrase_pairs.jsonl").resolve()}
    forbidden.update(Path(p).resolve() for p in (args.pairs,args.scores_in) if p)
    if len(set(output_paths)) != len(output_paths) or any(p in forbidden for p in output_paths):
        raise DataError("output would overwrite input or protected dataset")
    skipped = duplicates = 0

    if args.scores_in:
        if args.model or args.revision:
            raise DataError("scores replay uses recorded model metadata")
        scored, meta = load_scores(args.scores_in)
    else:
        if not args.model or (args.model != "hashing" and not args.revision):
            raise DataError("specify --model and, for non-hashing models, --revision")
        revision = args.revision or "hashing-v1"
        if not revision.strip():
            raise DataError("empty revision")
        if args.pair:
            if not all(t.strip() for t in args.pair):
                raise DataError("diagnostic texts must be nonempty")
            pairs = [Pair(*args.pair, True)]
        else:
            pairs, duplicates = load_pairs(args.pairs)
            if args.held_out:
                if duplicates:
                    raise DataError("held-out input contains duplicate pairs")
                guard_held_out(pairs)
            elif fixed is None:
                guard_development(pairs)
        eligible = [p for p in pairs if max(len(p.a),len(p.b)) <= args.max_chars]
        skipped = len(pairs)-len(eligible)
        if args.held_out and skipped:
            raise DataError("held-out evaluation cannot exclude overlong pairs")
        if args.pair and not eligible:
            raise DataError("pair exceeds max-chars")
        if not args.pair:
            require_classes(eligible)
        from app.embeddings import create_embedder
        from app.semantic_cache import NORMALIZATION
        try:
            embedder = await asyncio.to_thread(create_embedder, args.model)
        except Exception as exc:
            raise EmbeddingError(f"cannot create model ({type(exc).__name__})") from exc
        scored = await score_pairs(embedder, eligible, args.timeout)
        if args.pair:
            score = scored[0].similarity
            print(f"similarity: {score:.6f}; pair threshold comparison: {score >= current}; not a gateway hit guarantee")
            return 0
        meta = dict(model=embedder.name, revision=revision, dimension=str(embedder.dim),
                    normalization=NORMALIZATION, source_mode="fixed" if fixed is not None else "development",
                    fingerprint=fingerprint(eligible))
    report = make_report(scored, meta, fixed=fixed, current=current, margin=args.margin, floor=args.floor,
                         confidence=args.confidence, max_fp_rate=args.max_fp_rate, hard_level=args.hard_level,
                         min_hard=args.min_hard, thresholds=args.thresholds, held_out=args.held_out)
    report.update(skipped_too_long=None if args.scores_in else skipped,
                  duplicates_dropped=None if args.scores_in else duplicates,
                  scores_replay=bool(args.scores_in))
    rendered = render_markdown(report)
    if args.scores_in:
        rendered += "\nReplay includes only previously scored pairs; original excluded counts are not recorded.\n"
    else:
        rendered += f"\nExcluded {skipped} overlong pairs; dropped {duplicates} duplicates.\n"
    print(rendered)
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.scores_out:
        # Fixed evaluation output cannot later become development input.
        write_scores(args.scores_out, scored, {**meta, "source_mode":"fixed" if fixed is not None else meta["source_mode"]})
    if args.markdown:
        Path(args.markdown).write_text(rendered, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    if args.check is not None:
        return 3 if report["metrics"]["fp"] else 0
    return 0


def main(argv=None):
    try:
        return asyncio.run(run(parse_args(argv)))
    except (DataError, OSError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (EmbeddingError, ImportError) as exc:
        print(f"embedding error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
