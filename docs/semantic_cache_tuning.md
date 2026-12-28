# Semantic cache: model and threshold tuning

## Running the tuner

From the repository root with the optional embedding dependencies installed, use a separate output path to preserve this guide. The default output would replace it.

```powershell
python -m scripts.tune_threshold --models fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 --dev data/dev.jsonl --test data/test.jsonl --out "$env:TEMP/semantic-cache-run.md"
```

## Selection and fallback on DEV

1. For each model, use the 121 DEV pairs to find the highest positive recall at or above the precision target (default 98%). If thresholds tie on recall, prefer the higher threshold.
2. Exclude models without a qualifying threshold or with DEV p95 above the budget (default 50 ms). Rank the rest by unrounded DEV recall, breaking ties by lower p95.
3. In rank order, calculate `min(1.0, candidate_threshold + margin)` for each candidate. The default margin is 0.01. Recheck DEV at that exact value without rounding to the sweep grid.
4. A higher threshold can remove true positives while retaining false positives, or eliminate all matches. If precision is undefined or below target, or recall is zero, record the reason and try the next candidate. Invalid scores stop evaluation.

Stop at the first candidate that passes. If none qualifies, the report lists the rejections, TEST remains unscored, no settings are emitted and the CLI exits with code 1.

## One held-out evaluation

Score TEST once for the selected model at its final threshold, without sweeping thresholds or timing TEST prompts. A failed TEST produces no settings and never triggers fallback. Choosing another model based on TEST would turn the holdout into selection data and bias the reported performance.

The recorded DEV results below fall short of 98% precision for both models. Even a passing point estimate on this small [historically overlapping split](WEEK4_DAY3_DATASET_EVALUATION.md) cannot establish production safety. Settings are offline candidates only. Keep production semantic reuse disabled.

## Canonical TEST identity

Before model initialization, the tuner validates both datasets, rejects shared normalized prompts and compares TEST with the reviewed SHA-256 digest pinned in `scripts/tune_threshold.py`. It preserves row order, pair orientation, labels, categories, notes and all other fields. It lowercases prompts and collapses whitespace, then serializes the rows as compact UTF-8 JSON with sorted object keys. Renaming the file or changing JSON formatting does not change its identity.

For an intentional dataset revision, review the row changes and historical exposure, validate both splits and regenerate the digest from the reviewed canonical file:

```powershell
python -m scripts.dataset_tools validate data/dev.jsonl
python -m scripts.dataset_tools validate data/test.jsonl
python -c "from scripts.tune_threshold import dataset_fingerprint, load_pairs; print(dataset_fingerprint(load_pairs('data/test.jsonl')))"
```

Update `CANONICAL_TEST_SHA256` alongside the reviewed dataset change, rerun the tuning and dataset tests, and review both changes together. Never derive the expected digest from a caller's `--test` path.

## Pending coordination with Person A on PR #51

PR #50 currently reads JSONL only. CSV score replay and the additional input formats from PR #51 have not been integrated. The proposed consolidation keeps `scripts/tune_threshold.py` as the single selection and reporting CLI and `scripts/embedding_bench.py` as the shared scoring and metrics implementation.

1. Adapt the JSON/CSV readers and score import/export from PR #51's `scripts/semantic_tuning.py` into shared I/O helpers. Route all formats through the existing label, duplicate, overlap and pinned TEST checks. Do not derive the trusted digest from the input file.
2. Bind each score file to the model, revision, dimension, normalization, split, source mode and dataset fingerprint. Reject missing or mixed provenance, duplicate or missing rows and invalid cosines. Record DEV p95 and timing context separately. Without compatible timing evidence, require fresh DEV timing before selecting a model.
3. Replay validated DEV scores through the same ranking, margin checks and multi-model fallback. Restrict TEST replay to reproducing an already fixed model and threshold with matching provenance and the pinned TEST fingerprint. Never feed TEST scores into selection.
4. Port the relevant `tests/test_semantic_tuning.py` cases into the shared test suite and verify live/replay parity. Consolidate `docs/semantic-cache-tuning.md` into this guide and update README links before retiring the competing CLI.

## Previously recorded DEV benchmark

Max precision covers DEV thresholds with positive recall. A dash means no qualifying threshold.

| Model | Dim | p50 ms | p95 ms | Max precision | Threshold | Precision | Recall |
|---|---|---|---|---|---|---|---|
| fastembed:BAAI/bge-small-en-v1.5 | 384 | 7.679 | 8.889 | 88.89% | - | - | - |
| fastembed:sentence-transformers/all-MiniLM-L6-v2 | 384 | 4.294 | 4.788 | 80.00% | - | - | - |

For example, even with 0 false positives among 24 negative examples, the upper 95% Wilson bound is still approximately 14%. A small sample cannot establish production safety.

No model qualified, so the semantic cache should not be enabled yet. TEST was not evaluated.
