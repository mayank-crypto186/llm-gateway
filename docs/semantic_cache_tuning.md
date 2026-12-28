# Semantic cache: model and threshold tuning

## Running the tuner

From the repository root with the optional embedding dependencies installed, use a separate output path to preserve this guide. The default output would replace it.

```powershell
python -m scripts.tune_threshold --models fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 --dev data/dev.jsonl --test data/test.jsonl --out "$env:TEMP/semantic-cache-run.md"
```

Select on 121 DEV pairs. Require precision >= 98% and p95 <= 50 ms by default. Rank qualifying models by unrounded recall, breaking ties by lower p95. Add 0.01 to the chosen threshold and cap it at 1.0.

Recheck the winner on DEV at that exact adjusted threshold. Raising the threshold can remove true positives while retaining false positives, or eliminate all matches. Undefined precision, precision below target or zero recall stops the run without trying another model, scoring TEST or emitting settings. Invalid scores also stop evaluation.

Only after this check does the tuner score TEST once, without sweeping thresholds or timing TEST prompts. A failed TEST produces no settings. Even a passing point estimate on this small [historically overlapping split](WEEK4_DAY3_DATASET_EVALUATION.md) cannot establish production safety. Settings are offline candidates only. Keep production semantic reuse disabled.

## Canonical TEST identity

Before model initialization, the tuner validates both datasets, rejects shared normalized prompts and compares TEST with the reviewed SHA-256 digest pinned in `scripts/tune_threshold.py`. It preserves row order, pair orientation, labels, categories, notes and all other fields. It lowercases prompts and collapses whitespace, then serializes the rows as compact UTF-8 JSON with sorted object keys. Renaming the file or changing JSON formatting does not change its identity.

For an intentional dataset revision, review the row changes and historical exposure, validate both splits and regenerate the digest from the reviewed canonical file:

```powershell
python -m scripts.dataset_tools validate data/dev.jsonl
python -m scripts.dataset_tools validate data/test.jsonl
python -c "from scripts.tune_threshold import dataset_fingerprint, load_pairs; print(dataset_fingerprint(load_pairs('data/test.jsonl')))"
```

Update `CANONICAL_TEST_SHA256` alongside the reviewed dataset change, rerun the tuning and dataset tests, and review both changes together. Never derive the expected digest from a caller's `--test` path.

## Previously recorded benchmark

## 1. Models compared on DEV

Max precision covers DEV thresholds with positive recall. A dash means no qualifying threshold.

| Model | Dim | p50 ms | p95 ms | Max precision | Threshold | Precision | Recall |
|---|---|---|---|---|---|---|---|
| fastembed:BAAI/bge-small-en-v1.5 | 384 | 7.679 | 8.889 | 88.89% | - | - | - |
| fastembed:sentence-transformers/all-MiniLM-L6-v2 | 384 | 4.294 | 4.788 | 80.00% | - | - | - |

For example, even with 0 false positives among 24 negative examples, the upper 95% Wilson bound is still approximately 14%. A small sample cannot establish production safety.

No model qualified, so the semantic cache should not be enabled yet. TEST was not evaluated.
