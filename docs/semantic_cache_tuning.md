# Offline semantic cache threshold evaluation

Production semantic reuse stays disabled. Exact-match caching is unchanged.
Run from the repository root with the gateway and development dependencies.
The [README](../README.md#offline-semantic-threshold-evaluation) gives a quick
hashing check. Real embedders require the optional packages in
`requirements-embeddings.txt` and locally available weights or download access.

## One tuning command

Use fresh report names and a new export directory. These PowerShell examples
export and replay the hashing baseline without downloading models.

```powershell
python -m scripts.tune_threshold --models hashing --scores-out run-scores --out run.md --json run.json
python -m scripts.tune_threshold --models hashing --dimensions 512 --scores-in run-scores --out replay.md
```

For a real comparison set the two revision variables to the actual artifact
revisions you verified locally. Revision labels record provenance. They do
not pin a download or independently verify model weights.

```powershell
python -m scripts.tune_threshold --models fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 --revisions $BgeRevision $MiniRevision --dev data/dev.jsonl --test data/test.jsonl --scores-out model-scores --out comparison.md
```

Exit 0 means the selected model reached the observed TEST precision target.
Exit 1 means no winner or failed TEST precision. Invalid inputs exit 2.
Missing optional packages are reported by model. Only replay complete exports
with the same model order. Missing files fail closed.

## Inputs and selection

Use UTF-8 JSONL, a JSON array or an object containing a `pairs` array, or a
CSV with a header. Use `a,b,label` and optional `category,note`. Use integer
labels 0 (different) and 1 (same), including both classes. An empty CSV note
means no note. Duplicate pairs in either orientation and self-pairs are invalid.
The tuner rejects a split containing a prompt over the gateway default of
2,000 characters rather than dropping rows. Do not use the full source as DEV.

1. Score normalized prompts once per distinct text per split using the
   gateway's `normalize_prompt`, `vector_literal`, float32 round trip and
   unit-vector cosine. This simulates storage preprocessing offline without
   claiming bit-for-bit PostgreSQL operator equivalence.
2. Sweep 0.50 through 1.00 in 0.01 increments on DEV only. Require precision
   >=98% and positive recall. Maximize recall, preferring higher thresholds
   on ties. Exclude models above 50 ms nearest-rank p95 single-prompt latency
   (30 timed calls by default). The gates can be tightened.
3. For every eligible model add `--margin` (default 0.01) to its own
   threshold, capped at 1.0. Recompute predictions on the same DEV scores at
   this exact threshold. Reject undefined or low precision and zero recall.
   Rank survivors by unrounded final recall, then lower p95. Rejections
   permit fallback on DEV only. If none survive, skip TEST and emit no settings.
4. Evaluate only the winner on TEST once at its locked threshold. No sweep,
   fallback or margin adjustment follows. A failure emits no settings. The
   report gives category errors, false positives and missed paraphrases.
   Reports and CSVs contain prompt text. Keep private data out of shared files.

## Held-out identity

Two checks serve different purposes.

- The reviewed LF bytes of `data/test.jsonl` must hash to SHA-256
  `e2c8d62d1fb815659fa7626dd6ac5a52da70ffb058b48198f37ab6d40a39ea6a`.
  Even a formatting change at this path requires review. Git enforces LF.
- A renamed or reformatted TEST input must hash to
  `67e3b0698fbd5509db99afc3e50e6185c9b72e8978a2411efd8147e8d9a3852f`
  after lowercasing and collapsing prompt whitespace with dataset_tools.norm,
  encoding compact sorted-key UTF-8 JSON and retaining row order, pair
  orientation, labels, categories and notes. The earlier unordered identity
  ignored notes and orientation. It is not an alternative accepted digest.
  Score the reviewed text even when a normalized copy is supplied.

DEV must share no normalized prompt with TEST. This cannot detect every
paraphrase. [Day 3 exposure](WEEK4_DAY3_DATASET_EVALUATION.md) affects 12 of
44 TEST pairs. Do not treat repeated TEST runs as independent experiments.
To revise the holdout, independently review the split and leakage, update
both pins and their tests together, and invalidate earlier score exports.

## Replay and evidence

Each `dev-N.csv` binds its zero-based model position to the expected model,
revision, dimension, normalization, run count, source mode, ordered raw dataset
fingerprint and individual rows. DEV timing values must agree across rows.
Supply the same options and one expected dimension per model. Hashing uses
`hashing-v1`. Only a qualified winner can consume `test.csv`, which must
match its exact fixed threshold, model identity and reviewed TEST rows.
Replay validates consistency, not authenticity. Use trusted files from
comparable hardware. Earlier score-only CSVs lack the required timing evidence.

The report separates the precision point estimate from statistical evidence.
It shows two-sided 95% Wilson intervals and a separate one-sided 95% screen
requiring positive recall, 100 positives, at least 10 negatives scoring >=0.80,
zero false positives and an upper FPR bound <=1%. At zero errors this needs
at least 268 negatives. TEST has only 24 negatives and 20 positives.
Even a perfect observed result is insufficient. Any displayed settings are
offline candidates only and must not be deployed.

## Day 7 offline check

Running `python -m scripts.tune_threshold --models hashing --out hashing-day7.md`
on 121 DEV pairs gave 66.67% maximum precision at positive recall for
512-dimensional hashing. Local p50/p95 were 0.039/0.105 ms. The command
exited 1 because no threshold met 98% precision. It did not score TEST.
No real embedding model was evaluated in this run.

The [gateway demo](WEEK4_DAY7_REPORT.md) checked exact matching only.
Changing “password” to “passcode” produced a MISS in both rotation cases.
The repeated prompt returned `X-Gateway-Cache-Match: exact`. Passing pgvector
storage tests establishes no model precision. No evaluated candidate met
the 98% requirement. Keep `SEMANTIC_CACHE_ENABLED=false` and reserve TEST
for a fixed threshold selected on DEV.

## Historical DEV results

Before this consolidation, PR #50 recorded maximum positive-recall precision
of 88.89% for BGE Small and 80.00% for MiniLM. Neither qualified. These were
earlier runs, not measurements with the consolidated preprocessing.
