# Week 4 Day 4 — Offline semantic threshold tuning

## Status and scope

This tool is an offline evaluation aid, not a production model-selection or
enablement mechanism. No gateway settings, model factory, database schema, or
request-path code are changed. The semantic runtime remains outside this task.
Run against a branch containing the reviewed Day 3 hook, semantic storage,
and dataset tooling. The checked-in test set is mandatory for development
leakage checks.

## Install and run

From the repository root in the existing virtual environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs tests/test_semantic_tuning.py
python -m scripts.semantic_tuning --help
python -m scripts.semantic_tuning --pair "How do I cache data?" "How can I cache data?" --model hashing
```

The hashing embedder is the deterministic baseline, not a selected production
model. If the reviewed dev/test split is available, produce a development
report before doing any held-out evaluation:

```bash
mkdir -p loadtests/results
python -m scripts.semantic_tuning data/dev.jsonl --model hashing \
  --scores-out loadtests/results/w4d4-hashing-dev.csv \
  --json loadtests/results/w4d4-hashing-dev.json \
  --markdown loadtests/results/w4d4-hashing-dev.md
```

The optional model specs are those provided by `app.embeddings.create_embedder`
(e.g. `fastembed:BAAI/bge-small-en-v1.5` or
`st:sentence-transformers/all-MiniLM-L6-v2`). Install the optional
`requirements-embeddings.txt` dependencies only for model evaluation.
Record the actual model artifact revision with `--revision` after checking the
local artifact. The existing factory does not pin or independently verify that
revision, so the metadata is a record supplied by the evaluator, not attestation.
Record the package versions, artifact revision and Git commit with each report.

Use `--max-chars` and `--keep-at-least` to reflect the applicable experimental
settings (defaults 2000 and 0.95). A score is computed with the real storage
normalization and float32 vector serialization; the raw pair text is retained
for the length rule. The tool requires the imported storage dependencies but
does not connect to PostgreSQL, Redis, providers or the running app. The
per-prompt timeout is cooperative: model inference in a worker thread cannot
necessarily be interrupted immediately. Invalid or zero embeddings fail the
run instead of silently removing hard cases.

To reproduce the development threshold sweep without the model:

```bash
python -m scripts.semantic_tuning \
  --scores-in loadtests/results/w4d4-hashing-dev.csv \
  --json loadtests/results/w4d4-hashing-replay.json
```

Supported raw formats: JSONL, JSON array (or object with a `pairs` array), and
CSV. Text aliases include a/b, text_a/text_b, sentence1/sentence2 and
question1/question2. The default labels are same/different or 1/0. Categories
are optional. Unordered duplicates are collapsed, contradictory duplicates
and normalized self-pairs rejected. The input must include both classes.
Reports disclose exclusions; replay contains only previously scored rows.
Store reports and CSVs only in appropriately protected locations: they contain
dataset prompt text. Never score private customer prompts with this public
benchmark workflow.

## Method and evidence requirements

A pair is predicted to match when cosine similarity is greater than or equal
to a threshold. Recall is the positive-pair hit rate; false-positive rate is
the negative-pair hit rate. Precision is TP/(TP+FP) and is undefined if no
matches are predicted. Report approximate one-sided Wilson lower recall and
upper false-positive bounds at 95% confidence by default. These bounds assume
independent representative trials and do not give a live-cache guarantee;
selection on development data and prompt clustering make the bounds
exploratory.

The development recommendation is the observed maximum negative similarity
plus 0.02, rounded up to a multiple of 0.005, with floor 0.90. It must
strictly exclude every observed negative. If no threshold can do this while
satisfying the margin, the verdict is unsafe. If evidence is weak, the review
threshold never falls below 0.95 or the explicitly specified higher current
threshold. No setting is changed. A development candidate requires:

- At least 100 positive examples.
- At least 268 negatives for the default zero-observed-error Wilson upper
  bound of 1% (target 270 or more for dataset construction).
- At least 10 negatives scoring 0.80 or above; aim for one-third
  human-designed hard negatives across numbers, negation, entities, units,
  instruction changes, temporal scope and role reversal.
- Zero observed false hits, at least 98% measured precision and nonzero recall.

The Day 3 dataset was reported as 165 pairs (70 positive, 95 negative),
with 121 development pairs and 44 test pairs. This is insufficient for the
above gates, and prior benchmark exposure limits the independence of the
test split. Reconfirm counts after integration; do not enlarge the
development set by moving test pairs into it.

## Hold-out discipline and fixed evaluation

Development mode rejects overlap with any normalized prompt in the repository's
canonical `data/test.jsonl`, including CSV replays and renamed dataset copies.
This is a safeguard against accidental leakage, not an adversarial-proof
restriction. Do not change the canonical holdout to get around it.
Development CSVs have model/dimension/normalization/revision and dataset
fingerprint metadata. Fingerprints verify pair identity consistency, not the
authenticity of scores or the evaluator's claims.

Only after the team has agreed on and recorded a single candidate model and
threshold independently of held-out data, use the fixed evaluation mode.
For example, **if 0.95 was the pre-registered candidate**:

```bash
python -m scripts.semantic_tuning data/test.jsonl --model hashing \
  --held-out --threshold 0.95
```

The `--held-out` flag additionally verifies the complete labelled pair set
against the canonical `data/test.jsonl` before embedding or reporting.
The normalized fingerprint is independent of filenames, pair ordering,
prompt-side ordering, whitespace and case; it includes labels and categories.
DEV inputs, renamed DEV copies, changed labels, missing pairs, duplicate
input pairs, and inputs that would exclude overlong held-out prompts are
rejected. CSV replay also requires matching canonical identity and fixed
evaluation provenance. A missing or invalid canonical dataset fails closed.
The expected fingerprint is pinned in the code as `CANONICAL_TEST_SHA256`
for the reviewed 44-pair PR #47 split. Both DEV leakage checks and held-out
evaluation (including CSV replay) verify the on-disk canonical dataset
against this trusted digest before proceeding. Editing the canonical file
cannot redefine the accepted holdout. Formatting, normalized prompt identity,
pair ordering and side ordering retain their existing equivalence rules; the
digest covers normalized labelled pairs and categories, not optional notes.

Only update the pinned fingerprint alongside an explicitly reviewed dataset
change. For a reviewed replacement, compute the new digest from the reviewed
file using `normalized_pair_fingerprint(load_pairs(HELD_OUT)[0])`, update the
constant and dataset in the same reviewed change, and rerun the tuning,
dataset and integration tests. Do not automatically regenerate the digest
during evaluation.

A verified report contains the normalized holdout fingerprint. Ordinary
fixed-threshold diagnostics on DEV are allowed but do not receive that
held-out verification marker. This verifies content identity, not the
independence of the evaluation process or authenticity of the scores.

The example uses the baseline, not a model approved for production. Fixed
mode outputs a single threshold with no threshold recommendation or alternate
threshold sweep. Its scores are marked fixed and are rejected for tuning
replay. Do not choose a new threshold using fixed-evaluation output. Historical
benchmark overlap means a new, independent and sufficiently large test set is
needed before approving reuse. Do not interpret a perfect result on 44 pairs
as 98% production precision.

For a preselected threshold, `--check NUMBER` runs the same fixed evaluation
and returns 3 if any false match is observed, otherwise 0. A zero exit status
does *not* establish adequate evidence. Input/argument errors return 1;
embedding/import failures return 2.

## Review and remaining work

- Run the focused suite and the combined regression suite with both disposable
  database URLs configured. Verify zero skips and the actual tested commit.
- Verify two controlled pair scores against real pgvector and, when approved
  runtime integration exists, against the gateway similarity header. The
  offline comparison and storage serialization alone are not live parity proof.
- Have Person B run the agreed models on development data, record the
  immutable report/model evidence, then agree on the independent fixed
  evaluation protocol. Do not configure a production threshold or enable
  semantic reuse on this task's evidence.
