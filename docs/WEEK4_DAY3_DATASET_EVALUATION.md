# Week 4 Day 3 — Dataset evaluation

Select the model and threshold on the 121 development pairs in `data/dev.jsonl`.
Only if a model reaches 98% precision with positive recall should you evaluate
the chosen threshold once on the 44 pairs in `data/test.jsonl`.

```powershell
python -m scripts.embedding_bench --models $model --pairs data/dev.jsonl
python -m scripts.embedding_bench --models $model --pairs data/test.jsonl --threshold $chosenThreshold --held-out
```

Set `$model` to an embedding model specification and `$chosenThreshold` to its
qualifying development threshold. Fixed mode skips selection and sweeping.
With no predicted matches precision is undefined (`null` in JSON), so that
threshold cannot qualify. Semantic cache reuse remains disabled.

Development evaluation compares both sides of every pair with the canonical
`data/test.jsonl`, including when the input is renamed. This also excludes
the combined source `data/paraphrase_pairs.jsonl` from tuning. Matching
lowercases text, trims it and collapses whitespace. It cannot detect every
paraphrase, spelling change or punctuation variant, or prevent manual tuning
across repeated fixed-threshold runs.

## Historical exposure

The supplied dev and test sets share no normalized prompts. However, the
[Day 1 benchmark](WEEK4_DAY1_MODEL_SELECTION.md) used an earlier dataset
(commit `2163294`). Comparing unordered normalized pairs against that version:

- 11 pairs match exactly at test lines 1, 2, 5, 6, 8, 9, 10, 17, 18, 23 and 24.
- Line 19 adds a prompt-level overlap. The pair “How do I reset my pasword?”
  / “How do I reset my password?” contains the previously seen second prompt.

**12/44 test pairs contain historically exposed prompt material. 32/44 have
no exact normalized prompt overlap with Day 1.** Treat the test set as a
holdout for this split only. A fully independent evaluation needs fresh data.
