# Semantic cache: model and threshold tuning

Select on 121 DEV pairs. Require precision >= 98.00% and p95 <= 50.0 ms. Add 0.01 to the chosen threshold, capping the result at 1.0. Only the winner is scored on TEST.

## 1. Models compared on DEV

Max precision covers DEV thresholds with positive recall. A dash means no qualifying threshold.

| Model | Dim | p50 ms | p95 ms | Max precision | Threshold | Precision | Recall |
|---|---|---|---|---|---|---|---|
| fastembed:BAAI/bge-small-en-v1.5 | 384 | 7.679 | 8.889 | 88.89% | - | - | - |
| fastembed:sentence-transformers/all-MiniLM-L6-v2 | 384 | 4.294 | 4.788 | 80.00% | - | - | - |

For example, even with 0 false positives among 24 negative examples, the upper 95% Wilson bound is still approximately 14%. A small sample cannot establish production safety.

No model qualified, so the semantic cache should not be enabled yet. TEST was not evaluated.
