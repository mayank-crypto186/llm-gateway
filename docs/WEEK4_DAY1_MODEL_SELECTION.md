# Week 4 Day 1 - Embedding model selection

**2026-12-23 | Decision: no eligible model.** Keep semantic cache hits disabled. Neither real model achieved 98% precision with positive recall. There is no recommended threshold or qualifying recall for any of the three models.

## Benchmark

Windows 11 x64, AMD CPU, Python 3.13.0, FastEmbed 0.10.0, ONNX Runtime 1.32.0, NumPy 2.5.5. Existing LLM Gateway virtual environment. Both requested identifiers worked. The two real models produce 384-dimensional vectors.

~~~powershell
python -m pip install -r requirements-embeddings.txt
python -m pytest -q --asyncio-mode=auto
python -m scripts.embedding_bench --models hashing fastembed:BAAI/bge-small-en-v1.5 fastembed:sentence-transformers/all-MiniLM-L6-v2 --out results.json
~~~

The supplied 44 pairs comprise 20 paraphrases and 24 negatives. The script sweeps cosine thresholds from 0.50 through 1.00 in 0.01 steps. It excludes zero-recall rows even when precision defaults to 1 for no hits. See [raw results](../results.json).

## Diagnostic results only

Each row maximizes precision among positive-recall thresholds, breaking ties by recall then higher threshold. These are **failed operating points**, not recommendations. Latencies are warm single-prompt measurements over 30 calls using the script's median and sorted sample at zero-based index 27 for p95.

| Model | Diagnostic threshold | Precision | Recall | TP / FP | p50 ms | p95 ms | Cached model bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| hashing | 0.57 | 35.29% | 30% | 6 / 11 | 0.0111 | 0.0141 | 0 |
| fastembed:BAAI/bge-small-en-v1.5 | 0.93 | 85.71% | 60% | 12 / 2 | 7.0645 | 8.2229 | 67,179,163 |
| fastembed:sentence-transformers/all-MiniLM-L6-v2 | 0.81 | 83.33% | 100% | 20 / 4 | 3.1276 | 3.4592 | 91,102,036 |

BGE had the highest observed precision. MiniLM was faster and recovered all paraphrases at its diagnostic threshold, but accepted four incorrect matches. Both require the same FastEmbed stack. The 19 newly installed distributions together list 136,539,969 bytes in package metadata, excluding model files and generated caches. Model sizes above are downloaded snapshot contents including tokenizer and configuration, not network traffic. Windows cache symlinks were unavailable, which can increase disk use.

## False positives and limits

Offline rescoring reproduced all three saved sweeps. At the diagnostic thresholds both models confused Fahrenheit-to-Celsius conversion with the reverse (BGE 0.9923, MiniLM 0.9914) and recursion with versus without examples (0.9551, 0.9839). MiniLM also conflated Spanish and French translations of 'good morning' (0.8614) and Paris weather today versus yesterday (0.9579).

The reversed conversion scored above even the strongest true match for each real model (BGE 0.9811, MiniLM 0.9888). Any threshold retaining a true match therefore accepts at least one false match. With just 20 positives, precision cannot exceed 20/21 (95.24%) even with finer threshold spacing. These results apply to this small calibration set only. Evaluate intent-sensitive checks and a larger independent set before enabling reuse.

## Tests

Plain python -m pytest -q returned 19 passed, 1 failed, 0 skipped. The extracted package lacks the gateway pytest configuration. pytest-asyncio 0.24.0 in strict mode did not execute the unmarked async test test_async_embed_matches_sync. Using the gateway's auto mode ran all 20 successfully (0 failures, 0 skipped). No test or implementation edits. pip check reported no broken requirements.
