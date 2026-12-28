## Offline semantic threshold evaluation

- Mode: development
- Model: hashing; revision: hashing-v1; dimension: 512
- Dataset fingerprint: 3b3ac8098c47fad0e3bb43c269194ba1e0cb75ee8cc2bfc7b20213a6d0e0446e
- Approximate one-sided Wilson bounds, 95% confidence.
- This offline tool never enables production semantic reuse.

| Threshold | TP / positive | FP / negative | Precision | Recall | Recall lower | FPR upper |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8000 | 2/50 | 2/71 | 50.00% | 4.00% | 1.33% | 8.16% |
| 0.8500 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9000 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9200 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9400 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9500 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9600 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9700 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9800 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 0.9900 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |
| 1.0000 | 0/50 | 0/71 | undefined | 0.00% | 0.00% | 3.67% |

Development verdict: **weak_evidence**; review threshold: 0.95.
- Need at least 268 negatives; got 71 (one-sided Wilson bound).
- Need at least 10 score-hard negatives; got 2.
- Need at least 100 positive pairs; got 50.
- Weak evidence: keep at least the current default; do not change configuration.
- No positive hits at selected threshold; no useful reuse established.

| Category | TP / positive | FP / negative |
|---|---:|---:|
| abbreviation_format | 0/2 | 0/0 |
| casual_formal | 0/4 | 0/0 |
| entity_swap | 0/0 | 0/17 |
| format_constraint | 0/0 | 0/4 |
| intent_change | 0/0 | 0/6 |
| number_change | 0/0 | 0/3 |
| opposite | 0/0 | 0/12 |
| platform_language | 0/0 | 0/11 |
| rephrase | 0/38 | 0/0 |
| scope_change | 0/0 | 0/6 |
| time | 0/0 | 0/5 |
| typo | 0/2 | 0/0 |
| unrelated | 0/0 | 0/7 |
| word_order | 0/4 | 0/0 |

Closest different-meaning pairs (development only):
- 0.846154 [platform_language]: How do I read a file line by line in Python? / How do I read a file line by line in Java?
- 0.818182 [platform_language]: Write a function to reverse a linked list in Python / Write a function to reverse a linked list in C++
- 0.777778 [opposite]: How do I enable two-factor authentication on Gmail? / How do I disable two-factor authentication on Gmail?
- 0.777778 [platform_language]: Translate 'good morning' into Spanish / Translate 'good morning' into French
- 0.755929 [platform_language]: How do I enable dark mode on iPhone? / How do I enable dark mode on Android?
- 0.755929 [entity_swap]: Translate 'thank you' into German / Translate 'thank you' into Italian
- 0.727273 [platform_language]: Write a SQL query to find duplicate emails / Write a MongoDB query to find duplicate emails
- 0.714286 [platform_language]: How do I install Node.js on Windows? / How do I install Node.js on macOS?
- 0.714286 [entity_swap]: Is it safe to eat raw eggs? / Is it safe to eat raw fish?
- 0.714286 [platform_language]: Should I buy a laptop or a desktop? / Should I buy a laptop or a tablet?

Pairwise metrics do not measure live cache accuracy. Development-selected thresholds need independent fixed evaluation.

Excluded 0 overlong pairs; dropped 0 duplicates.
