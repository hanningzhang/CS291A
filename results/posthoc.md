Paper Table 3, post-hoc calibration of the reranker fine-tunes: temperature (T) and Platt (P) scaling fitted on the BM25 top-100 of the first 1,000 MS MARCO dev queries (authors' `cdm posthoc`), evaluated on TREC DL 2019–2023 (means; ECE on judged pairs, F1@.5 = fixed cutoff at p ≥ 0.5); paper / ours.

| Reranker | ECE N paper / ours | ECE T paper / ours | ECE P paper / ours | F1@.5 N paper / ours | F1@.5 P paper / ours |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 0.511 / 0.511 | 0.326 / 0.326 | 0.226 / 0.226 | 31.8 / 31.8 | 6.3 / 6.3 |
| Qwen3-Reranker-8B | 0.257 / 0.257 | 0.237 / 0.237 | 0.227 / 0.227 | 46.3 / 46.3 | 7.4 / 7.4 |
| Prism-0.8B | 0.243 / 0.243 | 0.229 / 0.229 | 0.237 / 0.237 | 46.9 / 46.9 | 5.7 / 5.7 |
| Prism-4B | 0.218 / 0.218 | 0.202 / 0.202 | 0.238 / 0.238 | 51.0 / 51.0 | 5.7 / 5.7 |
| Prism-9B | 0.242 / 0.242 | 0.233 / 0.233 | 0.238 / 0.238 | 50.7 / 50.8 | 5.7 / 5.7 |
| monoT5-3B | 0.312 / 0.312 | 0.257 / 0.257 | 0.232 / 0.232 | 42.0 / 42.0 | 5.8 / 5.8 |
| bge-reranker-v2-m3 | 0.231 / 0.231 | 0.226 / 0.226 | 0.236 / 0.236 | 48.2 / 48.2 | 5.7 / 5.7 |
