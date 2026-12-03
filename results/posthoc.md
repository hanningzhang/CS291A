Paper Table 3, post-hoc calibration of the reranker fine-tunes: temperature (T) and Platt (P) scaling fitted on the BM25 top-100 of the first 1,000 MS MARCO dev queries (authors' `cdm posthoc`), evaluated on TREC DL 2019–2023 (means; ECE on judged pairs, F1@.5 = fixed cutoff at p ≥ 0.5); paper / ours.

| Reranker | ECE N paper / ours | ECE T paper / ours | ECE P paper / ours | F1@.5 N paper / ours | F1@.5 P paper / ours |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 0.511 / pending | 0.326 / pending | 0.226 / pending | 31.8 / pending | 6.3 / pending |
| Qwen3-Reranker-8B | 0.257 / pending | 0.237 / pending | 0.227 / pending | 46.3 / pending | 7.4 / pending |
| Prism-0.8B | 0.243 / pending | 0.229 / pending | 0.237 / pending | 46.9 / pending | 5.7 / pending |
| Prism-4B | 0.218 / pending | 0.202 / pending | 0.238 / pending | 51.0 / pending | 5.7 / pending |
| Prism-9B | 0.242 / pending | 0.233 / pending | 0.238 / pending | 50.7 / pending | 5.7 / pending |
| monoT5-3B | 0.312 / pending | 0.257 / pending | 0.232 / pending | 42.0 / pending | 5.8 / pending |
| bge-reranker-v2-m3 | 0.231 / pending | 0.226 / pending | 0.236 / pending | 48.2 / pending | 5.7 / pending |
