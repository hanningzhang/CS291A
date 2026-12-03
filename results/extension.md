nDCG@10 ×100 on the BM25 top-100 (sampled queries where noted in the README).

| System | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 | 39.7 |
| Qwen3-0.6B, answer q. | 16.1 | 22.2 | 7.6 | 6.2 | 41.8 | 4.2 | 6.5 | 1.5 | 4.7 | 12.3 |
| Qwen3-0.6B, task q. | 16.1 | 22.2 | 7.6 | 6.9 | 33.5 | 4.3 | 6.4 | 5.3 | 5.0 | 11.9 |
| Kev-0.6B isolated, answer q. | 19.4 | 24.4 | 7.3 | 0.6 | 62.1 | 7.6 | 17.1 | 7.6 | 11.4 | 17.5 |
| Kev-0.6B isolated, task q. | 19.4 | 24.4 | 7.3 | 6.3 | 70.1 | 5.6 | 15.6 | 4.6 | 12.8 | 18.4 |
| Kev-0.6B joint, answer q. | 5.3 | 4.6 | 2.2 | 1.7 | 58.3 | 2.2 | 3.0 | 1.1 | 3.3 | 9.1 |
| Kev-0.6B joint, task q. | 5.3 | 4.6 | 2.2 | 2.1 | 54.7 | 2.5 | 11.1 | 3.7 | 2.0 | 9.8 |
| Qwen3-Reranker-0.6B, web instr. | 51.1 | 77.6 | 39.5 | 68.9 | 88.3 | 20.2 | 86.0 | 31.6 | 39.0 | 55.8 |
| Qwen3-Reranker-0.6B, task instr. | 53.2 | 79.3 | 42.6 | 75.5 | 86.9 | 21.5 | 88.5 | 36.4 | 41.8 | 58.4 |
| Qwen3-8B, answer q. | 45.6 | 53.1 | 29.7 | 15.0 | 68.7 | 17.0 | 49.1 | 15.6 | 17.8 | 34.6 |
| Qwen3-8B, task q. | 45.6 | 53.1 | 29.7 | 36.4 | 83.9 | 16.9 | 45.6 | 15.0 | 24.3 | 38.9 |
| Kev-8B isolated, answer q. | 45.6 | 50.2 | 32.4 | 15.0 | 77.6 | 18.4 | 43.5 | 15.3 | 24.4 | 35.8 |
| Kev-8B isolated, task q. | 45.6 | 50.2 | 32.4 | 35.9 | 84.4 | 19.5 | 42.7 | 15.8 | 31.8 | 39.8 |
| Qwen3-Reranker-8B, web instr. | 57.2 | 78.8 | 45.4 | 79.4 | 85.8 | 23.4 | 88.5 | 36.5 | 39.8 | 59.4 |
| Qwen3-Reranker-8B, task instr. | 63.9 | 81.0 | 49.3 | 82.9 | 90.2 | 26.6 | 89.6 | 37.2 | 44.7 | 62.8 |

BM25 on the sampled queries vs on all test queries (the latter equals Pyserini 2CR):

| | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup |
|---|---|---|---|---|---|---|---|---|---|
| BM25, all queries | 30.5 | 63.3 | 23.6 | 39.7 | 78.9 | 14.9 | 65.1 | 16.5 | 30.2 |
| BM25, sample | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 |
