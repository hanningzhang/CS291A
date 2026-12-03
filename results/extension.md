nDCG@10 ×100 on the BM25 top-100 (sampled queries where noted in the README).

| System | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | – | – |
| Kev-0.6B isolated, answer q. | – | – | 7.3 | 0.6 | – | 7.6 | – | – | – | – |
| Kev-0.6B isolated, task q. | – | – | 7.3 | – | – | – | – | – | – | – |
| Qwen3-Reranker-0.6B, web instr. | 51.1 | 77.6 | 39.5 | 68.9 | 88.3 | 20.2 | 86.0 | 31.6 | – | – |
| Qwen3-8B, answer q. | – | – | 29.7 | – | – | – | – | – | – | – |
| Qwen3-Reranker-8B, web instr. | – | – | 45.4 | – | – | – | – | – | – | – |
