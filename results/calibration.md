Calibration of P(relevant) on the judged pairs of TREC DL (relevant = grade >= 2): expected calibration error (15 bins) and Brier score, per collection (the paper's Table 3 averages DL19-23).

| System | ECE DL19 paper | ECE DL19 ours | ECE DL20 paper | ECE DL20 ours | Brier DL19 paper | Brier DL19 ours | Brier DL20 paper | Brier DL20 ours |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.625 | 0.625 | 0.786 | 0.786 | 0.625 | 0.625 | 0.785 | 0.785 |
| Kev-0.6B joint | 0.395 | 0.395 | 0.531 | 0.531 | 0.379 | 0.379 | 0.459 | 0.459 |
| Kev-0.6B isolated | 0.409 | 0.408 | 0.516 | 0.516 | 0.408 | 0.408 | 0.467 | 0.467 |
| Qwen3-Reranker-0.6B | 0.390 | 0.390 | 0.462 | 0.462 | 0.381 | 0.381 | 0.426 | 0.426 |
| Qwen3-8B (untuned) | 0.229 | 0.229 | 0.222 | 0.222 | 0.232 | 0.232 | 0.222 | 0.222 |
| Kev-8B joint | 0.102 | 0.102 | 0.116 | 0.116 | 0.185 | 0.185 | 0.174 | 0.174 |
| Kev-8B isolated | 0.119 | 0.119 | 0.127 | 0.127 | 0.171 | 0.171 | 0.166 | 0.166 |
| Qwen3-Reranker-8B | 0.123 | 0.123 | 0.188 | 0.189 | 0.169 | 0.169 | 0.177 | 0.177 |
| Qwen3-0.6B (untuned), S1Rank q. | 0.625 | 0.625 | 0.785 | 0.785 | 0.625 | 0.625 | 0.785 | 0.785 |
| Kev-0.6B isolated, S1Rank q. | 0.468 | 0.468 | 0.606 | 0.606 | 0.461 | 0.461 | 0.563 | 0.563 |
| Qwen3-8B (untuned), S1Rank q. | 0.336 | 0.336 | 0.401 | 0.401 | 0.335 | 0.335 | 0.396 | 0.396 |
| Kev-8B isolated, S1Rank q. | 0.241 | 0.241 | 0.261 | 0.261 | 0.242 | 0.242 | 0.240 | 0.240 |
