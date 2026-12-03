Calibration of P(relevant) on the judged pairs of TREC DL (relevant = grade >= 2): expected calibration error (15 bins) and Brier score, per collection (the paper's Table 3 averages DL19-23).

| System | ECE DL19 paper / ours | ECE DL20 paper / ours | ECE DL21 paper / ours | ECE DL22 paper / ours | ECE DL23 paper / ours | ECE DL19-23 mean paper / ours | Brier DL19-23 mean paper / ours |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.625 / 0.625 | 0.786 / 0.786 | 0.684 / – | 0.843 / – | 0.812 / – | 0.750 / pending | 0.750 / pending |
| Kev-0.6B joint | 0.395 / 0.395 | 0.531 / 0.531 | 0.450 / – | 0.584 / – | 0.554 / – | 0.503 / pending | 0.441 / pending |
| Kev-0.6B isolated | 0.409 / 0.408 | 0.516 / 0.516 | 0.453 / – | 0.574 / – | 0.562 / – | 0.503 / pending | 0.463 / pending |
| Qwen3-Reranker-0.6B | 0.390 / 0.390 | 0.462 / 0.462 | 0.542 / – | 0.572 / – | 0.589 / – | 0.511 / pending | 0.481 / pending |
| Qwen3-8B (untuned) | 0.229 / 0.229 | 0.222 / 0.222 | 0.262 / – | 0.182 / – | 0.261 / – | 0.231 / pending | 0.233 / pending |
| Kev-8B joint | 0.102 / 0.102 | 0.116 / 0.116 | 0.133 / – | 0.076 / – | 0.137 / – | 0.113 / pending | 0.177 / pending |
| Kev-8B isolated | 0.119 / 0.119 | 0.127 / 0.127 | 0.175 / – | 0.142 / – | 0.207 / – | 0.154 / pending | 0.191 / pending |
| Qwen3-Reranker-8B | 0.123 / 0.123 | 0.188 / 0.189 | 0.309 / – | 0.298 / – | 0.365 / – | 0.257 / pending | 0.238 / pending |
| Qwen3-0.6B (untuned), S1Rank q. | 0.625 / 0.625 | 0.785 / 0.785 | 0.684 / – | 0.843 / – | 0.812 / – | 0.750 / pending | 0.750 / pending |
| Kev-0.6B joint, S1Rank q. | 0.463 / 0.463 | 0.617 / 0.617 | 0.542 / – | 0.682 / – | 0.653 / – | 0.591 / pending | 0.539 / pending |
| Kev-0.6B isolated, S1Rank q. | 0.468 / 0.468 | 0.606 / 0.606 | 0.531 / – | 0.655 / – | 0.637 / – | 0.579 / pending | 0.543 / pending |
| Qwen3-8B (untuned), S1Rank q. | 0.336 / 0.336 | 0.401 / 0.401 | 0.399 / – | 0.364 / – | 0.416 / – | 0.383 / pending | 0.380 / pending |
| Kev-8B joint, S1Rank q. | 0.182 / 0.182 | 0.219 / – | 0.263 / – | 0.256 / – | 0.293 / – | 0.243 / pending | 0.248 / pending |
| Kev-8B isolated, S1Rank q. | 0.241 / 0.241 | 0.261 / 0.261 | 0.306 / – | 0.276 / – | 0.332 / – | 0.283 / pending | 0.269 / pending |
