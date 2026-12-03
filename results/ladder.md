Question strictness and paraphrases (TREC DL grades: 1 related, 2 answers, 3 dedicated + exact): nDCG@10 ×100 averaged over DL19, DL20, TREC-COVID, DBPedia, and ECE on judged TREC DL pairs at grade ≥ 2 (per row, the mean over the TREC DL sets that every question of the row was run on). *answer* = the paper's question, *s1rank* = S1Rank's.

| System | related nDCG / ECE | s1rank nDCG / ECE | answer nDCG / ECE | answer_p1 nDCG / ECE | answer_p2 nDCG / ECE | exact nDCG / ECE | ECE averaged over |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 29.6 / 0.705 | 31.8 / 0.705 | 35.5 / 0.705 | 30.2 / 0.705 | 27.6 / 0.705 | 28.5 / 0.704 | DL19, DL20 |
| Kev-0.6B isolated | 39.7 / 0.569 | 35.6 / 0.579 | 36.2 / 0.503 | 35.6 / 0.619 | 30.2 / 0.657 | 39.1 / 0.466 | DL19–23 |
| Qwen3-Reranker-0.6B (instruction) | 65.8 / 0.428 | – | 65.6 / 0.511 | – | – | 66.0 / 0.381 | DL19–23 |
| Qwen3-8B (untuned) | 63.0 / 0.504 | 63.2 / 0.383 | 60.0 / 0.231 | 58.4 / 0.299 | 60.3 / 0.328 | 63.2 / 0.219 | DL19–23 |
| Kev-8B isolated | 62.8 / 0.356 | 63.5 / 0.283 | 62.9 / 0.154 | 61.5 / 0.169 | 62.1 / 0.225 | 64.4 / 0.094 | DL19–23 |
| Kev-8B joint | 52.4 / 0.215 | 51.5 / 0.200 | 51.8 / 0.109 | – | – | 49.9 / 0.123 | DL19, DL20 |
| Qwen3-Reranker-8B (instruction) | 67.9 / 0.227 | – | 67.5 / 0.257 | – | – | 68.0 / 0.203 | DL19–23 |
