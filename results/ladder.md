Question strictness and paraphrases (TREC DL grades: 1 related, 2 answers, 3 dedicated + exact): nDCG@10 ×100 averaged over DL19, DL20, TREC-COVID, DBPedia, and ECE on judged TREC DL pairs at grade ≥ 2 (mean over the DL19–23 sets run so far). *answer* = the paper's question, *s1rank* = S1Rank's.

| System | related nDCG / ECE | s1rank nDCG / ECE | answer nDCG / ECE | answer_p1 nDCG / ECE | answer_p2 nDCG / ECE | exact nDCG / ECE |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 29.6 / 0.705 | 31.8 / 0.705 | 35.5 / 0.705 | 30.2 / 0.705 | 27.6 / 0.705 | 28.5 / 0.704 |
| Kev-0.6B isolated | 39.7 / 0.531 | 35.6 / 0.537 | 36.2 / 0.462 | 35.6 / 0.576 | 30.2 / 0.617 | 39.1 / 0.432 |
| Qwen3-Reranker-0.6B (instruction) | 65.8 / 0.341 | – | 65.6 / 0.426 | – | – | 66.0 / 0.299 |
| Qwen3-8B (untuned) | 63.0 / 0.481 | 63.2 / 0.368 | 60.0 / 0.226 | 58.4 / 0.306 | 60.3 / 0.325 | 63.2 / 0.211 |
| Kev-8B isolated | 62.8 / 0.328 | 63.5 / 0.251 | 62.9 / 0.123 | 61.5 / 0.136 | 62.1 / 0.206 | 64.4 / 0.075 |
| Kev-8B joint | 52.4 / 0.215 | 51.5 / 0.200 | 51.8 / 0.109 | – | – | 49.9 / 0.123 |
| Qwen3-Reranker-8B (instruction) | 67.9 / 0.127 | – | 67.5 / 0.156 | – | – | 68.0 / 0.109 |
