Binary yes/no vs graded 0-3 relevance (nDCG@10 ×100). Untuned models read the logits of the digits 0-3 after a prompt with the TREC DL grade definitions; Kev answers a Score question with the same four levels. Ranking by the expected grade; P(relevant) = P(grade ≥ 2) on TREC DL.

| System | readout | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg10 | ECE DL19-23 (P(grade ≥ 2)) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | yes/no (paper) | 43.4 | 32.8 | 37.6 | 22.2 | 18.0 | 50.7 | 15.2 | 14.2 | 16.7 | 15.3 | 26.6 | 0.750 |
| Qwen3-0.6B (untuned) | graded 0-3 | 25.1 | 19.4 | 26.6 | 14.4 | 12.5 | 44.5 | 14.4 | 6.2 | 10.4 | 9.5 | 18.3 | 0.403 |
| Qwen3-8B (untuned) | yes/no (paper) | 67.3 | 63.7 | 62.0 | 38.3 | 39.0 | 77.5 | 32.7 | 73.3 | 25.5 | 31.6 | 51.1 | 0.231 |
| Qwen3-8B (untuned) | graded 0-3 | 69.0 | 64.5 | 65.2 | 39.2 | 39.1 | 80.9 | 34.1 | 72.8 | 28.6 | 38.1 | 53.1 | 0.347 |
| Kev-0.6B isolated | yes/no (paper) | 35.3 | 30.5 | 40.1 | 22.7 | 18.9 | 56.1 | 16.5 | 15.4 | 14.1 | 23.0 | 27.3 | 0.503 |
| Kev-0.6B isolated | graded 0-3 | 41.9 | 31.4 | 37.0 | 22.7 | 22.3 | 60.4 | 17.4 | 27.7 | 17.4 | 23.0 | 30.1 | 0.147 |
| Kev-8B isolated | yes/no (paper) | 69.0 | 63.1 | 61.9 | 38.6 | 36.4 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 51.7 | 0.154 |
| Kev-8B isolated | graded 0-3 | 71.1 | 65.1 | 63.7 | 41.4 | 39.3 | 78.0 | 34.7 | 77.1 | 26.7 | 40.4 | 53.8 | 0.145 |
