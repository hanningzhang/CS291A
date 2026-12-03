Does scale close the gap? Untuned Qwen3 models of increasing size asked the paper's question (nDCG@10 ×100), against the 0.6B/8B reranker fine-tunes.

| Untuned Qwen3, paper's question | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg7 | Avg10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | 43.4 | 32.8 | 37.6 | 22.2 | 18.0 | 50.7 | 15.2 | 14.2 | 16.7 | 15.3 | 26.9 | 26.6 |
| 1.7B | 49.1 | 42.0 | 51.7 | 27.3 | 27.6 | 70.5 | 21.2 | 51.9 | 24.2 | 19.6 | 39.8 | 38.5 |
| 4B | 68.2 | 62.7 | 61.7 | – | – | – | – | – | – | – | – | – |
| 8B | 67.3 | 63.7 | – | – | – | 77.5 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | – |
| ref: Qwen3-Reranker-0.6B | 69.5 | 64.1 | 65.2 | 46.4 | 38.7 | 86.1 | 36.3 | 76.6 | 35.8 | 42.7 | 58.7 | 56.1 |
| ref: Qwen3-Reranker-8B | 73.2 | 66.8 | – | – | – | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | – |
