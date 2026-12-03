Task-specific wording on the paper's own BEIR sets (nDCG@10 ×100, all queries): Qwen3-Reranker with each dataset's MTEB instruction; untuned/Kev with the evidence question on SciFact (claims).

| System | COVID paper wording → task | NFC paper wording → task | SciF paper wording → task | Touché paper wording → task | DBP paper wording → task |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 86.1 → 87.8 (+1.7) | 36.3 → 36.1 (-0.2) | 76.6 → 77.3 (+0.7) | 35.8 → 43.5 (+7.8) | 42.7 → 44.7 (+2.0) |
| Qwen3-Reranker-8B | 84.0 → 86.1 (+2.1) | 37.3 → 36.6 (-0.8) | 79.9 → 80.4 (+0.5) | 43.1 → 41.3 (-1.7) | 46.2 → 48.4 (+2.3) |
| Qwen3-0.6B (SciFact: evidence q.) | – | – | 14.2 → 14.7 (+0.5) | – | – |
| Qwen3-8B (SciFact: evidence q.) | – | – | 73.3 → 70.2 (-3.1) | – | – |
| Kev-0.6B isolated (SciFact: evidence q.) | – | – | 15.4 → 20.7 (+5.3) | – | – |
| Kev-8B isolated (SciFact: evidence q.) | – | – | 69.8 → 70.3 (+0.6) | – | – |
