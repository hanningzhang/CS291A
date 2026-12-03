nDCG@10 ×100 on the BM25 top-100. *paper*: the authors' released results.csv; *ours*: our rerun (in brackets: ours − paper).

| System | Source | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg7 | Avg10 | Δ Avg7 | Δ Avg10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | paper | 50.6 | 48.0 | 44.6 | 26.9 | 26.2 | 59.5 | 32.2 | 67.9 | 44.2 | 31.8 | 47.7 | 43.2 | | |
| BM25 | **ours** | 50.6 (+0.0) | 48.0 (+0.0) | 44.6 (+0.0) | 26.9 (+0.0) | 26.2 (+0.0) | 59.5 (+0.0) | 32.2 (+0.0) | 67.9 (+0.0) | 44.2 (+0.0) | 31.8 (+0.0) | 47.7 | 43.2 | +0.0 | +0.0 |
| Qwen3-0.6B (untuned) | paper | 43.3 | 32.7 | 37.7 | 22.1 | 17.9 | 50.9 | 15.1 | 14.2 | 16.8 | 15.3 | 26.9 | 26.6 | | |
| Qwen3-0.6B (untuned) | **ours** | 43.4 (+0.1) | 32.8 (+0.1) | 37.6 (-0.0) | 22.2 (+0.0) | 18.0 (+0.1) | 50.7 (-0.2) | 15.2 (+0.1) | 14.2 (+0.1) | 16.7 (-0.1) | 15.3 (-0.0) | 26.9 | 26.6 | +0.0 | +0.0 |
| Kev-0.6B joint | paper | 23.3 | 15.1 | 20.4 | 12.8 | 12.1 | 36.8 | 12.4 | 4.5 | 5.2 | 8.4 | 15.1 | 15.1 | | |
| Kev-0.6B joint | **ours** | 23.1 (-0.2) | 15.1 (+0.0) | 20.2 (-0.1) | 12.9 (+0.1) | 12.1 (-0.0) | 36.8 (-0.1) | 12.4 (+0.0) | 4.6 (+0.1) | 5.2 (+0.0) | 8.3 (-0.1) | 15.1 | 15.1 | -0.0 | -0.0 |
| Kev-0.6B isolated | paper | 35.3 | 30.5 | 40.1 | 22.8 | 19.0 | 55.9 | 16.5 | 15.5 | 14.1 | 22.9 | 27.3 | 27.3 | | |
| Kev-0.6B isolated | **ours** | 35.3 (-0.0) | 30.5 (-0.0) | 40.1 (-0.0) | 22.7 (-0.1) | 18.9 (-0.1) | 56.1 (+0.1) | 16.5 (-0.0) | 15.4 (-0.1) | 14.1 (+0.0) | 23.0 (+0.0) | 27.3 | 27.3 | -0.0 | -0.0 |
| Qwen3-Reranker-0.6B | paper | 69.5 | 64.0 | 65.2 | 46.4 | 38.8 | 86.2 | 36.4 | 76.6 | 35.7 | 42.7 | 58.7 | 56.1 | | |
| Qwen3-Reranker-0.6B | **ours** | 69.5 (+0.0) | 64.1 (+0.0) | 65.2 (-0.0) | 46.4 (+0.0) | 38.7 (-0.1) | 86.1 (-0.1) | 36.3 (-0.0) | 76.6 (+0.0) | 35.8 (+0.1) | 42.7 (-0.0) | 58.7 | 56.1 | -0.0 | -0.0 |
| Qwen3-8B (untuned) | paper | 67.3 | 63.7 | 62.0 | 38.3 | 39.0 | 77.6 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | 51.1 | | |
| Qwen3-8B (untuned) | **ours** | 67.3 (+0.0) | 63.7 (+0.0) | pending | pending | pending | 77.5 (-0.1) | 32.7 (+0.0) | 73.3 (+0.0) | 25.5 (+0.0) | 31.6 (+0.0) | 53.1 | – | -0.0 |  |
| Kev-8B joint | paper | 62.7 | 55.2 | 59.1 | 35.5 | 34.3 | 53.1 | 20.4 | 17.9 | 12.3 | 36.2 | 36.8 | 38.7 | | |
| Kev-8B joint | **ours** | 62.7 (+0.0) | 55.2 (+0.0) | 59.1 (+0.0) | 35.5 (+0.0) | 34.3 (+0.0) | 53.1 (+0.0) | 20.4 (+0.0) | 17.9 (+0.0) | 12.3 (+0.0) | 36.2 (+0.0) | 36.8 | 38.7 | +0.0 | +0.0 |
| Kev-8B isolated | paper | 69.0 | 63.1 | 61.9 | 38.6 | 36.4 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 54.3 | 51.7 | | |
| Kev-8B isolated | **ours** | 69.0 (+0.0) | 63.1 (+0.0) | pending | pending | pending | 80.6 (+0.0) | 33.8 (+0.0) | 69.8 (+0.0) | 25.2 (+0.0) | 39.0 (+0.0) | 54.3 | – | +0.0 |  |
| Qwen3-Reranker-8B | paper | 73.2 | 66.8 | 67.0 | 51.2 | 45.2 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | 59.4 | | |
| Qwen3-Reranker-8B | **ours** | 73.2 (+0.0) | 66.8 (+0.0) | pending | pending | pending | 84.0 (+0.0) | 37.3 (+0.0) | 79.9 (+0.0) | 43.1 (+0.0) | 46.2 (+0.0) | 61.5 | – | +0.0 |  |
| Qwen3.5-0.8B (untuned) | paper | 46.0 | 41.2 | 52.1 | 28.1 | 27.9 | 59.2 | 18.3 | 27.0 | 16.4 | 22.3 | 32.9 | 33.9 | | |
| Qwen3.5-0.8B (untuned) | **ours** | 45.8 (-0.2) | 41.2 (-0.0) | 52.1 (-0.0) | 28.0 (-0.0) | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-0.8B joint | paper | 37.9 | 33.8 | 41.0 | 21.3 | 20.0 | 46.2 | 20.3 | 30.0 | 12.0 | 16.4 | 28.1 | 27.9 | | |
| Kev-0.8B joint | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-0.8B isolated | paper | 41.8 | 38.4 | 47.9 | 24.7 | 23.9 | 68.1 | 19.2 | 31.5 | 16.5 | 29.9 | 35.1 | 34.2 | | |
| Kev-0.8B isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Prism-0.8B (reranker FT) | paper | 72.3 | 67.7 | 66.3 | 47.0 | 43.7 | 84.2 | 36.1 | 76.3 | 35.6 | 41.7 | 59.1 | 57.1 | | |
| Prism-0.8B (reranker FT) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Qwen3.5-4B (untuned) | paper | 67.9 | 64.0 | 65.9 | 42.3 | 40.4 | 78.0 | 33.3 | 74.1 | 25.0 | 33.0 | 53.6 | 52.4 | | |
| Qwen3.5-4B (untuned) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-4B joint | paper | 62.5 | 63.2 | 60.8 | 37.0 | 36.3 | 75.3 | 29.3 | 58.4 | 19.9 | 39.8 | 49.8 | 48.2 | | |
| Kev-4B joint | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-4B isolated | paper | 62.7 | 62.9 | 60.9 | 37.9 | 34.5 | 78.0 | 32.0 | 67.7 | 23.4 | 39.0 | 52.2 | 49.9 | | |
| Kev-4B isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Prism-4B (reranker FT) | paper | 74.4 | 68.9 | 70.3 | 50.1 | 46.2 | 84.6 | 37.4 | 76.9 | 34.3 | 43.7 | 60.0 | 58.7 | | |
| Prism-4B (reranker FT) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Qwen3.5-9B (untuned) | paper | 67.3 | 65.9 | 66.1 | 43.7 | 39.9 | 77.8 | 33.3 | 76.0 | 26.3 | 34.5 | 54.4 | 53.1 | | |
| Qwen3.5-9B (untuned) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-9B joint | paper | 62.2 | 62.3 | 60.5 | 37.7 | 36.5 | 76.8 | 31.4 | 56.0 | 23.7 | 36.1 | 49.8 | 48.3 | | |
| Kev-9B joint | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-9B isolated | paper | 63.3 | 64.0 | 60.1 | 38.7 | 34.8 | 75.9 | 33.3 | 71.7 | 21.9 | 35.6 | 52.2 | 49.9 | | |
| Kev-9B isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Clef-Flash joint | paper | 67.5 | 67.4 | 63.9 | 42.9 | 41.2 | 80.9 | 34.1 | 62.4 | 20.0 | 37.5 | 52.8 | 51.8 | | |
| Clef-Flash joint | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Clef-Flash isolated | paper | 67.8 | 69.6 | 64.5 | 43.8 | 43.1 | 80.5 | 36.1 | 68.1 | 23.4 | 40.8 | 55.2 | 53.8 | | |
| Clef-Flash isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Prism-9B (reranker FT) | paper | 74.0 | 71.1 | 71.0 | 51.6 | 44.2 | 83.0 | 37.2 | 79.8 | 34.7 | 43.2 | 60.4 | 59.0 | | |
| Prism-9B (reranker FT) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Jev joint | paper | 73.0 | 70.9 | 70.7 | 50.3 | 46.1 | 83.3 | 37.8 | 80.3 | 33.5 | 45.5 | 60.6 | 59.1 | | |
| Jev joint | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Jev isolated | paper | 71.1 | 68.1 | 68.5 | 47.2 | 45.2 | 82.4 | 37.2 | 79.1 | 31.3 | 41.3 | 58.7 | 57.1 | | |
| Jev isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Qwen3-0.6B (untuned), S1Rank q. | paper | 32.6 | 30.1 | 32.5 | 17.3 | 14.3 | 50.3 | 16.2 | 18.8 | 11.5 | 14.3 | 24.8 | 23.8 | | |
| Qwen3-0.6B (untuned), S1Rank q. | **ours** | 32.5 (-0.1) | 30.1 (-0.1) | 32.7 (+0.2) | 17.3 (+0.0) | 14.3 (+0.1) | 50.5 (+0.2) | 16.2 (-0.0) | 18.7 (-0.1) | 11.5 (+0.0) | 14.2 (-0.1) | 24.8 | 23.8 | -0.0 | +0.0 |
| Kev-0.6B joint, S1Rank q. | paper | 18.4 | 13.9 | 19.1 | 12.3 | 11.0 | 34.0 | 12.0 | 1.1 | 4.5 | 6.1 | 12.9 | 13.2 | | |
| Kev-0.6B joint, S1Rank q. | **ours** | 18.4 (+0.0) | 13.9 (+0.0) | 19.1 (+0.0) | 12.3 (-0.0) | 10.9 (-0.1) | 34.0 (+0.0) | 12.0 (+0.0) | pending | pending | pending | – | – |  |  |
| Kev-0.6B isolated, S1Rank q. | paper | 33.4 | 29.3 | 39.8 | 22.5 | 18.8 | 58.2 | 17.0 | 16.2 | 13.0 | 21.5 | 26.9 | 27.0 | | |
| Kev-0.6B isolated, S1Rank q. | **ours** | 33.4 (+0.0) | 29.3 (-0.0) | 39.7 (-0.1) | 22.4 (-0.0) | 18.8 (-0.0) | 58.2 (+0.0) | 16.9 (-0.0) | 16.2 (-0.0) | 13.0 (-0.0) | 21.5 (+0.0) | 26.9 | 26.9 | -0.0 | -0.0 |
| Qwen3-8B (untuned), S1Rank q. | paper | 70.4 | 64.9 | 65.8 | 41.4 | 42.1 | 80.2 | 34.1 | 72.8 | 24.0 | 37.1 | 54.8 | 53.3 | | |
| Qwen3-8B (untuned), S1Rank q. | **ours** | 70.4 (+0.0) | 64.9 (+0.0) | pending | pending | pending | 80.2 (+0.0) | 34.1 (+0.0) | 72.8 (+0.0) | 24.0 (-0.0) | 37.1 (-0.0) | 54.8 | – | -0.0 |  |
| Kev-8B joint, S1Rank q. | paper | 63.4 | 57.7 | 60.1 | 37.5 | 35.7 | 48.2 | 19.8 | 19.2 | 9.7 | 36.7 | 36.4 | 38.8 | | |
| Kev-8B joint, S1Rank q. | **ours** | 63.4 (+0.0) | 57.7 (+0.0) | 60.1 (+0.0) | 37.5 (+0.0) | 35.7 (+0.0) | 48.2 (+0.0) | pending | pending | pending | pending | – | – |  |  |
| Kev-8B isolated, S1Rank q. | paper | 71.2 | 62.1 | 61.4 | 38.6 | 37.6 | 80.8 | 35.2 | 73.9 | 26.5 | 40.0 | 55.7 | 52.7 | | |
| Kev-8B isolated, S1Rank q. | **ours** | 71.2 (+0.0) | 62.1 (+0.0) | pending | pending | pending | 80.8 (+0.0) | 35.2 (+0.0) | 73.9 (+0.0) | 26.5 (+0.0) | 40.0 (+0.0) | 55.7 | – | +0.0 |  |
| Jev joint, S1Rank q. | paper | 73.3 | 71.4 | 72.2 | 50.0 | 46.8 | 85.0 | 38.2 | 81.0 | 39.9 | 46.8 | 62.2 | 60.5 | | |
| Jev joint, S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
