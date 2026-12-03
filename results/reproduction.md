nDCG@10 ×100 on the BM25 top-100. *paper*: the authors' released results.csv; *ours*: our rerun (in brackets: ours − paper).

| System | Source | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | Avg7 | Δ Avg7 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | paper | 50.6 | 48.0 | 59.5 | 32.2 | 67.9 | 44.2 | 31.8 | 47.7 | |
| BM25 | **ours** | 50.6 (+0.0) | 48.0 (+0.0) | 59.5 (+0.0) | 32.2 (+0.0) | 67.9 (+0.0) | 44.2 (+0.0) | 31.8 (+0.0) | 47.7 | +0.0 |
| Qwen3-0.6B (untuned) | paper | 43.3 | 32.7 | 50.9 | 15.1 | 14.2 | 16.8 | 15.3 | 26.9 | |
| Qwen3-0.6B (untuned) | **ours** | 43.4 (+0.1) | 32.8 (+0.1) | 50.7 (-0.2) | 15.2 (+0.1) | 14.2 (+0.1) | 16.7 (-0.1) | 15.3 (-0.0) | 26.9 | +0.0 |
| Kev-0.6B joint | paper | 23.3 | 15.1 | 36.8 | 12.4 | 4.5 | 5.2 | 8.4 | 15.1 | |
| Kev-0.6B joint | **ours** | 23.1 (-0.2) | 15.1 (+0.0) | 36.8 (-0.1) | 12.4 (+0.0) | pending | pending | pending | – |  |
| Kev-0.6B isolated | paper | 35.3 | 30.5 | 55.9 | 16.5 | 15.5 | 14.1 | 22.9 | 27.3 | |
| Kev-0.6B isolated | **ours** | 35.3 (-0.0) | 30.5 (-0.0) | 56.1 (+0.1) | 16.5 (-0.0) | 15.4 (-0.1) | 14.1 (+0.0) | 23.0 (+0.0) | 27.3 | -0.0 |
| Qwen3-Reranker-0.6B | paper | 69.5 | 64.0 | 86.2 | 36.4 | 76.6 | 35.7 | 42.7 | 58.7 | |
| Qwen3-Reranker-0.6B | **ours** | 69.5 (+0.0) | 64.1 (+0.0) | 86.1 (-0.1) | 36.3 (-0.0) | 76.6 (+0.0) | 35.8 (+0.1) | 42.7 (-0.0) | 58.7 | -0.0 |
| Qwen3-8B (untuned) | paper | 67.3 | 63.7 | 77.6 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | |
| Qwen3-8B (untuned) | **ours** | 67.3 (+0.0) | 63.7 (+0.0) | 77.5 (-0.1) | 32.7 (+0.0) | 73.3 (+0.0) | pending | pending | – |  |
| Kev-8B joint | paper | 62.7 | 55.2 | 53.1 | 20.4 | 17.9 | 12.3 | 36.2 | 36.8 | |
| Kev-8B joint | **ours** | 62.7 (+0.0) | 55.2 (+0.0) | 53.1 (+0.0) | pending | pending | pending | pending | – |  |
| Kev-8B isolated | paper | 69.0 | 63.1 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 54.3 | |
| Kev-8B isolated | **ours** | 69.0 (+0.0) | 63.1 (+0.0) | 80.6 (+0.0) | pending | pending | pending | pending | – |  |
| Qwen3-Reranker-8B | paper | 73.2 | 66.8 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | |
| Qwen3-Reranker-8B | **ours** | 73.2 (+0.0) | 66.8 (+0.0) | 84.0 (+0.0) | 37.3 (+0.0) | 79.9 (+0.0) | 43.1 (+0.0) | 46.2 (+0.0) | 61.5 | +0.0 |
| Jev joint | paper | 73.0 | 70.9 | 83.3 | 37.8 | 80.3 | 33.5 | 45.5 | 60.6 | |
| Jev joint | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Jev isolated | paper | 71.1 | 68.1 | 82.4 | 37.2 | 79.1 | 31.3 | 41.3 | 58.7 | |
| Jev isolated | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Qwen3-0.6B (untuned), S1Rank q. | paper | 32.6 | 30.1 | 50.3 | 16.2 | 18.8 | 11.5 | 14.3 | 24.8 | |
| Qwen3-0.6B (untuned), S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Kev-0.6B isolated, S1Rank q. | paper | 33.4 | 29.3 | 58.2 | 17.0 | 16.2 | 13.0 | 21.5 | 26.9 | |
| Kev-0.6B isolated, S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Qwen3-8B (untuned), S1Rank q. | paper | 70.4 | 64.9 | 80.2 | 34.1 | 72.8 | 24.0 | 37.1 | 54.8 | |
| Qwen3-8B (untuned), S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Kev-8B isolated, S1Rank q. | paper | 71.2 | 62.1 | 80.8 | 35.2 | 73.9 | 26.5 | 40.0 | 55.7 | |
| Kev-8B isolated, S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
| Jev joint, S1Rank q. | paper | 73.3 | 71.4 | 85.0 | 38.2 | 81.0 | 39.9 | 46.8 | 62.2 | |
| Jev joint, S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | – |  |
