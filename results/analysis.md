## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

| System | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 43.4 [36.5, 50.3] ✓ | 32.8 [26.4, 39.2] ✓ | 37.6 [32.3, 43.1] ✓ | 22.2 [17.9, 26.7] ✓ | 18.0 [14.5, 21.4] ✓ | 50.7 [43.2, 58.4] ✓ | 15.2 [12.7, 17.8] ✓ | 14.2 [11.3, 17.3] ✓ | 16.7 [12.5, 21.1] ✓ | 15.3 [13.5, 17.1] ✓ |
| Kev-0.6B joint | 23.1 [16.3, 30.4] ✓ | 15.1 [10.7, 20.1] ✓ | 20.2 [16.0, 24.6] ✓ | 12.9 [10.1, 15.7] ✓ | 12.1 [9.2, 15.1] ✓ | 36.8 [30.0, 43.7] ✓ | 12.4 [10.1, 14.8] ✓ | 4.6 [3.2, 6.1] ✓ | 5.2 [2.8, 8.3] ✓ | 8.3 [7.0, 9.7] ✓ |
| Kev-0.6B isolated | 35.3 [27.0, 43.8] ✓ | 30.5 [23.7, 37.4] ✓ | 40.1 [33.6, 47.0] ✓ | 22.7 [18.3, 27.4] ✓ | 18.9 [15.4, 22.6] ✓ | 56.1 [48.3, 63.8] ✓ | 16.5 [13.9, 19.2] ✓ | 15.4 [12.4, 18.5] ✓ | 14.1 [10.3, 18.0] ✓ | 23.0 [20.8, 25.3] ✓ |
| Qwen3-Reranker-0.6B | 69.5 [62.6, 76.1] ✓ | 64.1 [57.3, 70.5] ✓ | 65.2 [59.4, 70.9] ✓ | 46.4 [41.8, 51.0] ✓ | 38.7 [33.9, 43.4] ✓ | 86.1 [80.9, 90.8] ✓ | 36.3 [32.9, 39.9] ✓ | 76.6 [72.7, 80.4] ✓ | 35.8 [29.5, 41.9] ✓ | 42.7 [40.2, 45.3] ✓ |
| Qwen3-8B | 67.3 [59.1, 75.2] ✓ | 63.7 [57.1, 70.0] ✓ | 62.0 [56.3, 67.5] ✓ | 38.3 [33.6, 43.0] ✓ | 39.0 [33.8, 44.0] ✓ | 77.5 [72.6, 82.2] ✓ | 32.7 [29.6, 36.0] ✓ | 73.3 [69.0, 77.4] ✓ | 25.5 [19.3, 31.7] ✓ | 31.6 [29.1, 34.1] ✓ |
| Kev-8B joint | 62.7 [55.2, 69.7] ✓ | 55.2 [47.5, 62.6] ✓ | 59.1 [53.4, 64.8] ✓ | 35.5 [30.8, 40.1] ✓ | 34.3 [29.5, 39.0] ✓ | 53.1 [45.7, 60.6] ✓ | 20.4 [17.5, 23.3] ✓ | 17.9 [14.7, 21.3] ✓ | 12.3 [8.8, 16.2] ✓ | 36.2 [33.6, 38.9] ✓ |
| Kev-8B isolated | 69.0 [61.9, 75.8] ✓ | 63.1 [56.3, 69.7] ✓ | 61.9 [56.5, 67.3] ✓ | 38.6 [34.1, 43.4] ✓ | 36.4 [31.5, 41.4] ✓ | 80.6 [75.2, 85.7] ✓ | 33.8 [30.4, 37.2] ✓ | 69.8 [65.3, 74.1] ✓ | 25.2 [20.3, 30.1] ✓ | 39.0 [36.3, 41.8] ✓ |
| Qwen3-Reranker-8B | 73.2 [66.4, 79.6] ✓ | 66.8 [60.3, 72.9] ✓ | 67.0 [61.5, 72.6] ✓ | 51.2 [46.2, 56.2] ✓ | 45.2 [40.1, 50.3] ✓ | 84.0 [78.7, 88.9] ✓ | 37.3 [33.9, 40.9] ✓ | 79.9 [76.2, 83.4] ✓ | 43.1 [36.3, 49.7] ✓ | 46.2 [43.5, 48.9] ✓ |
| Qwen3.5-0.8B | 45.8 [38.2, 53.4] ✓ | 41.2 [34.9, 47.6] ✓ | 52.1 [46.3, 57.7] ✓ | 28.0 [23.8, 32.4] ✓ | 27.9 [23.9, 31.9] ✓ | 59.1 [51.3, 66.8] ✓ | 18.3 [15.6, 21.2] ✓ | 27.0 [23.1, 31.2] ✓ | 16.5 [12.3, 20.9] ✓ | 22.2 [20.1, 24.3] ✓ |
| Kev-0.8B joint | 37.9 [30.1, 45.6] ✓ | 33.7 [27.3, 40.3] ✓ | 41.1 [35.9, 46.5] ✓ | 21.2 [17.2, 25.5] ✓ | 20.0 [16.2, 23.7] ✓ | 46.2 [38.3, 54.3] ✓ | 20.3 [17.3, 23.3] ✓ | 30.0 [25.5, 34.6] ✓ | 12.2 [8.8, 15.8] ✓ | 16.4 [14.5, 18.4] ✓ |
| Kev-0.8B isolated | 41.8 [33.5, 50.0] ✓ | 38.4 [30.9, 45.9] ✓ | 48.0 [41.8, 54.3] ✓ | 24.8 [20.5, 29.4] ✓ | 24.0 [19.9, 28.0] ✓ | 68.1 [61.1, 74.8] ✓ | 19.2 [16.5, 22.0] ✓ | 31.5 [27.3, 35.9] ✓ | 16.5 [12.7, 20.5] ✓ | 29.9 [27.6, 32.2] ✓ |
| Prism-0.8B | 72.4 [65.4, 78.9] ✓ | 67.8 [61.4, 73.8] ✓ | 66.4 [60.6, 71.9] ✓ | 47.0 [41.9, 52.0] ✓ | 43.7 [38.6, 48.8] ✓ | 84.1 [79.1, 88.6] ✓ | 36.1 [32.7, 39.7] ✓ | 76.3 [72.3, 80.1] ✓ | 35.4 [29.7, 41.1] ✓ | 41.8 [39.0, 44.6] ✓ |
| Qwen3.5-4B | 67.9 [60.0, 75.4] ✓ | 64.0 [57.2, 70.4] ✓ | 65.8 [60.7, 70.9] ✓ | 42.3 [37.2, 47.4] ✓ | 40.3 [35.2, 45.3] ✓ | 78.0 [72.4, 83.3] ✓ | 33.3 [30.0, 36.8] ✓ | 74.1 [69.9, 78.0] ✓ | 25.3 [20.1, 30.8] ✓ | 33.1 [30.6, 35.6] ✓ |
| Kev-4B joint | 62.5 [55.3, 69.4] ✓ | 63.3 [55.8, 70.3] ✓ | 60.9 [55.1, 66.7] ✓ | 37.1 [32.4, 41.7] ✓ | 36.3 [31.4, 41.0] ✓ | 75.3 [68.9, 81.4] ✓ | 29.3 [26.0, 32.7] ✓ | 58.4 [53.5, 63.3] ✓ | 19.9 [15.0, 24.9] ✓ | 39.8 [37.1, 42.5] ✓ |
| Kev-4B isolated | 62.7 [55.0, 70.2] ✓ | 62.8 [56.4, 68.9] ✓ | 60.9 [55.3, 66.3] ✓ | 38.0 [33.2, 42.9] ✓ | 34.5 [29.5, 39.5] ✓ | 77.9 [72.5, 83.2] ✓ | 32.0 [28.9, 35.3] ✓ | 67.7 [63.1, 72.0] ✓ | 23.4 [19.1, 27.8] ✓ | 39.0 [36.3, 41.8] ✓ |
| Prism-4B | 74.4 [67.0, 81.2] ✓ | 68.9 [62.2, 75.2] ✓ | 70.1 [65.1, 75.1] ✓ | 50.1 [45.0, 55.1] ✓ | 46.2 [40.7, 51.5] ✓ | 84.6 [79.9, 88.9] ✓ | 37.5 [34.0, 41.1] ✓ | 76.9 [72.9, 80.6] ✓ | 34.3 [28.1, 40.2] ✓ | 43.7 [40.9, 46.6] ✓ |
| Qwen3.5-9B | 67.3 [59.2, 74.8] ✓ | 65.9 [59.1, 72.3] ✓ | 66.2 [60.9, 71.3] ✓ | 43.7 [38.5, 49.0] ✓ | 39.9 [34.6, 45.1] ✓ | 77.8 [72.5, 82.9] ✓ | 33.3 [30.0, 36.7] ✓ | 76.0 [72.0, 79.8] ✓ | 26.4 [20.6, 32.4] ✓ | 34.5 [31.9, 37.1] ✓ |
| Kev-9B joint | 62.2 [55.0, 69.1] ✓ | 62.3 [55.8, 68.5] ✓ | 60.5 [55.6, 65.6] ✓ | 37.7 [33.0, 42.5] ✓ | 36.5 [31.7, 41.4] ✓ | 76.9 [70.6, 82.9] ✓ | 31.4 [28.1, 34.8] ✓ | 56.0 [51.1, 61.0] ✓ | 23.7 [19.0, 28.6] ✓ | 36.1 [33.5, 38.7] ✓ |
| Kev-9B isolated | 63.3 [55.2, 71.1] ✓ | 64.0 [57.0, 70.5] ✓ | 60.1 [54.8, 65.4] ✓ | 38.8 [33.9, 43.9] ✓ | 34.8 [29.9, 39.6] ✓ | 76.0 [70.3, 81.3] ✓ | 33.3 [30.1, 36.7] ✓ | 71.7 [67.5, 75.8] ✓ | 21.9 [17.6, 26.5] ✓ | 35.6 [32.9, 38.3] ✓ |
| Clef-Flash joint | 67.7 [60.8, 74.4] ✓ | 66.8 [59.8, 73.5] ✓ | 63.7 [58.7, 68.7] ✓ | 43.0 [38.6, 47.7] ✓ | 41.0 [36.2, 45.7] ✓ | 81.0 [75.7, 85.9] ✓ | 34.0 [30.7, 37.5] ✓ | 62.6 [57.9, 67.2] ✓ | 20.2 [15.4, 25.4] ✓ | 37.6 [34.9, 40.3] ✓ |
| Clef-Flash isolated | 67.5 [59.7, 74.9] ✓ | 69.6 [62.7, 76.0] ✓ | 64.8 [59.0, 70.4] ✓ | 43.9 [39.0, 48.8] ✓ | 42.9 [37.9, 47.9] ✓ | 80.8 [75.7, 85.6] ✓ | 36.2 [32.8, 39.7] ✓ | 68.1 [63.7, 72.4] ✓ | 23.7 [19.2, 28.3] ✓ | 40.8 [38.0, 43.7] ✓ |
| Prism-9B | 74.0 [67.0, 80.6] ✓ | 71.0 [64.1, 77.6] ✓ | 70.9 [65.9, 75.8] ✓ | 51.6 [46.6, 56.5] ✓ | 44.3 [38.8, 49.7] ✓ | 83.1 [77.9, 87.9] ✓ | 37.2 [33.7, 40.7] ✓ | 79.8 [75.9, 83.5] ✓ | 34.8 [28.7, 40.9] ✓ | 43.1 [40.3, 46.0] ✓ |
| Qwen3.8-27B | 71.6 [64.4, 78.3] ✓ | 68.5 [61.4, 75.2] ✓ | 67.4 [62.5, 72.2] ✓ | 45.6 [40.5, 50.8] ✓ | 44.7 [39.4, 49.9] ✓ | 82.9 [77.9, 87.5] ✓ | 37.2 [33.8, 40.8] ✓ | 73.9 [69.7, 78.0] ✓ | 30.5 [24.3, 36.9] ✓ | 42.1 [39.4, 44.9] ✓ |
| Kev-27B joint | 72.8 [66.3, 79.3] ✓ | 72.9 [65.7, 79.6] ✓ | 70.7 [65.6, 75.6] ✓ | 50.8 [45.9, 55.8] ✓ | 49.4 [43.7, 54.9] ✓ | 84.1 [78.8, 89.1] ✓ | 38.3 [34.9, 41.9] ✓ | 81.1 [77.4, 84.7] ✓ | 35.8 [29.1, 42.5] ✓ | 45.1 [42.3, 47.9] ✓ |
| Kev-27B isolated | 73.1 [66.4, 79.6] ✓ | 70.4 [63.6, 76.8] ✓ | 70.4 [65.0, 75.4] ✓ | 50.6 [45.6, 55.5] ✓ | 46.7 [41.5, 51.9] ✓ | 83.6 [78.8, 88.2] ✓ | 37.8 [34.3, 41.5] ✓ | 80.5 [76.8, 84.0] ✓ | 32.0 [26.4, 37.5] ✓ | 45.3 [42.5, 48.1] ✓ |
| Clef (27B) joint | 69.9 [62.8, 76.6] ✓ | 72.0 [65.4, 78.2] ✓ | 65.9 [60.6, 71.1] ✓ | 48.3 [43.3, 53.2] ✓ | 46.0 [40.9, 51.1] ✓ | 81.3 [76.4, 86.0] ✓ | 35.5 [32.1, 39.0] ✓ | 58.5 [53.5, 63.5] ✓ | 29.3 [23.8, 35.0] ✓ | 40.8 [38.1, 43.6] ✓ |
| Clef (27B) isolated | 69.5 [61.4, 76.9] ✓ | 68.8 [61.5, 75.6] ✓ | 66.3 [61.0, 71.6] ✓ | 43.8 [39.0, 48.6] ✓ | 43.4 [38.4, 48.4] ✓ | 80.7 [75.4, 85.6] ✓ | 36.0 [32.6, 39.6] ✓ | 63.1 [58.3, 67.8] ✓ | 28.5 [22.9, 34.2] ✓ | 40.5 [37.8, 43.3] ✓ |
| Qwen3-0.6B, S1Rank q. | 32.5 [26.4, 39.2] ✓ | 30.1 [24.2, 36.1] ✓ | 32.7 [27.0, 38.7] ✓ | 17.3 [14.0, 20.6] ✓ | 14.3 [11.5, 17.3] ✓ | 50.5 [43.6, 57.6] ✓ | 16.2 [13.6, 19.0] ✓ | 18.7 [15.3, 22.2] ✓ | 11.5 [8.2, 15.1] ✓ | 14.2 [12.5, 15.9] ✓ |
| Kev-0.6B joint, S1Rank q. | 18.4 [11.5, 25.7] ✓ | 13.9 [9.9, 18.4] ✓ | 19.1 [14.9, 23.7] ✓ | 12.3 [9.7, 15.1] ✓ | 10.9 [8.1, 14.0] ✓ | 34.0 [27.4, 41.0] ✓ | 12.0 [9.7, 14.3] ✓ | 1.1 [0.5, 1.8] ✓ | 4.5 [2.2, 7.3] ✓ | 6.1 [5.0, 7.2] ✓ |
| Kev-0.6B isolated, S1Rank q. | 33.4 [25.0, 42.1] ✓ | 29.3 [22.8, 35.9] ✓ | 39.7 [33.3, 46.4] ✓ | 22.4 [18.3, 26.8] ✓ | 18.8 [15.3, 22.4] ✓ | 58.2 [50.9, 65.3] ✓ | 16.9 [14.2, 19.7] ✓ | 16.2 [13.1, 19.4] ✓ | 13.0 [9.6, 16.5] ✓ | 21.5 [19.3, 23.7] ✓ |
| Qwen3-8B, S1Rank q. | 70.4 [62.8, 77.6] ✓ | 64.9 [58.4, 71.1] ✓ | 65.8 [60.3, 71.1] ✓ | 41.4 [36.6, 46.2] ✓ | 42.1 [37.0, 47.0] ✓ | 80.2 [75.5, 84.9] ✓ | 34.1 [30.8, 37.6] ✓ | 72.8 [68.6, 76.9] ✓ | 24.0 [18.4, 29.7] ✓ | 37.1 [34.5, 39.8] ✓ |
| Kev-8B joint, S1Rank q. | 63.4 [56.4, 70.2] ✓ | 57.7 [50.5, 64.8] ✓ | 60.1 [54.5, 65.7] ✓ | 37.5 [32.6, 42.2] ✓ | 35.7 [30.9, 40.7] ✓ | 48.2 [40.5, 56.0] ✓ | 19.8 [16.8, 22.8] ✓ | 19.2 [15.9, 22.7] ✓ | 9.7 [6.9, 12.9] ✓ | 36.7 [34.2, 39.3] ✓ |
| Kev-8B isolated, S1Rank q. | 71.2 [64.3, 77.8] ✓ | 62.1 [55.0, 69.0] ✓ | 61.4 [55.7, 67.0] ✓ | 38.6 [34.0, 43.3] ✓ | 37.6 [32.7, 42.6] ✓ | 80.8 [75.7, 85.6] ✓ | 35.2 [31.8, 38.7] ✓ | 73.9 [69.8, 78.0] ✓ | 26.5 [21.6, 31.5] ✓ | 40.0 [37.3, 42.9] ✓ |

Paper value inside our 95% CI: 330 of 330 cells.

## Reproduction: the paper's paired t-tests (Holm over 10 collections)

Every test the paper released (results.csv, job = significance) whose two systems we reran, recomputed on our per-query nDCG@10 (the paper released 430 decisions in total, incl. S1Rank-question and Jev tests).

**356 of 360 test decisions agree with the paper; largest |t(ours) − t(paper)| = 0.55.** S1Rank's question: 168 of 170; paper's question: 188 of 190. The paper released 430 decisions; the rest involve systems we could not run (Jev, the authors' own fine-tunes).

| Pair | Comparison | significant (ours, of 10) | significant (paper, of 10) | max abs Δt |
|---|---|---|---|---|
| clef-flash-isolated vs qwen3.5-9b-prompted-answer (paper's q.) | decision-vs-base | 4 | 4 | 0.23 |
| clef-flash-isolated vs qwen3.5-9b-prompted (S1Rank's q.) | decision-vs-base | 5 | 5 | 0.31 |
| clef-flash-joint vs clef-flash-isolated (paper's q.) | joint-vs-isolated | 3 | 3 | 0.37 |
| clef-flash-joint vs clef-flash-isolated (S1Rank's q.) | joint-vs-isolated | 2 | 2 | 0.26 |
| clef-joint vs clef-isolated (paper's q.) | joint-vs-isolated | 0 | 0 | 0.49 |
| clef-joint vs clef-isolated (S1Rank's q.) | joint-vs-isolated | 2 | 1 | 0.32 |
| kev-0.6b-isolated vs qwen3-0.6b-prompted-answer (paper's q.) | decision-vs-base | 1 | 1 | 0.15 |
| kev-0.6b-isolated vs qwen3-0.6b-prompted (S1Rank's q.) | decision-vs-base | 1 | 1 | 0.15 |
| kev-0.6b-joint vs kev-0.6b-isolated (paper's q.) | joint-vs-isolated | 10 | 10 | 0.13 |
| kev-0.6b-joint vs kev-0.6b-isolated (S1Rank's q.) | joint-vs-isolated | 10 | 10 | 0.08 |
| kev-0.8b-isolated vs qwen3.5-0.8b-prompted-answer (paper's q.) | decision-vs-base | 2 | 2 | 0.07 |
| kev-0.8b-isolated vs qwen3.5-0.8b-prompted (S1Rank's q.) | decision-vs-base | 1 | 1 | 0.11 |
| kev-0.8b-joint vs kev-0.8b-isolated (paper's q.) | joint-vs-isolated | 2 | 2 | 0.07 |
| kev-0.8b-joint vs kev-0.8b-isolated (S1Rank's q.) | joint-vs-isolated | 7 | 7 | 0.13 |
| kev-27b-joint vs kev-27b-isolated (paper's q.) | joint-vs-isolated | 0 | 0 | 0.39 |
| kev-27b-joint vs qwen3.8-27b-prompted-answer (paper's q.) | decision-vs-base | 6 | 8 | 0.32 |
| kev-27b-joint vs qwen3.8-27b-prompted (S1Rank's q.) | decision-vs-base | 9 | 8 | 0.55 |
| kev-4b-isolated vs qwen3.5-4b-prompted-answer (paper's q.) | decision-vs-base | 3 | 3 | 0.10 |
| kev-4b-isolated vs qwen3.5-4b-prompted (S1Rank's q.) | decision-vs-base | 2 | 2 | 0.07 |
| kev-4b-joint vs kev-4b-isolated (paper's q.) | joint-vs-isolated | 2 | 2 | 0.08 |
| kev-4b-joint vs kev-4b-isolated (S1Rank's q.) | joint-vs-isolated | 3 | 3 | 0.02 |
| kev-8b-isolated vs qwen3-8b-prompted-answer (paper's q.) | decision-vs-base | 1 | 1 | 0.05 |
| kev-8b-isolated vs qwen3-8b-prompted (S1Rank's q.) | decision-vs-base | 3 | 3 | 0.02 |
| kev-8b-joint vs kev-8b-isolated (paper's q.) | joint-vs-isolated | 5 | 5 | 0.02 |
| kev-8b-joint vs kev-8b-isolated (S1Rank's q.) | joint-vs-isolated | 6 | 6 | 0.01 |
| kev-9b-joint vs kev-9b-isolated (paper's q.) | joint-vs-isolated | 1 | 1 | 0.04 |
| prism-0.8b vs kev-0.8b-isolated (paper's q.) | reranker-vs-decision | 10 | 10 | 0.13 |
| prism-0.8b vs kev-0.8b-isolated (S1Rank's q.) | reranker-vs-decision | 10 | 10 | 0.12 |
| prism-4b vs kev-4b-isolated (paper's q.) | reranker-vs-decision | 10 | 10 | 0.07 |
| prism-4b vs kev-4b-isolated (S1Rank's q.) | reranker-vs-decision | 9 | 9 | 0.14 |
| prism-9b vs clef-flash-isolated (paper's q.) | reranker-vs-decision | 6 | 6 | 0.24 |
| prism-9b vs clef-flash-isolated (S1Rank's q.) | reranker-vs-decision | 5 | 5 | 0.26 |
| qwen3-reranker-0.6b vs kev-0.6b-isolated (paper's q.) | reranker-vs-decision | 10 | 10 | 0.13 |
| qwen3-reranker-0.6b vs kev-0.6b-isolated (S1Rank's q.) | reranker-vs-decision | 10 | 10 | 0.06 |
| qwen3-reranker-8b vs kev-8b-isolated (paper's q.) | reranker-vs-decision | 7 | 7 | 0.03 |
| qwen3-reranker-8b vs kev-8b-isolated (S1Rank's q.) | reranker-vs-decision | 7 | 7 | 0.02 |

Disagreements:

- clef-joint vs clef-isolated (joint-vs-isolated) on NFC: ours t = -2.82, paper t = -2.76
- kev-27b-joint vs qwen3.8-27b-prompted-answer (decision-vs-base) on DL20: ours t = 2.53, paper t = 2.70
- kev-27b-joint vs qwen3.8-27b-prompted-answer (decision-vs-base) on Touché: ours t = 2.59, paper t = 2.70
- kev-27b-joint vs qwen3.8-27b-prompted (decision-vs-base) on DL19: ours t = 2.45, paper t = 2.30


## Extension: the paper's comparisons on the new sets (paper's question; Δ ×100, Holm over 9 sets)

**Qwen3-0.6B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+31.7** | **+53.2** | **+32.2** | **+68.3** | **+26.2** | **+12.6** | **+68.9** | **+24.0** | **+27.6** | 9/9 |
| † Kev isolated − untuned | +3.3 | +2.2 | -0.3 | **-5.6** | **+20.3** | **+3.4** | **+10.6** | **+6.1** | **+6.8** | 6/9 |
| ‡ Kev joint − isolated | **-14.2** | **-19.8** | **-5.1** | **+1.1** | **-3.8** | **-5.3** | **-14.1** | **-6.5** | **-8.1** | 9/9 |

**Qwen3-8B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+11.6** | **+28.5** | **+13.1** | **+64.5** | **+8.2** | **+4.9** | **+45.0** | **+21.2** | **+15.3** | 9/9 |
| † Kev isolated − untuned | +0.0 | **-2.9** | **+2.7** | -0.1 | **+8.9** | **+1.4** | **-5.6** | -0.3 | **+6.6** | 6/9 |

**Qwen3.5-0.8B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+28.2** | **+43.4** | **+29.1** | **+47.3** | **+24.4** | **+9.1** | **+42.7** | **+2.2** | **+19.7** | 9/9 |
| † Kev isolated − untuned | **-7.1** | **-20.4** | **-1.9** | **-6.0** | **-12.3** | **+4.3** | **+15.3** | **+8.7** | **+5.2** | 9/9 |

**Qwen3.5-4B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+12.1** | **+21.1** | **+9.6** | **+19.9** | **+5.3** | **+1.7** | **+24.7** | **+8.5** | **+11.0** | 9/9 |
| † Kev isolated − untuned | **-5.1** | **-11.3** | -1.7 | -0.8 | **+9.4** | +0.9 | **-6.4** | **-2.6** | **+7.6** | 6/9 |

**Qwen3.5-9B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+25.1** | **+30.8** | **+9.9** | **+19.6** | **+7.9** | **+2.3** | **+34.6** | **+8.1** | – | 8/8 |
| † Kev isolated − untuned | **-18.5** | **-18.8** | -0.3 | **-11.0** | **+5.7** | -0.1 | **-19.4** | **-2.0** | – | 6/8 |


## Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | = | = | = | +0.7 | -8.3* | +0.1 | -0.1 | +3.8* | +0.3 |
| Qwen3-8B | = | = | = | +21.4* | +15.1* | -0.1 | -3.5* | -0.6 | +6.5* |
| Kev-0.6B isolated | = | = | = | +5.6* | +8.0* | -2.0* | -1.5 | -3.0* | +1.3* |
| Kev-8B isolated | = | = | = | +20.9* | +6.7* | +1.1* | -0.8 | +0.5 | +7.4* |
| Qwen3-Reranker-0.6B | +2.1* | +1.7* | +3.0* | +6.6* | -1.4* | +1.4* | +2.5* | +4.8* | +2.8* |
| Qwen3-Reranker-8B | +6.7* | +2.3* | +3.9* | +3.5* | +4.4* | +3.2* | +1.1* | +0.6 | +4.9* |
