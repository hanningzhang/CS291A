## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

| System | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 43.4 [36.5, 50.3] ✓ | 32.8 [26.4, 39.2] ✓ | 50.7 [43.2, 58.4] ✓ | 15.2 [12.7, 17.8] ✓ | 14.2 [11.3, 17.3] ✓ | 16.7 [12.5, 21.1] ✓ | 15.3 [13.5, 17.1] ✓ |
| Kev-0.6B joint | 23.1 [16.3, 30.4] ✓ | 15.1 [10.7, 20.1] ✓ | 36.8 [30.0, 43.7] ✓ | 12.4 [10.1, 14.8] ✓ | – | – | – |
| Kev-0.6B isolated | 35.3 [27.0, 43.8] ✓ | 30.5 [23.7, 37.4] ✓ | 56.1 [48.3, 63.8] ✓ | 16.5 [13.9, 19.2] ✓ | 15.4 [12.4, 18.5] ✓ | 14.1 [10.3, 18.0] ✓ | 23.0 [20.8, 25.3] ✓ |
| Qwen3-Reranker-0.6B | 69.5 [62.6, 76.1] ✓ | 64.1 [57.3, 70.5] ✓ | 86.1 [80.9, 90.8] ✓ | 36.3 [32.9, 39.9] ✓ | 76.6 [72.7, 80.4] ✓ | 35.8 [29.5, 41.9] ✓ | 42.7 [40.2, 45.3] ✓ |
| Qwen3-8B | 67.3 [59.1, 75.2] ✓ | 63.7 [57.1, 70.0] ✓ | 77.5 [72.6, 82.2] ✓ | 32.7 [29.6, 36.0] ✓ | 73.3 [69.0, 77.4] ✓ | – | – |
| Kev-8B joint | 62.7 [55.2, 69.7] ✓ | 55.2 [47.5, 62.6] ✓ | 53.1 [45.7, 60.6] ✓ | – | – | – | – |
| Kev-8B isolated | 69.0 [61.9, 75.8] ✓ | 63.1 [56.3, 69.7] ✓ | 80.6 [75.2, 85.7] ✓ | – | – | – | – |
| Qwen3-Reranker-8B | 73.2 [66.4, 79.6] ✓ | 66.8 [60.3, 72.9] ✓ | 84.0 [78.7, 88.9] ✓ | 37.3 [33.9, 40.9] ✓ | 79.9 [76.2, 83.4] ✓ | 43.1 [36.3, 49.7] ✓ | 46.2 [43.5, 48.9] ✓ |

Paper value inside our 95% CI: 43 of 43 cells.

## Reproduction: paired t-tests per backbone (Holm over 7 collections, α = 0.05)

Δ = mean per-query nDCG@10 difference ×100; **bold** = significant after Holm.

**Qwen3-0.6B** (best decision mode: isolated)

| Test | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | significant |
|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+34.2** | **+33.6** | **+30.1** | **+19.8** | **+61.2** | **+21.6** | **+19.7** | 7/7 |
| † Kev isolated − untuned | -8.1 | -2.3 | +5.4 | +1.3 | +1.2 | -2.6 | **+7.7** | 1/7 |

Qwen3-8B: Kev runs incomplete, tests pending.


## Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
