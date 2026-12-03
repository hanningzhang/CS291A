## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

| System | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 43.4 [36.5, 50.3] ✓ | 32.8 [26.4, 39.2] ✓ | 50.7 [43.2, 58.4] ✓ | 15.2 [12.7, 17.8] ✓ | 14.2 [11.3, 17.3] ✓ | 16.7 [12.5, 21.1] ✓ | – |
| Kev-0.6B joint | 23.1 [16.3, 30.4] ✓ | 15.1 [10.7, 20.1] ✓ | 36.8 [30.0, 43.7] ✓ | – | – | – | – |
| Kev-0.6B isolated | 35.3 [27.0, 43.8] ✓ | 30.5 [23.7, 37.4] ✓ | 56.1 [48.3, 63.8] ✓ | 16.5 [13.9, 19.2] ✓ | 15.4 [12.4, 18.5] ✓ | 14.1 [10.3, 18.0] ✓ | 23.0 [20.8, 25.3] ✓ |
| Qwen3-Reranker-0.6B | 69.5 [62.6, 76.1] ✓ | 64.1 [57.3, 70.5] ✓ | 86.1 [80.9, 90.8] ✓ | 36.3 [32.9, 39.9] ✓ | 76.6 [72.7, 80.4] ✓ | 35.8 [29.5, 41.9] ✓ | 42.7 [40.2, 45.3] ✓ |
| Kev-8B joint | 62.7 [55.2, 69.7] ✓ | 55.2 [47.5, 62.6] ✓ | – | – | – | – | – |
| Kev-8B isolated | 69.0 [61.9, 75.8] ✓ | 63.1 [56.3, 69.7] ✓ | – | – | – | – | – |
| Qwen3-Reranker-8B | 73.2 [66.4, 79.6] ✓ | 66.8 [60.3, 72.9] ✓ | 84.0 [78.7, 88.9] ✓ | – | – | – | – |

Paper value inside our 95% CI: 30 of 30 cells.

## Reproduction: paired t-tests per backbone (Holm over 7 collections, α = 0.05)

Δ = mean per-query nDCG@10 difference ×100; **bold** = significant after Holm.

**Qwen3-0.6B** (best decision mode: isolated)

| Test | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | significant |
|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+34.2** | **+33.6** | **+30.1** | **+19.8** | **+61.2** | **+21.6** | **+19.7** | 7/7 |

Qwen3-8B: Kev runs incomplete, tests pending.


## Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
