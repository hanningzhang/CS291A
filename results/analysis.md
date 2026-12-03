## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

| System | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 43.4 [36.5, 50.3] ✓ | 32.8 [26.4, 39.2] ✓ | 50.7 [43.2, 58.4] ✓ | 15.2 [12.7, 17.8] ✓ | 14.2 [11.3, 17.3] ✓ | 16.7 [12.5, 21.1] ✓ | 15.3 [13.5, 17.1] ✓ |
| Kev-0.6B joint | 23.1 [16.3, 30.4] ✓ | 15.1 [10.7, 20.1] ✓ | 36.8 [30.0, 43.7] ✓ | 12.4 [10.1, 14.8] ✓ | 4.6 [3.2, 6.1] ✓ | 5.2 [2.8, 8.3] ✓ | 8.3 [7.0, 9.7] ✓ |
| Kev-0.6B isolated | 35.3 [27.0, 43.8] ✓ | 30.5 [23.7, 37.4] ✓ | 56.1 [48.3, 63.8] ✓ | 16.5 [13.9, 19.2] ✓ | 15.4 [12.4, 18.5] ✓ | 14.1 [10.3, 18.0] ✓ | 23.0 [20.8, 25.3] ✓ |
| Qwen3-Reranker-0.6B | 69.5 [62.6, 76.1] ✓ | 64.1 [57.3, 70.5] ✓ | 86.1 [80.9, 90.8] ✓ | 36.3 [32.9, 39.9] ✓ | 76.6 [72.7, 80.4] ✓ | 35.8 [29.5, 41.9] ✓ | 42.7 [40.2, 45.3] ✓ |
| Qwen3-8B | 67.3 [59.1, 75.2] ✓ | 63.7 [57.1, 70.0] ✓ | 77.5 [72.6, 82.2] ✓ | 32.7 [29.6, 36.0] ✓ | 73.3 [69.0, 77.4] ✓ | 25.5 [19.3, 31.7] ✓ | 31.6 [29.1, 34.1] ✓ |
| Kev-8B joint | 62.7 [55.2, 69.7] ✓ | 55.2 [47.5, 62.6] ✓ | 53.1 [45.7, 60.6] ✓ | 20.4 [17.5, 23.3] ✓ | – | – | – |
| Kev-8B isolated | 69.0 [61.9, 75.8] ✓ | 63.1 [56.3, 69.7] ✓ | 80.6 [75.2, 85.7] ✓ | 33.8 [30.4, 37.2] ✓ | 69.8 [65.3, 74.1] ✓ | 25.2 [20.3, 30.1] ✓ | 39.0 [36.3, 41.8] ✓ |
| Qwen3-Reranker-8B | 73.2 [66.4, 79.6] ✓ | 66.8 [60.3, 72.9] ✓ | 84.0 [78.7, 88.9] ✓ | 37.3 [33.9, 40.9] ✓ | 79.9 [76.2, 83.4] ✓ | 43.1 [36.3, 49.7] ✓ | 46.2 [43.5, 48.9] ✓ |
| Qwen3-0.6B, S1Rank q. | 32.5 [26.4, 39.2] ✓ | 30.1 [24.2, 36.1] ✓ | 50.5 [43.6, 57.6] ✓ | 16.2 [13.6, 19.0] ✓ | 18.7 [15.3, 22.2] ✓ | 11.5 [8.2, 15.1] ✓ | 14.2 [12.5, 15.9] ✓ |
| Qwen3-8B, S1Rank q. | 70.4 [62.8, 77.6] ✓ | 64.9 [58.4, 71.1] ✓ | 80.2 [75.5, 84.9] ✓ | 34.1 [30.8, 37.6] ✓ | 72.8 [68.6, 76.9] ✓ | 24.0 [18.4, 29.7] ✓ | 37.1 [34.5, 39.8] ✓ |
| Kev-0.6B isolated, S1Rank q. | 33.4 [25.0, 42.1] ✓ | 29.3 [22.8, 35.9] ✓ | 58.2 [50.9, 65.3] ✓ | 16.9 [14.2, 19.7] ✓ | 16.2 [13.1, 19.4] ✓ | 13.0 [9.6, 16.5] ✓ | 21.5 [19.3, 23.7] ✓ |
| Kev-8B isolated, S1Rank q. | 71.2 [64.3, 77.8] ✓ | 62.1 [55.0, 69.0] ✓ | 80.8 [75.7, 85.6] ✓ | – | – | – | – |

Paper value inside our 95% CI: 77 of 77 cells.

## Reproduction: paired t-tests per backbone (Holm over 7 collections, α = 0.05)

Δ = mean per-query nDCG@10 difference ×100; **bold** = significant after Holm.

**Qwen3-0.6B** (best decision mode: isolated)

| Test | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | significant |
|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+34.2** | **+33.6** | **+30.1** | **+19.8** | **+61.2** | **+21.6** | **+19.7** | 7/7 |
| † Kev isolated − untuned | -8.1 | -2.3 | +5.4 | +1.3 | +1.2 | -2.6 | **+7.7** | 1/7 |
| ‡ Kev joint − isolated | **-12.2** | **-15.4** | **-19.3** | **-4.1** | **-10.8** | **-8.9** | **-14.7** | 7/7 |

**Qwen3-8B** (best decision mode: isolated)

| Test | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | significant |
|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | +4.2 | +3.7 | +3.4 | **+3.6** | **+10.1** | **+17.9** | **+7.2** | 4/7 |
| † Kev isolated − untuned | +1.6 | -0.6 | +3.1 | +1.1 | -3.5 | -0.3 | **+7.4** | 1/7 |


## Extension: the paper's comparisons on the new sets (paper's question; Δ ×100, Holm over 9 sets)

**Qwen3-0.6B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+31.7** | **+53.2** | **+32.2** | **+68.3** | **+26.2** | **+12.6** | **+68.9** | **+24.0** | **+27.6** | 9/9 |
| † Kev isolated − untuned | +3.3 | +2.2 | -0.3 | **-5.6** | **+20.3** | **+3.4** | **+10.6** | **+6.1** | **+6.8** | 6/9 |

**Qwen3-8B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | – | – | **+13.1** | – | – | – | – | – | – | 1/1 |
| † Kev isolated − untuned | – | – | **+2.7** | – | – | – | – | – | – | 1/1 |


## Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | = | = | = | +0.7 | -8.3* | +0.1 | -0.1 | +3.8* | +0.3 |
| Qwen3-8B | = | = | = | +21.4* | – | -0.1 | – | – | – |
| Kev-0.6B isolated | = | = | = | +5.6* | +8.0* | -2.0* | -1.5 | -3.0* | – |
| Qwen3-Reranker-0.6B | +2.1* | +1.7* | +3.0* | +6.6* | -1.4* | +1.4* | +2.5* | +4.8* | +2.8* |
| Qwen3-Reranker-8B | – | – | +3.9* | +3.5* | – | – | – | – | – |
