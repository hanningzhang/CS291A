Analyses of our stored per-pair outputs (no new model runs), by `repro/extra_analyses.py` (2026-12-03 10:52 UTC; 616 merged configurations). nDCG@10 ×100 from the authors' `cdm.evaluation.evaluate`; fused and compared rankings break score ties by BM25 rank, depth runs keep the stored scores.

Pending (no merged run yet): Kev-0.6B joint ≈, answer q.: cqadupstack (5 forums).

## (a) Rerank depth

nDCG@10 ×100 when only the BM25 top-k is reranked by the stored score and the rest keeps BM25 order below it. ≈ = Kev joint: approximate, since its probabilities came from a state with all 100 passages. *best − 100*: gain of the best depth over the full top-100; *sets < 100*: sets whose best depth is below 100.

**Reproduction sets** (mean over the 7 collections; BM25 = 47.7)

| System | k=10 | k=20 | k=30 | k=50 | k=100 | best k | best − 100 | sets < 100 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 42.9 | 37.9 | 35.0 | 31.9 | 26.9 | 10 | +16.0 | 7/7 |
| Kev-0.6B joint ≈ | 40.9 | 33.6 | 29.6 | 24.1 | 15.1 | 10 | +25.8 | 7/7 |
| Kev-0.6B isolated | 43.4 | 38.9 | 35.2 | 31.8 | 27.3 | 10 | +16.1 | 7/7 |
| Qwen3-Reranker-0.6B | 50.7 | 55.2 | 56.4 | 57.7 | 58.7 | 100 | +0.0 | 2/7 |
| Qwen3-8B (untuned) | 50.4 | 53.1 | 53.6 | 53.5 | 53.1 | 30 | +0.5 | 4/7 |
| Kev-8B joint ≈ | 44.5 | 44.1 | 43.1 | 41.0 | 36.8 | 10 | +7.7 | 7/7 |
| Kev-8B isolated | 50.3 | 53.2 | 54.0 | 54.2 | 54.3 | 100 | +0.0 | 4/7 |
| Qwen3-Reranker-8B | 51.7 | 57.0 | 58.8 | 59.9 | 61.5 | 100 | +0.0 | 1/7 |
| Qwen3-0.6B, S1Rank q. | 42.4 | 37.4 | 33.7 | 29.7 | 24.8 | 10 | +17.6 | 7/7 |
| Kev-0.6B isolated, S1Rank q. | 43.0 | 38.1 | 35.0 | 31.4 | 26.9 | 10 | +16.1 | 7/7 |
| Qwen3-8B, S1Rank q. | 50.5 | 53.9 | 54.7 | 54.7 | 54.8 | 100 | +0.0 | 4/7 |
| Kev-8B isolated, S1Rank q. | 50.9 | 54.6 | 55.1 | 55.6 | 55.7 | 100 | +0.0 | 3/7 |

**Extension sets** (mean over the 9 sets, CQADupStack averaged over its 12 forums first; BM25 on the samples = 39.7; *sets < 100* counts the 9 sets)

| System | k=10 | k=20 | k=30 | k=50 | k=100 | best k | best − 100 | sets < 100 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, answer q. | 30.2 | 23.5 | 19.9 | 16.1 | 12.3 | 10 | +17.9 | 9/9 |
| Qwen3-0.6B, task q. | 30.3 | 23.8 | 20.0 | 16.0 | 11.9 | 10 | +18.4 | 9/9 |
| Kev-0.6B isolated, answer q. | 32.1 | 26.0 | 23.4 | 20.5 | 17.5 | 10 | +14.6 | 9/9 |
| Kev-0.6B isolated, task q. | 33.3 | 28.1 | 24.9 | 21.7 | 18.4 | 10 | +14.8 | 9/9 |
| Kev-0.6B joint ≈, answer q. | pending (8/9) |||||||
| Kev-0.6B joint ≈, task q. | 28.9 | 22.7 | 20.2 | 15.5 | 9.8 | 10 | +19.1 | 9/9 |
| Qwen3-Reranker-0.6B, web instr. | 46.6 | 51.2 | 53.0 | 54.4 | 55.8 | 100 | +0.0 | 0/9 |
| Qwen3-Reranker-0.6B, task instr. | 47.8 | 52.8 | 55.0 | 56.7 | 58.4 | 100 | +0.0 | 1/9 |
| Qwen3-8B, answer q. | 38.1 | 37.6 | 37.1 | 35.9 | 34.6 | 10 | +3.4 | 7/9 |
| Qwen3-8B, task q. | 40.3 | 40.9 | 40.7 | 39.9 | 38.9 | 20 | +2.0 | 7/9 |
| Kev-8B isolated, answer q. | 38.8 | 38.3 | 38.0 | 37.0 | 35.8 | 10 | +3.0 | 7/9 |
| Kev-8B isolated, task q. | 40.9 | 41.8 | 41.6 | 40.7 | 39.8 | 20 | +1.9 | 7/9 |
| Qwen3-Reranker-8B, web instr. | 47.9 | 53.0 | 55.4 | 57.4 | 59.4 | 100 | +0.0 | 1/9 |
| Qwen3-Reranker-8B, task instr. | 49.4 | 55.2 | 57.9 | 60.2 | 62.8 | 100 | +0.0 | 0/9 |

Parity check: k = 100 reproduces the stored perquery.csv for all 616 configurations (max |Δ nDCG@10| = 1.1e-16).

## (b) Fusion with BM25

*fused*: α·minmax(z) + (1 − α)·minmax(BM25 score), both min-max normalised per query, z = the model's log-odds (the stored logit for Qwen3-Reranker and the untuned models, logit(P) for Kev), α (weight on the model) tuned on the mean of DL19 and DL20 over α ∈ {0, 0.05, …, 1} and applied unchanged to the other sets (DL19+20 values are therefore in-sample). *RRF*: 1/(60 + rank_BM25) + 1/(60 + rank_model), no parameter. *sig.*: paired t-test per set, Holm over the 5 BEIR / 9 extension sets: sets where fused is significantly better / worse than the model alone and than BM25. *fused on P*: the same interpolation with the raw probability α·P + (1 − α)·minmax(BM25) (its own α*, also tuned on DL19+20); where P saturates near 1 (untuned Qwen3) it carries almost no ranking signal next to BM25, so that variant falls back to BM25 or to the model alone. nDCG@10 ×100.

**Reproduction sets** (BM25: DL19+20 49.3, BEIR-5 47.1)

| System | α* | DL alone | DL fused | BEIR-5 alone | BEIR-5 fused | BEIR-5 RRF | fused vs alone (+/−) | fused vs BM25 (+/−) | α* on P | BEIR-5 fused on P |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.45 | 38.1 | 53.7 | 22.4 | 47.0 | 37.0 | 5/0 of 5 | 0/1 of 5 | 0.10 | 47.1 |
| Kev-0.6B joint | 0.15 | 19.1 | 49.4 | 13.5 | 47.2 | 34.2 | 5/0 of 5 | 0/0 of 5 | 0.50 | 46.7 |
| Kev-0.6B isolated | 0.40 | 32.9 | 50.7 | 25.0 | 47.3 | 39.1 | 5/0 of 5 | 2/1 of 5 | 0.30 | 46.8 |
| Qwen3-Reranker-0.6B | 0.90 | 66.8 | 67.1 | 55.5 | 56.1 | 53.9 | 2/0 of 5 | 4/0 of 5 | 1.00 | 55.5 |
| Qwen3-8B (untuned) | 0.70 | 65.5 | 67.6 | 48.1 | 53.2 | 52.0 | 3/0 of 5 | 4/0 of 5 | 1.00 | 48.2 |
| Kev-8B joint | 0.75 | 58.9 | 62.9 | 28.0 | 37.1 | 40.0 | 4/0 of 5 | 1/3 of 5 | 0.70 | 40.8 |
| Kev-8B isolated | 0.75 | 66.0 | 67.6 | 49.7 | 53.4 | 52.1 | 4/0 of 5 | 4/1 of 5 | 0.85 | 53.0 |
| Qwen3-Reranker-8B | 0.95 | 70.0 | 70.5 | 58.1 | 58.5 | 54.9 | 1/0 of 5 | 4/0 of 5 | 0.95 | 58.4 |

**Extension sets** (9-set means, CQADupStack forums averaged first; BM25 39.7; task rows use the α* of the paper-question row)

| System | α* | alone | fused | RRF | fused vs alone (+/−) | fused vs BM25 (+/−) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned), answer q. | 0.45 | 12.3 | 39.0 | 27.6 | 9/0 of 9 | 1/4 of 9 |
| Qwen3-0.6B (untuned), task q. | 0.45 | 11.9 | 39.4 | 28.3 | 9/0 of 9 | 1/3 of 9 |
| Kev-0.6B joint, answer q. | 0.15 | pending (8/9) ||||| 
| Kev-0.6B isolated, answer q. | 0.40 | 17.5 | 39.5 | 29.8 | 9/0 of 9 | 3/1 of 9 |
| Kev-0.6B isolated, task q. | 0.40 | 18.4 | 40.9 | 31.8 | 9/0 of 9 | 3/1 of 9 |
| Qwen3-Reranker-0.6B, web instr. | 0.90 | 55.8 | 55.7 | 48.8 | 0/0 of 9 | 9/0 of 9 |
| Qwen3-Reranker-0.6B, task instr. | 0.90 | 58.4 | 58.9 | 50.8 | 2/0 of 9 | 9/0 of 9 |
| Qwen3-8B (untuned), answer q. | 0.70 | 34.6 | 42.3 | 41.5 | 9/0 of 9 | 5/1 of 9 |
| Qwen3-8B (untuned), task q. | 0.70 | 38.9 | 45.4 | 43.6 | 9/0 of 9 | 8/1 of 9 |
| Kev-8B isolated, answer q. | 0.75 | 35.8 | 42.4 | 41.6 | 9/0 of 9 | 6/2 of 9 |
| Kev-8B isolated, task q. | 0.75 | 39.8 | 45.6 | 44.2 | 9/0 of 9 | 7/1 of 9 |
| Qwen3-Reranker-8B, web instr. | 0.95 | 59.4 | 59.6 | 49.9 | 1/0 of 9 | 9/0 of 9 |
| Qwen3-Reranker-8B, task instr. | 0.95 | 62.8 | 62.8 | 51.8 | 0/0 of 9 | 9/0 of 9 |

α curve on DL19+20 (mean nDCG@10 ×100, min-max z fusion; α = 0 is BM25, α = 1 the model alone):

| System | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 49.3 | 51.6 | 53.2 | 53.4 | 47.3 | 38.1 |
| Kev-0.6B joint | 49.3 | 49.2 | 47.3 | 38.1 | 25.4 | 19.1 |
| Kev-0.6B isolated | 49.3 | 50.7 | 50.7 | 49.9 | 44.0 | 32.9 |
| Qwen3-Reranker-0.6B | 49.3 | 52.8 | 57.3 | 62.8 | 66.5 | 66.8 |
| Qwen3-8B (untuned) | 49.3 | 55.2 | 61.8 | 66.4 | 67.0 | 65.5 |
| Kev-8B joint | 49.3 | 53.2 | 57.8 | 62.1 | 62.0 | 58.9 |
| Kev-8B isolated | 49.3 | 54.3 | 61.1 | 65.9 | 67.5 | 66.0 |
| Qwen3-Reranker-8B | 49.3 | 53.7 | 59.4 | 65.5 | 69.7 | 70.0 |

## (c) Ranking agreement

Mean per-query Kendall τ over the 100 candidates, extrapolated RBO (p = 0.9, ~86% of its weight on the top 10) and top-10 overlap, between the rankings of the paper-question configurations (Kev isolated; Qwen3-Reranker with the web instruction). Averaged per set, then over the 7 reproduction sets and the 9 extension sets (CQADupStack forums first); *RBO (8 ext)*: the 8 extension sets without CQADupStack. Two random orders of 100 passages give τ = 0, RBO ≈ 0.10 and top-10 overlap 0.10. Note: Kev is a LoRA on Qwen3-*-Base, while the paper's untuned model is the post-trained Qwen3 chat model.

| Backbone | Pair | τ (7) | RBO (7) | top-10 (7) | τ (ext) | RBO (ext) | top-10 (ext) | RBO (8 ext) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | untuned ↔ Kev iso | 0.164 | 0.204 | 0.220 | 0.136 | 0.183 | 0.192 | 0.188 |
| Qwen3-0.6B | Kev iso ↔ reranker | 0.156 | 0.217 | 0.232 | 0.152 | 0.218 | 0.227 | 0.223 |
| Qwen3-0.6B | untuned ↔ reranker | 0.133 | 0.210 | 0.233 | 0.126 | 0.181 | 0.188 | 0.188 |
| Qwen3-0.6B | untuned ↔ BM25 | 0.051 | 0.159 | 0.171 | 0.057 | 0.149 | 0.153 | 0.154 |
| Qwen3-0.6B | Kev iso ↔ BM25 | 0.061 | 0.169 | 0.183 | 0.056 | 0.164 | 0.163 | 0.168 |
| Qwen3-0.6B | reranker ↔ BM25 | 0.272 | 0.383 | 0.408 | 0.265 | 0.418 | 0.423 | 0.424 |
| Qwen3-8B | untuned ↔ Kev iso | 0.476 | 0.516 | 0.546 | 0.429 | 0.488 | 0.517 | 0.515 |
| Qwen3-8B | Kev iso ↔ reranker | 0.388 | 0.462 | 0.499 | 0.358 | 0.426 | 0.452 | 0.442 |
| Qwen3-8B | untuned ↔ reranker | 0.424 | 0.450 | 0.487 | 0.416 | 0.435 | 0.462 | 0.452 |
| Qwen3-8B | untuned ↔ BM25 | 0.177 | 0.284 | 0.297 | 0.178 | 0.290 | 0.299 | 0.303 |
| Qwen3-8B | Kev iso ↔ BM25 | 0.164 | 0.286 | 0.304 | 0.156 | 0.275 | 0.281 | 0.285 |
| Qwen3-8B | reranker ↔ BM25 | 0.273 | 0.385 | 0.414 | 0.274 | 0.412 | 0.418 | 0.417 |

RBO (p = 0.9) per reproduction set:

| Backbone | Pair | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | untuned ↔ Kev iso | 0.185 | 0.200 | 0.171 | 0.308 | 0.127 | 0.243 | 0.191 |
| Qwen3-0.6B | Kev iso ↔ reranker | 0.195 | 0.222 | 0.198 | 0.297 | 0.171 | 0.210 | 0.229 |
| Qwen3-0.6B | untuned ↔ reranker | 0.257 | 0.234 | 0.150 | 0.271 | 0.152 | 0.222 | 0.183 |
| Qwen3-8B | untuned ↔ Kev iso | 0.523 | 0.574 | 0.529 | 0.604 | 0.541 | 0.344 | 0.496 |
| Qwen3-8B | Kev iso ↔ reranker | 0.458 | 0.475 | 0.431 | 0.564 | 0.513 | 0.365 | 0.425 |
| Qwen3-8B | untuned ↔ reranker | 0.439 | 0.476 | 0.390 | 0.550 | 0.571 | 0.332 | 0.391 |

## (d) Cost and quality

Per system on the 7 reproduction sets: GPU-seconds and GPU-board energy (NVML) per query on one H100, summed over the 8 shard manifests of each set (rerank loop only, model loading excluded), averaged over the 7 sets like nDCG@10. *frontier*: no other system is both cheaper and better.

| System | GPU-s / query | kJ / query | GPU-h, 7 sets | nDCG@10 (7) | frontier |
|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.50 | 0.24 | 0.15 | 26.9 | yes |
| Kev-0.6B joint ≈ | 11.91 | 4.14 | 3.55 | 15.1 |  |
| Kev-0.6B isolated | 1.61 | 0.40 | 0.50 | 27.3 |  |
| Qwen3-Reranker-0.6B | 0.64 | 0.34 | 0.19 | 58.7 | yes |
| Qwen3-8B (untuned) | 2.18 | 1.47 | 0.66 | 53.1 |  |
| Kev-8B joint ≈ | 29.56 | 15.77 | 8.58 | 36.8 |  |
| Kev-8B isolated | 12.56 | 8.34 | 3.64 | 54.3 |  |
| Qwen3-Reranker-8B | 2.37 | 1.60 | 0.72 | 61.5 | yes |
| Qwen3-0.6B, S1Rank q. | 0.51 | 0.25 | 0.15 | 24.8 |  |
| Kev-0.6B isolated, S1Rank q. | 1.63 | 0.42 | 0.50 | 26.9 |  |
| Qwen3-8B, S1Rank q. | 2.26 | 1.53 | 0.68 | 54.8 |  |
| Kev-8B isolated, S1Rank q. | 12.99 | 8.67 | 3.78 | 55.7 |  |

BM25 (CPU, no GPU) = 47.7. For scale, the paper's Jev joint costs $1.11 per 1,000 queries through the API (its Table 2; not comparable in units).

![cost frontier](results/figures/fig4_cost_frontier.png)


## (e) Query-bootstrap 95% CIs on the extension averages

Stratified bootstrap (10,000 resamples): queries are resampled within each sampled set and each CQADupStack forum (500 / 100 queries), the 9-set average is recomputed (forums averaged first); percentile intervals, nDCG@10 ×100. Gaps are paired (same resamples).

| System | 9-set avg | 95% CI | ± half-width |
|---|---|---|---|
| BM25 | 39.7 | [38.8, 40.6] | ±0.9 |
| Qwen3-0.6B, answer q. | 12.3 | [11.7, 12.9] | ±0.6 |
| Qwen3-0.6B, task q. | 11.9 | [11.3, 12.5] | ±0.6 |
| Kev-0.6B isolated, answer q. | 17.5 | [16.8, 18.2] | ±0.7 |
| Kev-0.6B isolated, task q. | 18.4 | [17.8, 19.1] | ±0.7 |
| Qwen3-Reranker-0.6B, web instr. | 55.8 | [54.9, 56.7] | ±0.9 |
| Qwen3-Reranker-0.6B, task instr. | 58.4 | [57.5, 59.3] | ±0.9 |
| Qwen3-8B, answer q. | 34.6 | [33.7, 35.5] | ±0.9 |
| Qwen3-8B, task q. | 38.9 | [38.0, 39.9] | ±0.9 |
| Kev-8B isolated, answer q. | 35.8 | [34.9, 36.7] | ±0.9 |
| Kev-8B isolated, task q. | 39.8 | [38.9, 40.8] | ±0.9 |
| Qwen3-Reranker-8B, web instr. | 59.4 | [58.5, 60.3] | ±0.9 |
| Qwen3-Reranker-8B, task instr. | 62.8 | [61.9, 63.7] | ±0.9 |

| Gap | Δ 9-set avg | 95% CI | ± half-width |
|---|---|---|---|
| Qwen3-Reranker-0.6B − Kev-0.6B isolated (paper q./web instr.) | +38.3 | [+37.4, +39.2] | ±0.9 |
| Kev-0.6B isolated − Qwen3-0.6B (paper q.) | +5.2 | [+4.4, +5.9] | ±0.7 |
| Qwen3-0.6B: task − answer q. | -0.4 | [-0.9, +0.1] | ±0.5 |
| Kev-0.6B isolated: task − answer q. | +0.9 | [+0.5, +1.4] | ±0.4 |
| Qwen3-Reranker-0.6B: task − web instr. | +2.6 | [+2.2, +3.0] | ±0.4 |
| Qwen3-Reranker-8B − Kev-8B isolated (paper q./web instr.) | +23.6 | [+22.7, +24.4] | ±0.8 |
| Kev-8B isolated − Qwen3-8B (paper q.) | +1.2 | [+0.5, +1.9] | ±0.7 |
| Qwen3-8B: task − answer q. | +4.3 | [+3.8, +4.8] | ±0.5 |
| Kev-8B isolated: task − answer q. | +4.0 | [+3.5, +4.5] | ±0.5 |
| Qwen3-Reranker-8B: task − web instr. | +3.4 | [+3.0, +3.8] | ±0.4 |

Per-set 95% CI half-widths (±, nDCG@10 ×100; CQADup = forum average):

| System | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 3.2 | 2.6 | 2.7 | 3.1 | 2.8 | 1.9 | 3.4 | 2.2 | 2.2 |
| Qwen3-0.6B, answer q. | 2.3 | 2.3 | 1.4 | 1.5 | 3.2 | 0.8 | 1.5 | 0.5 | 0.8 |
| Qwen3-0.6B, task q. | 2.3 | 2.3 | 1.4 | 1.7 | 2.9 | 0.9 | 1.6 | 1.1 | 0.9 |
| Kev-0.6B isolated, answer q. | 2.7 | 2.4 | 1.6 | 0.4 | 3.2 | 1.2 | 2.4 | 1.4 | 1.3 |
| Kev-0.6B isolated, task q. | 2.7 | 2.4 | 1.6 | 1.4 | 3.1 | 1.0 | 2.3 | 1.0 | 1.4 |
| Qwen3-Reranker-0.6B, web instr. | 3.5 | 2.2 | 3.1 | 2.9 | 2.1 | 2.1 | 2.4 | 2.7 | 2.3 |
| Qwen3-Reranker-0.6B, task instr. | 3.5 | 2.1 | 3.2 | 2.7 | 2.2 | 2.1 | 2.2 | 2.9 | 2.3 |
| Qwen3-8B, answer q. | 3.5 | 2.8 | 2.8 | 2.0 | 2.9 | 1.9 | 3.7 | 2.0 | 1.6 |
| Qwen3-8B, task q. | 3.5 | 2.8 | 2.8 | 3.2 | 2.4 | 1.9 | 3.7 | 2.0 | 1.9 |
| Kev-8B isolated, answer q. | 3.6 | 2.9 | 2.9 | 2.1 | 2.5 | 1.9 | 3.7 | 1.9 | 1.9 |
| Kev-8B isolated, task q. | 3.6 | 2.9 | 2.9 | 3.2 | 2.3 | 2.0 | 3.7 | 2.0 | 2.2 |
| Qwen3-Reranker-8B, web instr. | 3.7 | 2.2 | 3.2 | 2.8 | 2.2 | 2.2 | 2.3 | 2.9 | 2.2 |
| Qwen3-Reranker-8B, task instr. | 3.6 | 2.1 | 3.3 | 2.6 | 1.9 | 2.3 | 2.2 | 2.9 | 2.4 |

## Findings

- **Depth.** On the 7 reproduction sets, 5 of 8 systems peak before k=100: Qwen3-0.6B 42.9 at k=10 vs 26.9 at k=100 (7/7 sets peak below 100); Kev-0.6B joint 40.9 at k=10 vs 15.1 at k=100 (7/7 sets peak below 100); Kev-0.6B iso 43.4 at k=10 vs 27.3 at k=100 (7/7 sets peak below 100); Qwen3-8B 53.6 at k=30 vs 53.1 at k=100 (4/7 sets peak below 100); Kev-8B joint 44.5 at k=10 vs 36.8 at k=100 (7/7 sets peak below 100). Of these, only Qwen3-8B beats BM25 (47.7) at any depth. Peaking at k=100: QR-0.6B 50.7 → 58.7 from k=10 to 100; Kev-8B iso 50.3 → 54.3 from k=10 to 100; QR-8B 51.7 → 61.5 from k=10 to 100. Extension (13 finished rows): 9 peak before k=100, all of them untuned or Kev rows; e.g. Qwen3-8B, answer q. 38.1 at k=10 vs 34.6; Qwen3-8B, task q. 40.9 at k=20 vs 38.9; Kev-8B isolated, answer q. 38.8 at k=10 vs 35.8; Kev-8B isolated, task q. 41.8 at k=20 vs 39.8. Every Qwen3-Reranker row peaks at k=100.
- **Fusion, decision models.** On BEIR-5, fusion does not lift the 0.6B models more than 0.5 points above BM25: α* = 0.45/0.40/0.15 (Qwen3-0.6B/Kev-0.6B iso/Kev-0.6B joint), BEIR-5 fused 47.0/47.3/47.2 vs BM25 47.1 (DL19+20, in-sample: 53.7/50.7/49.4 vs 49.3), extension 39.0/39.5 vs 39.7. At 8B it helps Kev: Kev-8B iso 49.7 → 53.4 on BEIR-5 (α* = 0.75; significantly better than alone on 4/5 sets), Kev-8B joint 28.0 → 37.1 (still below BM25, significantly on 3/5); it helps the untuned Qwen3-8B too (48.1 → 53.2, α* = 0.70), so after fusion Kev-8B iso − untuned Qwen3-8B is +0.2 points on BEIR-5 (alone: +1.5); fused Kev-8B iso stays 4.7 points below Qwen3-Reranker-8B alone (58.1).
- **Fusion, rerankers and RRF.** The DL-tuned weight is α* = 0.90 (QR-0.6B) and 0.95 (QR-8B), so interpolation moves BEIR-5 by +0.6/+0.4 and the extension by -0.1/+0.2; RRF hurts them (QR-8B 58.1 → 54.9 on BEIR-5, 59.4 → 49.9 on the extension). For the untuned Qwen3-8B, interpolation and RRF both help: BEIR-5 48.1 → 53.2 fused / 52.0 RRF, extension 34.6 → 42.3 / 41.5. Interpolating the raw P(yes) instead of its min-max log-odds fails where P saturates: α*_P = 1.00 / 0.10 (Qwen3-8B / Qwen3-0.6B) and BEIR-5 48.2 / 47.1, i.e. the model alone or BM25 (48.1 / 47.1).
- **Agreement.** At 8B, Kev isolated ranks more like its untuned sibling than like Qwen3-Reranker-8B: RBO 0.516 vs 0.462 (τ 0.476 vs 0.388) on the 7 sets, closer to the untuned model on 6/7 (not on Touché); untuned ↔ reranker 0.450; extension without CQADupStack 0.515 vs 0.442. At 0.6B the three rank almost independently (RBO 0.204–0.217; random ≈ 0.10), Kev-0.6B no closer to its untuned sibling (0.204) than to the reranker (0.217).
- **Cost (H100, per query).** Frontier: Qwen3-0.6B, QR-0.6B, QR-8B. QR-0.6B needs 0.64 GPU-s and 0.34 kJ for 58.7, QR-8B 2.37 GPU-s and 1.60 kJ for 61.5; Kev-8B iso 12.56 GPU-s and 8.34 kJ (5.3× / 5.2× QR-8B) for 54.3, Kev-8B joint 29.56 GPU-s for 36.8. Untuned Qwen3-8B has the same size and fp32 weights and needs 2.18 GPU-s, so Kev's 5.8× comes from its inference path as run (kev package, LoRA), not model size.
- **Extension CIs.** The 9-set averages have 95% half-widths of ±0.6 to ±0.9 points (single sets up to ±3.7). Gaps: Qwen3-Reranker-0.6B − Kev-0.6B isolated (paper q./web instr.) +38.3 [+37.4, +39.2]; Kev-0.6B isolated − Qwen3-0.6B (paper q.) +5.2 [+4.4, +5.9]; Qwen3-0.6B: task − answer q. -0.4 [-0.9, +0.1]; Kev-0.6B isolated: task − answer q. +0.9 [+0.5, +1.4]; Qwen3-Reranker-0.6B: task − web instr. +2.6 [+2.2, +3.0]; Qwen3-Reranker-8B − Kev-8B isolated (paper q./web instr.) +23.6 [+22.7, +24.4]; Kev-8B isolated − Qwen3-8B (paper q.) +1.2 [+0.5, +1.9]; Qwen3-8B: task − answer q. +4.3 [+3.8, +4.8]; Kev-8B isolated: task − answer q. +4.0 [+3.5, +4.5]; Qwen3-Reranker-8B: task − web instr. +3.4 [+3.0, +3.8]. Only Qwen3-0.6B: task − answer q. includes 0.
