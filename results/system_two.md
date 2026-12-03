# System One vs System Two: does thinking help untuned Qwen3-8B rerank?

Untuned Qwen3-8B (`b968826`), the paper's "answer" question, BM25 top-100 on TREC DL19 (43 queries, 4,300 pairs) and
DL20 (54 queries, 5,400 pairs). **off** = chat template with `enable_thinking=False`, P(yes) read at the first answer
token (the paper's setting). **think@B** = `enable_thinking=True`, greedy thinking (temperature 0) stopped at
`</think>`, cut at B tokens and force-closed if still open, then the same P(yes) readout after `</think>\n\n`.
Readout here: the paper's own code (fp32 + TF32, `cdm` PromptedJudge) on both conditions. Ranking by P(yes) (its
log-odds, so P ≈ 1 does not saturate in float64), ties broken by BM25 rank. ECE/Brier on judged pairs, relevant =
grade ≥ 2. p = paired t-test on per-query nDCG@10 against **off** (paired bootstrap agrees to ±0.02).

| Collection | Condition | nDCG@10 | Δ vs off | p | W/L queries | ECE | Brier | acc. on judged | think tokens (mean) | hit budget |
|---|---|---|---|---|---|---|---|---|---|---|
| DL19 | off, paper code (README) | 67.3 | | | | 0.229 | 0.232 | | 0 | |
| DL19 | **off** (this pipeline) | **67.2** | | | | **0.229** | **0.232** | 75.6% | 0 | |
| DL19 | think@128 | 62.6 | -4.6 | 0.006 | 14/26 | 0.202 | 0.207 | 78.3% | 124 | 81.2% |
| DL19 | think@256 | 64.6 | -2.7 | 0.152 | 15/25 | 0.207 | 0.206 | 78.7% | 174 | 11.5% |
| DL19 | **think@512** | **64.8** | **-2.4** | **0.178** | 16/24 | **0.208** | **0.208** | 79.0% | 183 | 0.9% |
| DL19 | think@2048 | 64.9 | -2.3 | 0.200 | 16/24 | 0.208 | 0.207 | 79.0% | 186 | 0.07% |
| DL20 | off, paper code (README) | 63.7 | | | | 0.222 | 0.222 | | 0 | |
| DL20 | **off** (this pipeline) | **63.7** | | | | **0.222** | **0.222** | 76.3% | 0 | |
| DL20 | think@128 | 62.5 | -1.2 | 0.498 | 26/26 | 0.203 | 0.207 | 78.0% | 123 | 76.7% |
| DL20 | think@256 | 62.8 | -0.9 | 0.543 | 24/28 | 0.208 | 0.210 | 78.5% | 167 | 9.0% |
| DL20 | **think@512** | **63.0** | **-0.7** | **0.656** | 25/27 | **0.216** | **0.215** | 78.2% | 175 | 0.8% |
| DL20 | think@2048 | 63.0 | -0.7 | 0.658 | 25/27 | 0.218 | 0.217 | 78.1% | 176 | 0.02% |

Same comparison with the vLLM bf16 readout (one engine for generation and readout): DL19 off 67.4 → think@512 64.7
(-2.7, p = 0.159), ECE 0.230 → 0.208; DL20 off 63.4 → think@512 63.2 (-0.2, p = 0.917), ECE 0.224 → 0.215.

- **Thinking does not improve reranking; it slightly calibrates.** At the suggested 512-token budget nDCG@10 drops by
  2.4 points on DL19 and 0.7 on DL20, neither significant (p = 0.18 / 0.66; 16 wins vs 24 losses and 25 vs 27). Only
  the 128-token budget is significantly worse (DL19 -4.6, p = 0.006), and it cuts off 81% / 77% of thoughts before they close. ECE
  improves 0.229 → 0.208 (DL19) and 0.222 → 0.216 (DL20), Brier 0.232 → 0.208 and 0.222 → 0.215, and decision accuracy
  on judged pairs rises from 75.6% to 79.0% and 76.3% to 78.2%. Calibration stays poor: after thinking, 98.1% / 98.4%
  of all pairs get P(yes) < 0.01 or > 0.99, against 90.0% / 89.2% without.
- **Why accuracy improves but ranking does not (post-hoc diagnostic, no test).** Thinking flips 11.4% / 11.7% of
  yes/no decisions, mostly to "no" (yes → no 344 vs no → yes 148 on DL19, 399 vs 234 on
  DL20; P(yes) > 0.5 on judged pairs: 44.5% → 40.9% on DL19, base rate 37.5%; 35.9% → 33.3% on DL20, base rate 21.4%). Ranked by the binary decision alone (BM25 order within), thinking is the better
  judge: 63.3 vs 62.1 (DL19) and 62.2 vs 60.7 (DL20). But its post-thinking confidence orders the passages worse than
  the System One log-odds: using think@512's decision with the thinking-off log-odds inside each group gives 67.4 /
  65.7. Thinking sharpens the decision, but the near-0/1 score it leaves carries less ranking information.
- **Thinking is short, so the budget hardly matters above 256.** Mean thinking length is 186 tokens on DL19 and 176
  on DL20 (median 169 / 161, p99 504 / 479). 0.9% / 0.8% of pairs hit the 512-token budget and 3 + 1 pairs never
  closed `</think>` within 2048 tokens (they loop: three on the DL19 hydrogen-temperature query, one on DL20's
  Mississippi income tax query).
- **Sanity check: the pipeline reproduces the thinking-off baseline.** The fp32 readout of **off** matches the paper
  code's run pair by pair (mean |Δ log-odds| 0.010 / 0.011, max 0.09 / 0.11, Pearson ≥ 0.9999995; nDCG@10 -0.08 /
  +0.02 points; batch composition only). The vLLM bf16 readout is further off (mean |Δ log-odds| 0.24 / 0.25, max
  2.7 / 1.9, 99.8% / 99.5% same decision, nDCG@10 +0.1 / -0.3), and bf16 logits tie 4.9% / 2.2% of the passages within
  a query (0% in fp32). That is why the fp32 readout is the headline; both readouts give the same conclusion.
- **Cost and caveats.** Generating the thinking took 167 GPU-s on H100s for all 9,700 pairs (vLLM 0.19.1, bf16,
  8 × 1 GPU; about 76 s DL19 / 91 s DL20, split by generated tokens, 0.8M / 0.95M), against a single prefill for
  thinking-off. Readout of all six conditions (28,107 distinct sequences): 232 GPU-s in vLLM, 408 GPU-s in fp32. Model
  loading and setup added 916 GPU-s (vLLM) and 1,246 GPU-s (fp32), mostly Lustre reads. Caveats: the thinking is
  bf16 greedy and batch-nondeterministic;
  think@B for B < 2048 is the first B tokens of the 2048-token generation (what greedy decoding with max_tokens = B
  gives), force-closed with `\n</think>\n\n`; the answer is the P(yes) readout after `</think>`, not a parsed text
  answer; there is one prompt, one model and 43 / 54 queries, so a 2-point effect is not detectable.

Code: `repro/system_two.py` and `repro/system_two.sbatch` (jobs 23410313: vLLM generation and readout; 23410499: fp32
readout and eval). Outputs (not in git): `cs291a_work/system_two/`, with `gen_shard*.jsonl.gz` (thinking text and
ids), `scores_shard*.jsonl` (vLLM), `scores_hf_shard*.jsonl` (fp32), `summary.json`, `perquery_ndcg10.csv` and
`tables.md` (both readouts, all budgets).
