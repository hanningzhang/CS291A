# Draft content for slides 17–18 (and optional backup slides)

All numbers are nDCG@10 ×100 on the BM25 top-100 unless noted, taken from `results/*.md`. Figures are in
`results/figures/`. Replace the plan slides 17–18 with "what we did and found".

---

## Slide 17 · Reproducing "System One Models Are Not Better Rerankers"

**Setup.** The authors' own code (`KanishkaGD/decision-rerank`, commit c1d5442), unchanged settings, on 8×H100 nodes.
- BM25 top-100 from Pyserini: exact match with the paper on all 10 collections (TREC DL 2019–2023 and TREC-COVID,
  NFCorpus, SciFact, Touché, DBPedia).
- Every backbone of the paper's Table 1: Qwen3-0.6B/8B, Qwen3.5-0.8B/4B/9B and Qwen3.8-27B. Each is run as the
  untuned model, as a decision fine-tune (Kev joint and isolated, Clef-Flash), and as a reranker fine-tune
  (Qwen3-Reranker, Prism).
- Both questions of the paper ("answer" and S1Rank's).

**Result: the paper reproduces almost exactly.**
- 330 of 330 per-collection cells have the paper's value inside our 95% bootstrap CI. Most are within 0.2 nDCG@10.
- 188 of the paper's 190 released paired t-test decisions agree with ours (Holm over 10 collections). The two
  borderline ones are 27B bf16 tests.
- Calibration (ECE, Brier) and the fixed-cutoff and count statistics (RQ2) match to 3 decimals.
- The conclusion holds:
  - Reranker fine-tune ≫ decision fine-tune ≈ untuned. For example, the 10-collection average at 0.6B is
    Qwen3-Reranker 56.1 vs Kev 27.3 vs untuned 26.6; at 8B it is 59.4 / 51.7 / 51.1.
  - Joint mode hurts small Kevs (Kev-0.6B: 15.1 vs 27.3 isolated).
  - At 27B, Kev-27B joint (60.1) beats its untuned base (56.5), the paper's one exception; Clef (54.8) does not.

**Not reproduced:** Jev, because we had no TypeSafe API key. All of Jev would cost about $4.

Figure: `fig1_ours_vs_paper.png` (every cell on the diagonal) or `fig5_backbones.png` (Table 1 across five backbones,
ours vs the paper's ticks).

---

## Slide 18 · Extending to the rest of MTEB-R (BEIR)

**Setup.**
- 9 more BEIR / MTEB(eng, v1) sets: NQ, HotpotQA, FiQA, ArguAna, Quora, SCIDOCS, FEVER, Climate-FEVER and
  CQADupStack (12 forums).
- Seeded samples: 500 queries per set, 100 per forum. BM25 on the full sets equals Pyserini 2CR; the samples are within
  1–3 points of it.
- Every model is asked the paper's question and a task-specific one written before any run:
  - counter-argument for ArguAna;
  - duplicate question for Quora and CQADupStack;
  - evidence for FEVER and Climate-FEVER;
  - citation for SCIDOCS.

**Results.**
- **The paper's ordering holds on new data.** 9-set averages:

  | | Untuned | Kev isolated | Reranker FT | BM25 |
  |---|---|---|---|---|
  | Qwen3-0.6B | 12.3 | 17.5 | 55.8 | 39.7 |
  | Qwen3-8B | 34.6 | 35.8 | 59.4 | 39.7 |
  | Qwen3.5-0.8B | 23.3 | 21.7 | 49.0 (Prism) | 39.7 |

  The reranker beats Kev on 9 of 9 sets. Even untuned Qwen3.8-27B (46.8) stays below the 0.6B reranker.
- **Wording matters a lot outside "answer the query" tasks.** The task question lifts untuned Qwen3-8B from 34.6 to
  38.9 (ArguAna 15.0 → 36.4, Quora 68.7 → 83.9). MTEB instructions lift Qwen3-Reranker by +2.6 (0.6B) and +3.4 (8B).

Figures: `fig2_triplets.png` and `fig3_task_questions.png`.

---

## Backup slides (beyond the plan)

- **Does scale close the gap?** (`fig6_scale.png`) Untuned Qwen3 from 0.6B to 32B plateaus at 50–54. Even 32B (51.7)
  and the 30B-A3B MoE (53.6) stay below the 0.6B reranker (56.1). The Base 8B model with a completion prompt reaches
  44.1. bf16 gives the same result as fp32.
- **Calibration follows the grade the question names** (`results/ladder.md`, `results/rq2.md`).
  - For Kev-8B isolated, ECE at grade ≥ 2 (TREC DL 2019–2023) falls as the question gets stricter: related 0.36,
    S1Rank 0.28, answer 0.15, exact 0.09.
  - The S1Rank question's calibration "penalty" disappears when it is scored at grade ≥ 1.
  - nDCG@10 barely changes with the wording.
- **Why joint mode collapses** (`results/joint_anatomy.md`).
  - Kev-8B: the loss grows with state length, −4.4 nDCG per doubling of tokens.
  - Kev-0.6B: a bias towards documents late in the state. Reversing the candidate order lifts joint DL19 from 23.1 to
    41.9.
  - Windows of 2–5 documents per state are as good as isolated or better (Kev-0.6B DL19: 40.1 vs 35.3 isolated).
- **Graded 0–3 instead of yes/no** (`results/graded.md`).
  - Kev's native Score question: +2.8 nDCG for Kev-0.6B, with ECE dropping from 0.50 to 0.15.
  - Untuned Qwen3-8B: +2.0 nDCG, but worse calibrated.
- **System One vs System Two** (`results/system_two.md`). Letting untuned Qwen3-8B think before answering does not help
  ranking (DL19 67.3 → 64.9, DL20 63.7 → 63.0, not significant). It is slightly more accurate as a yes/no classifier, but
  its probabilities saturate at 0 or 1.
- **Cheap fixes** (`results/extra_analyses.md`).
  - Reranking only the BM25 top-10 helps weak judges: untuned Qwen3-0.6B goes from 26.9 to 42.9 on the 7 sets.
  - Fusing with BM25 helps Kev-8B (+3.7 on the BEIR sets) but not the rerankers.
  - Cost: Kev-8B isolated takes 12.6 GPU-s per query on H100 (54.3 nDCG), vs 0.64 GPU-s for Qwen3-Reranker-0.6B (58.7).

**Take-away (as in the paper):** if you need a reranker, fine-tune a reranker. Decision models are useful for their
calibrated probabilities, but only when the question names the relevance grade you care about.
