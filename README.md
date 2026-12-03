# CS291A · System One decision models for search

Course project by Haonan Ge, Chengxuan Qian, Hanning Zhang. Slides: `System One Decision Models for Search (1).pdf`.
This README is the record of the experiments on slides 17–18 (run on 2026-12-03; final). Start with **Key findings**;
draft slide text is in `notes/slides_17_18.md`, a fact-check of the deck in `notes/slide_fact_check.md`.

## 1. Background

A **System One decision model** answers a question about an input with a probability over a fixed set of answers
(yes/no, a grade, a choice) in one forward pass, with no generated text. Jev (TypeSafe AI, released 15 Sep 2026) is the
first commercial one; Kev (`jaredpalmer/kev-*`, Apache-2.0) is an open, Jev-like family: LoRA fine-tunes of Qwen -Base models
(0.6B–9B) and a full fine-tune of the post-trained Qwen3.8-27B (Kev-27B).

**Paper we reproduce:** Dinzinger, Ghosh Dastidar & Granitzer, *System One Models Are Not Better Rerankers*,
arXiv:2610.32318 (v1, 23 Oct 2026; code: https://github.com/KanishkaGD/decision-rerank, MIT).
For each Qwen backbone it compares three variants on the BM25 top-100: the **untuned** model asked zero-shot, its
**decision fine-tune** (Kev, joint and isolated mode), and its **reranker fine-tune** (Qwen3-Reranker). Claim: decision
fine-tuning never makes the better reranker. From 0.6B to 9B the reranker fine-tune wins by 5–29 nDCG@10 points, and
up to 9B decision tuning adds nothing over asking the untuned model. Closed Jev (joint, 59.1 avg) ranks about as well as
8–9B reranker fine-tunes. Summary: "If you need a reranker, fine-tune a reranker."

## 2. Plan (slides 17–18)

1. **Reproduce** the paper. Planned on slide 17: TREC DL 2019, DL 2020 and five BEIR sets (TREC-COVID, NFCorpus,
   SciFact, Touché-2020, DBPedia) for BM25, untuned Qwen3-0.6B / 8B, Kev-0.6B / 8B (joint + isolated), Qwen3-Reranker-0.6B
   / 8B and Jev. Done in the end: **all 10 collections** (+ TREC DL 2021–2023 on MS MARCO v2) and **all backbones of
   the paper's Table 1** except the authors' own unreleased fine-tunes: Qwen3-0.6B / 8B, Qwen3.5-0.8B / 4B / 9B (untuned,
   Kev, Clef-Flash, Prism) and Qwen3.8-27B (untuned, Kev-27B, Clef; its reranker fine-tune is the authors' unreleased one), the
   S1Rank-question ablation (Table 4) for every backbone, the calibration statistics including post-hoc temperature /
   Platt scaling (Table 3, RQ2) and the context rerankers bge-reranker-v2-m3 and monoT5-3B (Table 2). Not possible: Jev
   (no TypeSafe API key).
2. **Compare** with the paper's released numbers (`results/results.csv` of the authors' repo: one row per system ×
   collection, full precision). The paper's footnote promises per-passage outputs, but the public repo only has these
   aggregates, so we compare per collection, not per query.
3. **Extend** (slide 18) the pipeline to the other MTEB-R / BEIR sets: NQ, HotpotQA, FiQA-2018, ArguAna, Quora, SCIDOCS, FEVER,
   Climate-FEVER, CQADupStack (12 forums). The Qwen3-0.6B/8B systems are asked both the paper's generic question and a
   task-specific one (ArguAna: counter-argument; Quora, CQADupStack: duplicate question; FEVER, Climate-FEVER: evidence; SCIDOCS:
   citation).
4. **Further experiments** beyond the slides (section 5): task wording on the paper's own sets, a question-strictness
   ladder for calibration, a scale curve of untuned judges (0.6B–32B), graded 0–3 relevance instead of yes/no, the
   mechanism of Kev's joint-mode collapse (window sweep, reversed order), the paper's RQ2 cutoff/count statistics,
   rerank depth, BM25 fusion, cross-system agreement and cost, and System One vs System Two (thinking) for Qwen3-8B.

Terminology: the slides' "MTEB-R" means the BEIR / MTEB(eng, v1) retrieval sets (15 datasets). The Qwen3 report
uses "MTEB-R" for MTEB(eng, v2) retrieval, which has no NFCorpus, SciFact or DBPedia. MTEB's MS MARCO task is the dev
split, which DL19/20 do not cover (they only share the corpus). A fact-check of every number on the slides is in
`notes/slide_fact_check.md`.

## 3. Settings

### Reproduction (identical to the authors' code, run unchanged)

| Item | Setting |
|---|---|
| Code | authors' `cdm` package at commit `c1d5442` + our patch `repro/decision-rerank.patch` (adds sharding, datasets, questions; does not change any paper setting) |
| First stage | Pyserini 2.4.0 BM25, k1 = 0.9, b = 0.4, top-100; `msmarco-v1-passage` (DL19/20) and `beir-v1.0.0-<id>.flat` indexes; only judged queries |
| Passage text | MS MARCO v1 (DL19/20): `contents`; MS MARCO v2 (DL21–23): `passage`; BEIR: `title\ntext` |
| Question (untuned + decision models) | "Does document {doc} answer the query?" (paper); S1Rank's "Is document {doc} relevant to the query? Relevant means it answers the query or contains information that directly addresses it." as the ablation |
| Untuned Qwen3-0.6B / 8B | `Qwen/Qwen3-0.6B@c1899de`, `Qwen/Qwen3-8B@b968826`; chat template, thinking off; user turn `Query: {query}\nDocument: {doc}\n\nDoes the document answer the query? Answer with only "yes" or "no".`; P(yes) = softmax of logsumexp over the single-token variants yes/Yes/␣yes/␣Yes vs the same for no at the first answer position; max 1024 tokens; fp32 + TF32 |
| Qwen3-Reranker-0.6B / 8B | `@e61197e`, `@77d193c`; model-card prompt with "Given a web search query, retrieve relevant passages that answer the query" for every collection; sigmoid(logit yes − logit no); max 1024 tokens; fp32 + TF32 |
| Kev-0.6B / 8B | `jaredpalmer/kev-0.6b@dece6db`, `kev-8b@c80773d` (LoRA on Qwen3-0.6B/8B-Base), `kev` package @5e42a7a, fp32; S1Rank state `{"query", "documents": {D1..Dn}}`, one yes/no (Noul) question per document; joint = all 100 in one state (split in halves if too long), isolated = one per request; ties broken by BM25 rank |
| Qwen3.5 / Qwen3.8 rows | untuned `Qwen/Qwen3.5-0.8B@2fc0636`, `-4B@851bf6e`, `-9B@c202236`, `Qwen/Qwen3.8-27B@1d4bf0f` (bf16); Kev `kev-0.8b@bf75a6a`, `kev-4b@6cfce5c`, `kev-9b@db029f0` (LoRA on Qwen3.5-*-Base), `kev-27b@af0e6d5` (bf16); Clef-Flash `Cloudflare/clef-flash@17f0b0a` (bf16, joint-schema head); Prism `infgrad/Prism-Qwen3.5-Reranker-0.8B@c607297`, `-4B@bfa8c64`, `-9B@1c40be9`; Clef (27B) `Cloudflare/clef@2f3de3d` (bf16, max length 16384) |
| Table 2 context / Table 3 post-hoc | `BAAI/bge-reranker-v2-m3@953dc6f` (the authors' registry leaves it unpinned), `castorini/monot5-3b-msmarco-10k@bc0c419` + `google-t5/t5-base@a9723ea` tokenizer; post-hoc temperature / Platt scaling fitted on the BM25 top-100 of the first 1,000 MS MARCO dev queries (`cdm posthoc`) |
| TREC DL 2021–2023 | the tracks' official top-100 files (= Pyserini BM25 top-100) with passage texts from the `msmarco-v2-passage` index (39 GB) |
| Jev | `jev-1.13.0` via TypeSafe API, same request format; $0.042 per 1M input tokens (output free) |
| Metric | nDCG@10 with `ir_measures` 0.4.3 (graded qrels), queries with no BM25 hit count as 0 |

### Our environment (differences from the authors')

| Item | Ours | Authors |
|---|---|---|
| GPU | NVIDIA H100 80GB (8 per node, each dataset split into 8 query shards, merged before evaluation) | L40/L40S, A100, H200 |
| torch | 2.14.1+cu126 (driver 535 has no CUDA 13) | 2.14.1 (CUDA 13) |
| Python packages | transformers 5.19.0, Pyserini 2.4.0, ir_measures 0.4.3, peft 0.21.2 (their frozen versions) | same |
| Java | Temurin 21.0.8 runtime (`jdk4py` 21.0.8.2 wheel); it lacks `jdk.incubator.vector`, so the installed Pyserini 2.4.0 is patched in place to request that module only when it exists (`repro/pyserini_jvm.patch`; BM25 scores are unaffected, they equal 2CR) | OpenJDK 21 |
| Kev / Clef loading | local snapshot directory of the HF cache (compute nodes are offline) | Hub id |
| System Two (5.8) | vLLM 0.19.1 container (bf16 generation), P(yes) read with the authors' fp32 code | – |
| Qwen3.5 kernels | `flash-linear-attention` 0.5.2 (side-installed); `causal-conv1d` not built, so transformers uses its exact PyTorch fallback for the short convolutions. The authors' experiment log (repo branch `dev-michael`) reports that adding the kernel moved no result by more than 0.6 points; our Qwen3.5 rows are within ±0.1 Avg10 of the paper | both kernels |

### Extension

| Item | Setting |
|---|---|
| Datasets | BEIR test splits of NQ, HotpotQA, FiQA-2018, ArguAna, Quora, SCIDOCS, FEVER, Climate-FEVER and the 12 CQADupStack forums (MTEB-R minus MS MARCO, which TREC DL already covers) |
| First stage | same BM25 (flat); ArguAna and Quora drop the query's own document (2CR `--remove-query`) |
| Queries | seeded random sample (seed 42) of 500 queries per dataset (FiQA has 648, SCIDOCS 1,000, others more), 100 per CQADupStack forum; BM25 is reported on the same sample |
| Questions | *answer*: the paper's question for every dataset. *task*: ArguAna "Is document {doc} a counterargument to the argument in the query?"; Quora, CQADupStack "Does document {doc} ask the same question as the query?"; FEVER, Climate-FEVER "Does document {doc} contain evidence that supports or refutes the claim in the query?"; SCIDOCS "Would a paper titled as the query cite document {doc}?". Written once before any run, not tuned. |
| Qwen3-Reranker | the web-search instruction (paper setting) and, as *task*, each dataset's MTEB instruction (E5-Mistral / Qwen3-Embedding wording) |
| Systems | Qwen3-0.6B/8B: untuned, Kev isolated (+ Kev-0.6B joint), Qwen3-Reranker, each with the paper's and the task question/instruction. Qwen3.5-0.8B/4B/9B (untuned, Kev isolated, Prism) and untuned Qwen3.8-27B: paper's question only. Kev-8B joint not run (too slow on 40k-token BEIR states) |

## Key findings

**Reproduction: the paper reproduces almost exactly** (all 10 collections, every released model of Table 1, from
Qwen3-0.6B to the 27B Kev and Clef, with both the paper's and S1Rank's question (Tables 1–4); only Jev was not possible, for
lack of an API key).
- **Per-collection agreement.** 490 of 490 per-collection cells (49 system/question rows × 10 collections) have the
  paper's value inside our query-bootstrap 95% CI. The 10-collection averages equal the paper's to ±0.07 for 46 of the 49 rows; the
  other three are Clef (27B) rows (isolated +0.15, isolated with S1Rank's question −0.18, joint with S1Rank's −0.11). BM25 matches Pyserini 2CR exactly.
- **Statistics.** 376 of 380 paired t-test decisions agree with the paper's released ones (Holm over 10 collections;
  max |Δt| 0.67). That is every released test whose two systems we reran: paper's question 188/190, S1Rank's question
  188/190; the other released tests involve Jev or the authors' fine-tunes. The 4 that differ are borderline
  (|t| 2.3–2.8 on both sides of the Holm threshold, 3 of them 27B bf16 models). ECE/Brier match to about 0.001, except Clef (27B) (up to 0.006). The fixed-cutoff and count statistics
  (F1@.5, regret, |S|, count MAE), checked on DL19/DL20 for the Qwen3 systems, match to about 0.01 (sections 4.3,
  5.6).
- **Tables 2 and 3 too.**
  - The context rerankers bge-reranker-v2-m3 and monoT5-3B reproduce the paper's own TREC DL runs to ±0.1.
  - Table 3's post-hoc calibration (temperature / Platt scaling fitted on 1,000 MS MARCO dev queries) matches for all 7
    rerankers. ECE native / T / P and F1@.5 native / P are equal, with one cell 0.1 off.
- **The conclusion holds: reranker fine-tune ≫ decision fine-tune ≈ untuned, up to 9B.** 10-collection averages
  (untuned / best decision fine-tune / reranker fine-tune):

  | Backbone | Untuned | Best decision fine-tune | Reranker fine-tune |
  |---|---|---|---|
  | Qwen3-0.6B | 26.6 | 27.3 (Kev isolated) | 56.1 |
  | Qwen3.5-0.8B | 33.8 | 34.2 | 57.1 (Prism) |
  | Qwen3.5-4B | 52.4 | 49.9 | 58.7 (Prism) |
  | Qwen3-8B | 51.1 | 51.7 | 59.4 |
  | Qwen3.5-9B | 53.1 | 53.8 (Clef-Flash) | 59.0 (Prism) |

  At 27B the decision fine-tune finally helps: Kev-27B joint 60.1 vs untuned Qwen3.8-27B 56.5 (the paper's one
  exception), while Clef (27B) does not (54.8 joint, 54.1 isolated). Joint mode hurts the small Kevs (Kev-0.6B 15.1 vs 27.3 isolated).

**Extension: the ordering holds on 9 more BEIR/MTEB sets (sampled queries; section 4.2).** 9-set averages with the
paper's question and instruction:

| Backbone | Untuned | Kev isolated | Reranker fine-tune | BM25 |
|---|---|---|---|---|
| Qwen3-0.6B | 12.3 | 17.5 | 55.8 (Qwen3-Reranker) | 39.7 |
| Qwen3-8B | 34.6 | 35.8 | 59.4 (Qwen3-Reranker) | 39.7 |
| Qwen3.5-0.8B | 23.3 | 21.7 | 49.0 (Prism) | 39.7 |
| Qwen3.5-4B | 36.6 | 35.5 | 48.2 (Prism) | 39.7 |
| Qwen3.5-9B | 38.9 | 32.5 | 49.3 (Prism) | 39.7 |

- The reranker fine-tune beats Kev on every new set (9/9, Holm-significant at 0.6B).
- Decision tuning again adds little or nothing over the untuned model (+1.2 at 8B; −1.6 / −1.1 / −6.4 for the Qwen3.5
  0.8B / 4B / 9B Kevs).
- Untuned and decision models up to 9B fall below BM25 on average. Even untuned Qwen3.8-27B (46.8) stays below the
  0.6B reranker (55.8).
- The paper's 27B exception carries over: Kev-27B isolated beats its untuned base on new data too (49.0 vs 46.8; better
  on 7 of 9 sets, worse on ArguAna and Quora). It is about as good as Prism-9B (49.3) and below the 0.6B reranker.
  Clef-Flash isolated (37.9) does not beat its base (38.9).
- Kev-0.6B joint collapses further on the new sets (9.1).
- Task-specific wording matters outside "does it answer the query" tasks. It lifts untuned Qwen3-8B to 38.9 and
  Kev-8B isolated to 39.8 (ArguAna 15 → 36, Quora 69–78 → 84). MTEB instructions lift Qwen3-Reranker by +2.6 at 0.6B
  and +3.4 at 8B.

**Beyond the paper (section 5).**
- **Scale.** Untuned Qwen3 plateaus at 50–54 (Avg10) from 4B to 32B. It never reaches the 0.6B reranker (56.1).
- **Calibration follows the grade the question names** (for Kev-8B isolated and untuned Qwen3-8B; not for Kev-8B joint
  or Qwen3-Reranker-8B). For Kev-8B isolated, ECE on TREC DL 2019–23 at grade ≥ 2 goes:

  | Question | related | S1Rank | answer | exact |
  |---|---|---|---|---|
  | ECE | 0.356 | 0.283 | 0.154 | 0.094 |

  nDCG barely moves across these questions. The S1Rank question's "worse calibration" disappears when it is scored at
  grade ≥ 1.
- **Joint collapse has two causes.**
  - Kev-8B loses 4.4 nDCG per doubling of the state length.
  - Kev-0.6B favours documents late in the state. Reversing the order lifts joint DL19 from 23.1 to 41.9. Windows
    of 2–5 documents beat isolated mode on DL19/DL20 but not on TREC-COVID or SciFact.
- **Graded 0–3 relevance.** Kev's native Score question improves Kev-0.6B (+2.9 nDCG, ECE 0.50 → 0.15) and Kev-8B
  (+2.0). Untuned Qwen3-8B gains +2.1 nDCG but is worse calibrated.
- **System Two.** Thinking before the yes/no answer does not help untuned Qwen3-8B rank (512-token budget, same
  pipeline: DL19 67.2 → 64.8, DL20 63.7 → 63.0; not significant).
- **Cheap fixes.**
  - BM25 fusion helps Kev-8B (+3.7 on the BEIR sets) but not the rerankers.
  - Reranking only the top-10 helps weak judges (untuned Qwen3-0.6B 26.9 → 42.9 on the 7 sets), but they stay below
    BM25 (47.7).

## 4. Results

<!-- RESULTS:START -->
![ours vs paper](results/figures/fig1_ours_vs_paper.png)

![triplets](results/figures/fig2_triplets.png)

![task questions](results/figures/fig3_task_questions.png)

![five backbones](results/figures/fig5_backbones.png)

![scale](results/figures/fig6_scale.png)

### 4.1 Reproduction (TREC DL 2019–2023 + 5 BEIR sets; Avg7 = our original scope, Avg10 = the paper's Table 1 average)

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
| Qwen3-8B (untuned) | **ours** | 67.3 (+0.0) | 63.7 (+0.0) | 62.0 (+0.0) | 38.3 (+0.0) | 39.0 (+0.0) | 77.5 (-0.1) | 32.7 (+0.0) | 73.3 (+0.0) | 25.5 (+0.0) | 31.6 (+0.0) | 53.1 | 51.1 | -0.0 | -0.0 |
| Kev-8B joint | paper | 62.7 | 55.2 | 59.1 | 35.5 | 34.3 | 53.1 | 20.4 | 17.9 | 12.3 | 36.2 | 36.8 | 38.7 | | |
| Kev-8B joint | **ours** | 62.7 (+0.0) | 55.2 (+0.0) | 59.1 (+0.0) | 35.5 (+0.0) | 34.3 (+0.0) | 53.1 (+0.0) | 20.4 (+0.0) | 17.9 (+0.0) | 12.3 (+0.0) | 36.2 (+0.0) | 36.8 | 38.7 | +0.0 | +0.0 |
| Kev-8B isolated | paper | 69.0 | 63.1 | 61.9 | 38.6 | 36.4 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 54.3 | 51.7 | | |
| Kev-8B isolated | **ours** | 69.0 (+0.0) | 63.1 (+0.0) | 61.9 (+0.0) | 38.6 (+0.0) | 36.4 (-0.0) | 80.6 (+0.0) | 33.8 (+0.0) | 69.8 (+0.0) | 25.2 (+0.0) | 39.0 (+0.0) | 54.3 | 51.7 | +0.0 | +0.0 |
| Qwen3-Reranker-8B | paper | 73.2 | 66.8 | 67.0 | 51.2 | 45.2 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | 59.4 | | |
| Qwen3-Reranker-8B | **ours** | 73.2 (+0.0) | 66.8 (+0.0) | 67.0 (+0.0) | 51.2 (-0.0) | 45.2 (+0.0) | 84.0 (+0.0) | 37.3 (+0.0) | 79.9 (+0.0) | 43.1 (+0.0) | 46.2 (+0.0) | 61.5 | 59.4 | +0.0 | +0.0 |
| Qwen3.5-0.8B (untuned) | paper | 46.0 | 41.2 | 52.1 | 28.1 | 27.9 | 59.2 | 18.3 | 27.0 | 16.4 | 22.3 | 32.9 | 33.9 | | |
| Qwen3.5-0.8B (untuned) | **ours** | 45.8 (-0.2) | 41.2 (-0.0) | 52.1 (-0.0) | 28.0 (-0.0) | 27.9 (+0.1) | 59.1 (-0.1) | 18.3 (+0.0) | 27.0 (+0.1) | 16.5 (+0.1) | 22.2 (-0.1) | 32.9 | 33.8 | -0.0 | -0.0 |
| Kev-0.8B joint | paper | 37.9 | 33.8 | 41.0 | 21.3 | 20.0 | 46.2 | 20.3 | 30.0 | 12.0 | 16.4 | 28.1 | 27.9 | | |
| Kev-0.8B joint | **ours** | 37.9 (+0.0) | 33.7 (-0.1) | 41.1 (+0.2) | 21.2 (-0.0) | 20.0 (-0.0) | 46.2 (+0.1) | 20.3 (-0.0) | 30.0 (-0.0) | 12.2 (+0.2) | 16.4 (-0.1) | 28.1 | 27.9 | +0.0 | +0.0 |
| Kev-0.8B isolated | paper | 41.8 | 38.4 | 47.9 | 24.7 | 23.9 | 68.1 | 19.2 | 31.5 | 16.5 | 29.9 | 35.1 | 34.2 | | |
| Kev-0.8B isolated | **ours** | 41.8 (-0.0) | 38.4 (-0.0) | 48.0 (+0.1) | 24.8 (+0.1) | 24.0 (+0.1) | 68.1 (+0.0) | 19.2 (-0.0) | 31.5 (-0.1) | 16.5 (+0.0) | 29.9 (-0.1) | 35.0 | 34.2 | -0.0 | +0.0 |
| Prism-0.8B (reranker FT) | paper | 72.3 | 67.7 | 66.3 | 47.0 | 43.7 | 84.2 | 36.1 | 76.3 | 35.6 | 41.7 | 59.1 | 57.1 | | |
| Prism-0.8B (reranker FT) | **ours** | 72.4 (+0.0) | 67.8 (+0.1) | 66.4 (+0.0) | 47.0 (-0.0) | 43.7 (+0.0) | 84.1 (-0.1) | 36.1 (+0.0) | 76.3 (-0.1) | 35.4 (-0.2) | 41.8 (+0.0) | 59.1 | 57.1 | -0.0 | -0.0 |
| Qwen3.5-4B (untuned) | paper | 67.9 | 64.0 | 65.9 | 42.3 | 40.4 | 78.0 | 33.3 | 74.1 | 25.0 | 33.0 | 53.6 | 52.4 | | |
| Qwen3.5-4B (untuned) | **ours** | 67.9 (-0.0) | 64.0 (+0.0) | 65.8 (-0.0) | 42.3 (+0.0) | 40.3 (-0.1) | 78.0 (+0.1) | 33.3 (-0.0) | 74.1 (+0.0) | 25.3 (+0.3) | 33.1 (+0.0) | 53.7 | 52.4 | +0.0 | +0.0 |
| Kev-4B joint | paper | 62.5 | 63.2 | 60.8 | 37.0 | 36.3 | 75.3 | 29.3 | 58.4 | 19.9 | 39.8 | 49.8 | 48.2 | | |
| Kev-4B joint | **ours** | 62.5 (+0.0) | 63.3 (+0.1) | 60.9 (+0.0) | 37.1 (+0.1) | 36.3 (+0.0) | 75.3 (+0.0) | 29.3 (+0.0) | 58.4 (+0.0) | 19.9 (+0.0) | 39.8 (+0.0) | 49.8 | 48.3 | +0.0 | +0.0 |
| Kev-4B isolated | paper | 62.7 | 62.9 | 60.9 | 37.9 | 34.5 | 78.0 | 32.0 | 67.7 | 23.4 | 39.0 | 52.2 | 49.9 | | |
| Kev-4B isolated | **ours** | 62.7 (-0.0) | 62.8 (-0.1) | 60.9 (-0.1) | 38.0 (+0.1) | 34.5 (+0.0) | 77.9 (-0.1) | 32.0 (-0.0) | 67.7 (+0.0) | 23.4 (-0.0) | 39.0 (-0.0) | 52.2 | 49.9 | -0.0 | -0.0 |
| Prism-4B (reranker FT) | paper | 74.4 | 68.9 | 70.3 | 50.1 | 46.2 | 84.6 | 37.4 | 76.9 | 34.3 | 43.7 | 60.0 | 58.7 | | |
| Prism-4B (reranker FT) | **ours** | 74.4 (-0.0) | 68.9 (+0.0) | 70.1 (-0.2) | 50.1 (-0.0) | 46.2 (-0.0) | 84.6 (+0.0) | 37.5 (+0.0) | 76.9 (-0.1) | 34.3 (+0.0) | 43.7 (+0.0) | 60.1 | 58.7 | +0.0 | -0.0 |
| Qwen3.5-9B (untuned) | paper | 67.3 | 65.9 | 66.1 | 43.7 | 39.9 | 77.8 | 33.3 | 76.0 | 26.3 | 34.5 | 54.4 | 53.1 | | |
| Qwen3.5-9B (untuned) | **ours** | 67.3 (+0.0) | 65.9 (+0.0) | 66.2 (+0.0) | 43.7 (+0.0) | 39.9 (+0.1) | 77.8 (+0.0) | 33.3 (-0.0) | 76.0 (-0.0) | 26.4 (+0.1) | 34.5 (-0.0) | 54.4 | 53.1 | +0.0 | +0.0 |
| Kev-9B joint | paper | 62.2 | 62.3 | 60.5 | 37.7 | 36.5 | 76.8 | 31.4 | 56.0 | 23.7 | 36.1 | 49.8 | 48.3 | | |
| Kev-9B joint | **ours** | 62.2 (+0.0) | 62.3 (+0.0) | 60.5 (-0.0) | 37.7 (-0.0) | 36.5 (+0.0) | 76.9 (+0.1) | 31.4 (+0.0) | 56.0 (+0.0) | 23.7 (-0.0) | 36.1 (-0.0) | 49.8 | 48.3 | +0.0 | +0.0 |
| Kev-9B isolated | paper | 63.3 | 64.0 | 60.1 | 38.7 | 34.8 | 75.9 | 33.3 | 71.7 | 21.9 | 35.6 | 52.2 | 49.9 | | |
| Kev-9B isolated | **ours** | 63.3 (-0.0) | 64.0 (+0.0) | 60.1 (+0.0) | 38.8 (+0.0) | 34.8 (+0.0) | 76.0 (+0.0) | 33.3 (-0.0) | 71.7 (+0.0) | 21.9 (+0.0) | 35.6 (-0.0) | 52.2 | 49.9 | -0.0 | +0.0 |
| Clef-Flash joint | paper | 67.5 | 67.4 | 63.9 | 42.9 | 41.2 | 80.9 | 34.1 | 62.4 | 20.0 | 37.5 | 52.8 | 51.8 | | |
| Clef-Flash joint | **ours** | 67.7 (+0.2) | 66.8 (-0.5) | 63.7 (-0.2) | 43.0 (+0.1) | 41.0 (-0.1) | 81.0 (+0.1) | 34.0 (-0.1) | 62.6 (+0.2) | 20.2 (+0.2) | 37.6 (+0.1) | 52.8 | 51.8 | +0.0 | -0.0 |
| Clef-Flash isolated | paper | 67.8 | 69.6 | 64.5 | 43.8 | 43.1 | 80.5 | 36.1 | 68.1 | 23.4 | 40.8 | 55.2 | 53.8 | | |
| Clef-Flash isolated | **ours** | 67.5 (-0.2) | 69.6 (-0.0) | 64.8 (+0.2) | 43.9 (+0.1) | 42.9 (-0.2) | 80.8 (+0.3) | 36.2 (+0.1) | 68.1 (+0.0) | 23.7 (+0.2) | 40.8 (-0.0) | 55.2 | 53.8 | +0.1 | +0.0 |
| Prism-9B (reranker FT) | paper | 74.0 | 71.1 | 71.0 | 51.6 | 44.2 | 83.0 | 37.2 | 79.8 | 34.7 | 43.2 | 60.4 | 59.0 | | |
| Prism-9B (reranker FT) | **ours** | 74.0 (+0.0) | 71.0 (-0.0) | 70.9 (-0.1) | 51.6 (+0.0) | 44.3 (+0.0) | 83.1 (+0.0) | 37.2 (-0.0) | 79.8 (-0.0) | 34.8 (+0.1) | 43.1 (-0.0) | 60.4 | 59.0 | -0.0 | -0.0 |
| Qwen3.8-27B (untuned) | paper | 71.9 | 68.7 | 66.9 | 45.8 | 44.7 | 82.6 | 37.2 | 74.5 | 30.1 | 41.7 | 58.1 | 56.4 | | |
| Qwen3.8-27B (untuned) | **ours** | 71.6 (-0.3) | 68.5 (-0.2) | 67.4 (+0.5) | 45.6 (-0.2) | 44.7 (+0.1) | 82.9 (+0.3) | 37.2 (+0.0) | 73.9 (-0.5) | 30.5 (+0.3) | 42.1 (+0.4) | 58.1 | 56.5 | +0.0 | +0.1 |
| Kev-27B joint | paper | 72.8 | 72.9 | 70.7 | 50.9 | 49.2 | 83.9 | 38.4 | 81.1 | 36.1 | 44.9 | 61.4 | 60.1 | | |
| Kev-27B joint | **ours** | 72.8 (+0.0) | 72.9 (-0.0) | 70.7 (-0.0) | 50.8 (-0.1) | 49.4 (+0.2) | 84.1 (+0.2) | 38.3 (-0.0) | 81.1 (+0.0) | 35.8 (-0.3) | 45.1 (+0.2) | 61.5 | 60.1 | +0.0 | +0.0 |
| Kev-27B isolated | paper | 73.6 | 70.5 | 70.1 | 50.5 | 46.7 | 83.2 | 37.9 | 80.6 | 32.1 | 45.2 | 60.5 | 59.0 | | |
| Kev-27B isolated | **ours** | 73.1 (-0.5) | 70.4 (-0.1) | 70.4 (+0.3) | 50.6 (+0.1) | 46.7 (-0.0) | 83.6 (+0.4) | 37.8 (-0.1) | 80.5 (-0.1) | 32.0 (-0.1) | 45.3 (+0.1) | 60.4 | 59.0 | -0.1 | -0.0 |
| Clef (27B) joint | paper | 70.5 | 72.4 | 66.2 | 48.2 | 45.9 | 80.7 | 35.6 | 58.7 | 29.2 | 40.9 | 55.4 | 54.8 | | |
| Clef (27B) joint | **ours** | 69.9 (-0.6) | 72.0 (-0.4) | 65.9 (-0.3) | 48.3 (+0.1) | 46.0 (+0.1) | 81.3 (+0.6) | 35.5 (-0.1) | 58.5 (-0.2) | 29.3 (+0.1) | 40.8 (-0.1) | 55.3 | 54.8 | -0.1 | -0.1 |
| Clef (27B) isolated | paper | 69.4 | 68.5 | 66.5 | 43.7 | 43.3 | 80.3 | 36.2 | 62.7 | 28.1 | 40.5 | 55.1 | 53.9 | | |
| Clef (27B) isolated | **ours** | 69.5 (+0.0) | 68.8 (+0.3) | 66.3 (-0.2) | 43.8 (+0.1) | 43.4 (+0.1) | 80.7 (+0.5) | 36.0 (-0.1) | 63.1 (+0.4) | 28.5 (+0.4) | 40.5 (+0.0) | 55.3 | 54.1 | +0.2 | +0.2 |
| bge-reranker-v2-m3 (Table 2 context) | paper | 72.4 | 68.1 | 66.1 | 51.5 | 45.1 | – | – | – | – | – | – | – | | |
| bge-reranker-v2-m3 (Table 2 context) | **ours** | 72.4 (+0.0) | 68.1 (+0.0) | 66.1 (+0.0) | 51.5 (+0.0) | 45.1 (+0.0) | 78.1 | 33.6 | 73.1 | 37.2 | 44.4 | 58.1 | 57.0 |  |  |
| monoT5-3B (Table 2 context) | paper | 71.8 | 68.9 | 66.7 | 49.5 | 45.0 | – | – | – | – | – | – | – | | |
| monoT5-3B (Table 2 context) | **ours** | 71.8 (+0.0) | 68.9 (+0.0) | 66.6 (-0.1) | 49.5 (+0.0) | 45.0 (-0.0) | 79.8 | 37.3 | 76.4 | 31.4 | 44.8 | 58.6 | 57.2 |  |  |
| Jev joint | paper | 73.0 | 70.9 | 70.7 | 50.3 | 46.1 | 83.3 | 37.8 | 80.3 | 33.5 | 45.5 | 60.6 | 59.1 | | |
| Jev joint | **ours** | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | – | – |  |  |
| Jev isolated | paper | 71.1 | 68.1 | 68.5 | 47.2 | 45.2 | 82.4 | 37.2 | 79.1 | 31.3 | 41.3 | 58.7 | 57.1 | | |
| Jev isolated | **ours** | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | – | – |  |  |
| Qwen3-0.6B (untuned), S1Rank q. | paper | 32.6 | 30.1 | 32.5 | 17.3 | 14.3 | 50.3 | 16.2 | 18.8 | 11.5 | 14.3 | 24.8 | 23.8 | | |
| Qwen3-0.6B (untuned), S1Rank q. | **ours** | 32.5 (-0.1) | 30.1 (-0.1) | 32.7 (+0.2) | 17.3 (+0.0) | 14.3 (+0.1) | 50.5 (+0.2) | 16.2 (-0.0) | 18.7 (-0.1) | 11.5 (+0.0) | 14.2 (-0.1) | 24.8 | 23.8 | -0.0 | +0.0 |
| Kev-0.6B joint, S1Rank q. | paper | 18.4 | 13.9 | 19.1 | 12.3 | 11.0 | 34.0 | 12.0 | 1.1 | 4.5 | 6.1 | 12.9 | 13.2 | | |
| Kev-0.6B joint, S1Rank q. | **ours** | 18.4 (+0.0) | 13.9 (+0.0) | 19.1 (+0.0) | 12.3 (-0.0) | 10.9 (-0.1) | 34.0 (+0.0) | 12.0 (+0.0) | 1.1 (+0.0) | 4.5 (+0.0) | 6.1 (+0.0) | 12.9 | 13.2 | +0.0 | -0.0 |
| Kev-0.6B isolated, S1Rank q. | paper | 33.4 | 29.3 | 39.8 | 22.5 | 18.8 | 58.2 | 17.0 | 16.2 | 13.0 | 21.5 | 26.9 | 27.0 | | |
| Kev-0.6B isolated, S1Rank q. | **ours** | 33.4 (+0.0) | 29.3 (-0.0) | 39.7 (-0.1) | 22.4 (-0.0) | 18.8 (-0.0) | 58.2 (+0.0) | 16.9 (-0.0) | 16.2 (-0.0) | 13.0 (-0.0) | 21.5 (+0.0) | 26.9 | 26.9 | -0.0 | -0.0 |
| Qwen3-8B (untuned), S1Rank q. | paper | 70.4 | 64.9 | 65.8 | 41.4 | 42.1 | 80.2 | 34.1 | 72.8 | 24.0 | 37.1 | 54.8 | 53.3 | | |
| Qwen3-8B (untuned), S1Rank q. | **ours** | 70.4 (+0.0) | 64.9 (+0.0) | 65.8 (+0.0) | 41.4 (+0.0) | 42.1 (+0.0) | 80.2 (+0.0) | 34.1 (+0.0) | 72.8 (+0.0) | 24.0 (-0.0) | 37.1 (-0.0) | 54.8 | 53.3 | -0.0 | -0.0 |
| Kev-8B joint, S1Rank q. | paper | 63.4 | 57.7 | 60.1 | 37.5 | 35.7 | 48.2 | 19.8 | 19.2 | 9.7 | 36.7 | 36.4 | 38.8 | | |
| Kev-8B joint, S1Rank q. | **ours** | 63.4 (+0.0) | 57.7 (+0.0) | 60.1 (+0.0) | 37.5 (+0.0) | 35.7 (+0.0) | 48.2 (+0.0) | 19.8 (+0.0) | 19.2 (+0.0) | 9.7 (+0.0) | 36.7 (+0.0) | 36.4 | 38.8 | +0.0 | +0.0 |
| Kev-8B isolated, S1Rank q. | paper | 71.2 | 62.1 | 61.4 | 38.6 | 37.6 | 80.8 | 35.2 | 73.9 | 26.5 | 40.0 | 55.7 | 52.7 | | |
| Kev-8B isolated, S1Rank q. | **ours** | 71.2 (+0.0) | 62.1 (+0.0) | 61.4 (+0.0) | 38.6 (+0.0) | 37.6 (+0.0) | 80.8 (+0.0) | 35.2 (+0.0) | 73.9 (+0.0) | 26.5 (+0.0) | 40.0 (+0.0) | 55.7 | 52.7 | +0.0 | +0.0 |
| Qwen3.5-0.8B, S1Rank q. | paper | 47.7 | 42.2 | 53.3 | 30.2 | 27.9 | 65.3 | 20.4 | 41.1 | 21.9 | 25.8 | 37.8 | 37.6 | | |
| Qwen3.5-0.8B, S1Rank q. | **ours** | 47.7 (+0.0) | 42.1 (-0.1) | 53.4 (+0.1) | 30.3 (+0.1) | 27.9 (+0.0) | 65.4 (+0.1) | 20.4 (+0.0) | 41.2 (+0.1) | 21.9 (-0.0) | 25.9 (+0.0) | 37.8 | 37.6 | +0.0 | +0.0 |
| Kev-0.8B joint, S1Rank q. | paper | 35.7 | 32.2 | 38.6 | 19.9 | 18.2 | 45.3 | 18.6 | 20.2 | 9.4 | 14.6 | 25.1 | 25.3 | | |
| Kev-0.8B joint, S1Rank q. | **ours** | 35.7 (-0.0) | 32.2 (+0.0) | 38.5 (-0.1) | 19.9 (+0.0) | 18.2 (-0.1) | 45.4 (+0.1) | 18.5 (-0.0) | 20.2 (-0.0) | 9.4 (-0.0) | 14.7 (+0.0) | 25.2 | 25.3 | +0.0 | -0.0 |
| Kev-0.8B isolated, S1Rank q. | paper | 42.8 | 39.8 | 48.3 | 25.8 | 23.8 | 71.9 | 20.9 | 36.0 | 18.0 | 32.2 | 37.4 | 36.0 | | |
| Kev-0.8B isolated, S1Rank q. | **ours** | 42.8 (-0.0) | 39.8 (-0.0) | 48.2 (-0.1) | 25.9 (+0.0) | 23.8 (+0.0) | 71.8 (-0.1) | 20.9 (+0.0) | 35.9 (-0.0) | 18.0 (+0.0) | 32.2 (+0.0) | 37.4 | 35.9 | -0.0 | -0.0 |
| Qwen3.5-4B, S1Rank q. | paper | 69.0 | 63.1 | 66.2 | 40.5 | 40.1 | 79.5 | 34.1 | 72.9 | 24.8 | 37.0 | 54.3 | 52.7 | | |
| Qwen3.5-4B, S1Rank q. | **ours** | 69.1 (+0.0) | 63.1 (+0.1) | 66.2 (+0.0) | 40.4 (-0.1) | 40.1 (-0.0) | 79.6 (+0.0) | 34.1 (-0.0) | 72.9 (+0.0) | 24.9 (+0.1) | 36.9 (-0.0) | 54.4 | 52.7 | +0.0 | +0.0 |
| Kev-4B joint, S1Rank q. | paper | 65.5 | 62.9 | 62.4 | 37.7 | 38.3 | 75.3 | 29.3 | 62.4 | 23.7 | 40.7 | 51.4 | 49.8 | | |
| Kev-4B joint, S1Rank q. | **ours** | 65.5 (+0.0) | 62.9 (+0.0) | 62.4 (+0.0) | 37.7 (-0.0) | 38.3 (+0.0) | 75.3 (+0.0) | 29.3 (+0.0) | 62.4 (+0.0) | 23.7 (+0.0) | 40.7 (-0.0) | 51.4 | 49.8 | +0.0 | +0.0 |
| Kev-4B isolated, S1Rank q. | paper | 62.6 | 63.4 | 62.0 | 39.9 | 35.4 | 82.6 | 34.1 | 70.7 | 23.0 | 39.7 | 53.7 | 51.3 | | |
| Kev-4B isolated, S1Rank q. | **ours** | 62.6 (+0.0) | 63.4 (+0.0) | 62.0 (+0.0) | 39.9 (+0.0) | 35.4 (+0.0) | 82.6 (+0.0) | 34.1 (-0.0) | 70.7 (+0.0) | 23.0 (+0.0) | 39.7 (-0.0) | 53.7 | 51.3 | -0.0 | -0.0 |
| Qwen3.5-9B, S1Rank q. | paper | 69.6 | 65.1 | 67.7 | 42.9 | 38.1 | 81.2 | 33.6 | 75.0 | 27.5 | 35.8 | 55.4 | 53.7 | | |
| Qwen3.5-9B, S1Rank q. | **ours** | 69.6 (+0.0) | 65.1 (+0.0) | 67.7 (-0.0) | 42.9 (-0.0) | 37.9 (-0.2) | 81.2 (+0.0) | 33.6 (+0.0) | 75.0 (+0.0) | 27.5 (-0.0) | 35.9 (+0.0) | 55.4 | 53.6 | +0.0 | -0.0 |
| Kev-9B joint, S1Rank q. | paper | 63.1 | 65.3 | 63.6 | 38.9 | 39.1 | 78.2 | 31.5 | 60.9 | 22.6 | 38.5 | 51.4 | 50.2 | | |
| Kev-9B joint, S1Rank q. | **ours** | 63.1 (+0.0) | 65.3 (+0.0) | 63.6 (+0.0) | 38.9 (+0.0) | 39.1 (+0.0) | 78.2 (+0.0) | 31.6 (+0.0) | 60.8 (-0.1) | 22.6 (+0.0) | 38.5 (-0.0) | 51.4 | 50.2 | -0.0 | -0.0 |
| Kev-9B isolated, S1Rank q. | paper | 65.7 | 63.4 | 60.8 | 38.6 | 35.4 | 77.7 | 32.8 | 72.6 | 19.8 | 34.1 | 52.3 | 50.1 | | |
| Kev-9B isolated, S1Rank q. | **ours** | 65.6 (-0.1) | 63.4 (+0.0) | 60.8 (+0.0) | 38.6 (+0.0) | 35.4 (+0.0) | 77.7 (+0.0) | 32.8 (+0.0) | 72.6 (+0.0) | 19.8 (+0.0) | 34.1 (+0.0) | 52.3 | 50.1 | -0.0 | -0.0 |
| Clef-Flash joint, S1Rank q. | paper | 68.8 | 67.3 | 64.3 | 44.2 | 40.4 | 82.1 | 35.1 | 65.4 | 21.3 | 38.8 | 54.1 | 52.8 | | |
| Clef-Flash joint, S1Rank q. | **ours** | 68.8 (-0.0) | 67.2 (-0.1) | 64.4 (+0.0) | 44.2 (-0.1) | 40.6 (+0.1) | 82.2 (+0.1) | 35.1 (+0.0) | 65.3 (-0.1) | 21.5 (+0.2) | 38.8 (+0.0) | 54.1 | 52.8 | +0.0 | +0.0 |
| Clef-Flash isolated, S1Rank q. | paper | 68.8 | 69.9 | 66.4 | 45.5 | 43.8 | 82.3 | 37.3 | 68.7 | 22.1 | 42.6 | 56.0 | 54.7 | | |
| Clef-Flash isolated, S1Rank q. | **ours** | 68.7 (-0.1) | 70.0 (+0.1) | 66.0 (-0.3) | 45.3 (-0.2) | 44.1 (+0.3) | 82.0 (-0.3) | 37.3 (+0.0) | 68.6 (-0.1) | 22.3 (+0.2) | 42.6 (+0.0) | 55.9 | 54.7 | -0.1 | -0.1 |
| Qwen3.8-27B, S1Rank q. | paper | 71.6 | 69.0 | 68.5 | 46.2 | 44.1 | 83.0 | 37.6 | 78.5 | 30.2 | 45.0 | 59.3 | 57.4 | | |
| Qwen3.8-27B, S1Rank q. | **ours** | 71.2 (-0.4) | 69.1 (+0.1) | 68.8 (+0.3) | 46.4 (+0.2) | 44.2 (+0.1) | 82.4 (-0.5) | 37.7 (+0.1) | 78.4 (-0.2) | 30.0 (-0.3) | 45.0 (-0.0) | 59.1 | 57.3 | -0.2 | -0.0 |
| Kev-27B joint, S1Rank q. | paper | 73.9 | 73.3 | 69.9 | 51.1 | 49.3 | 85.9 | 38.7 | 81.1 | 40.8 | 46.9 | 63.0 | 61.1 | | |
| Kev-27B joint, S1Rank q. | **ours** | 73.9 (-0.1) | 73.2 (-0.1) | 70.0 (+0.1) | 51.2 (+0.1) | 49.2 (-0.1) | 85.8 (-0.1) | 38.8 (+0.0) | 81.2 (+0.1) | 40.3 (-0.4) | 47.1 (+0.2) | 62.9 | 61.1 | -0.0 | -0.0 |
| Kev-27B isolated, S1Rank q. | paper | 73.4 | 71.0 | 70.1 | 51.3 | 46.8 | 85.5 | 38.3 | 79.9 | 34.0 | 47.5 | 61.4 | 59.8 | | |
| Kev-27B isolated, S1Rank q. | **ours** | 74.2 (+0.7) | 70.9 (-0.0) | 69.9 (-0.1) | 51.4 (+0.1) | 46.8 (+0.1) | 85.6 (+0.1) | 38.3 (-0.1) | 80.0 (+0.1) | 33.8 (-0.2) | 47.4 (-0.1) | 61.4 | 59.8 | +0.1 | +0.1 |
| Clef (27B) joint, S1Rank q. | paper | 71.4 | 70.1 | 68.6 | 49.3 | 45.9 | 82.9 | 36.3 | 62.9 | 30.8 | 42.8 | 56.7 | 56.1 | | |
| Clef (27B) joint, S1Rank q. | **ours** | 71.7 (+0.3) | 69.8 (-0.3) | 68.4 (-0.2) | 49.0 (-0.3) | 45.9 (+0.0) | 82.6 (-0.3) | 36.2 (-0.0) | 62.4 (-0.5) | 30.8 (+0.0) | 43.1 (+0.2) | 56.7 | 56.0 | -0.1 | -0.1 |
| Clef (27B) isolated, S1Rank q. | paper | 69.4 | 69.4 | 66.7 | 44.1 | 42.9 | 83.5 | 37.8 | 71.9 | 33.9 | 44.1 | 58.6 | 56.4 | | |
| Clef (27B) isolated, S1Rank q. | **ours** | 69.6 (+0.2) | 69.0 (-0.3) | 66.1 (-0.6) | 44.1 (+0.0) | 42.6 (-0.3) | 83.2 (-0.3) | 37.8 (-0.0) | 71.8 (-0.1) | 33.6 (-0.3) | 44.1 (-0.1) | 58.4 | 56.2 | -0.1 | -0.2 |
| Jev joint, S1Rank q. | paper | 73.3 | 71.4 | 72.2 | 50.0 | 46.8 | 85.0 | 38.2 | 81.0 | 39.9 | 46.8 | 62.2 | 60.5 | | |
| Jev joint, S1Rank q. | **ours** | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | not run (no API key) | – | – |  |  |

#### Question wording (paper Table 4)

Paper Table 4, question wording: S1Rank's question (Rel.) vs the paper's (Ans.), 10-collection average nDCG@10 ×100 and ECE (mean over TREC DL 2019–2023, judged pairs, grade ≥ 2); paper / ours.

| System | Avg Rel. paper / ours | Avg Ans. paper / ours | Δ paper / ours | ECE Rel. paper / ours | ECE Ans. paper / ours |
|---|---|---|---|---|---|
| Qwen3-0.6B | 23.8 / 23.8 | 26.6 / 26.6 | +2.8 / +2.8 | 0.750 / 0.750 | 0.750 / 0.750 |
| Kev-0.6B joint | 13.2 / 13.2 | 15.1 / 15.1 | +1.9 / +1.8 | 0.591 / 0.592 | 0.503 / 0.503 |
| Kev-0.6B isolated | 27.0 / 26.9 | 27.3 / 27.3 | +0.3 / +0.3 | 0.579 / 0.579 | 0.503 / 0.503 |
| Qwen3-8B | 53.3 / 53.3 | 51.1 / 51.1 | -2.2 / -2.2 | 0.383 / 0.383 | 0.231 / 0.231 |
| Kev-8B joint | 38.8 / 38.8 | 38.7 / 38.7 | -0.1 / -0.1 | 0.243 / 0.243 | 0.113 / 0.113 |
| Kev-8B isolated | 52.7 / 52.7 | 51.7 / 51.7 | -1.0 / -1.0 | 0.283 / 0.283 | 0.154 / 0.154 |
| Qwen3.5-0.8B | 37.6 / 37.6 | 33.9 / 33.8 | -3.7 / -3.8 | 0.716 / 0.716 | 0.617 / 0.617 |
| Kev-0.8B joint | 25.3 / 25.3 | 27.9 / 27.9 | +2.6 / +2.6 | 0.395 / 0.395 | 0.398 / 0.398 |
| Kev-0.8B isolated | 36.0 / 35.9 | 34.2 / 34.2 | -1.8 / -1.7 | 0.357 / 0.357 | 0.336 / 0.336 |
| Qwen3.5-4B | 52.7 / 52.7 | 52.4 / 52.4 | -0.3 / -0.3 | 0.296 / 0.296 | 0.181 / 0.181 |
| Kev-4B joint | 49.8 / 49.8 | 48.2 / 48.3 | -1.6 / -1.6 | 0.251 / 0.251 | 0.201 / 0.201 |
| Kev-4B isolated | 51.3 / 51.3 | 49.9 / 49.9 | -1.4 / -1.5 | 0.216 / 0.216 | 0.132 / 0.132 |
| Qwen3.5-9B | 53.7 / 53.6 | 53.1 / 53.1 | -0.6 / -0.6 | 0.283 / 0.283 | 0.165 / 0.165 |
| Kev-9B joint | 50.2 / 50.2 | 48.3 / 48.3 | -1.9 / -1.8 | 0.237 / 0.237 | 0.160 / 0.160 |
| Kev-9B isolated | 50.1 / 50.1 | 49.9 / 49.9 | -0.2 / -0.1 | 0.348 / 0.348 | 0.221 / 0.221 |
| Clef-Flash joint | 52.8 / 52.8 | 51.8 / 51.8 | -1.0 / -1.0 | 0.140 / 0.140 | 0.112 / 0.112 |
| Clef-Flash isolated | 54.7 / 54.7 | 53.8 / 53.8 | -1.0 / -0.9 | 0.173 / 0.173 | 0.144 / 0.144 |
| Qwen3.8-27B | 57.4 / 57.3 | 56.4 / 56.5 | -1.0 / -0.9 | 0.166 / 0.165 | 0.117 / 0.117 |
| Kev-27B joint | 61.1 / 61.1 | 60.1 / 60.1 | -1.0 / -1.0 | 0.156 / 0.156 | 0.076 / 0.076 |
| Kev-27B isolated | 59.8 / 59.8 | 59.0 / 59.0 | -0.7 / -0.8 | 0.262 / 0.262 | 0.180 / 0.180 |
| Clef joint | 56.1 / 56.0 | 54.8 / 54.8 | -1.3 / -1.2 | 0.147 / 0.146 | 0.091 / 0.093 |
| Clef isolated | 56.4 / 56.2 | 53.9 / 54.1 | -2.4 / -2.1 | 0.240 / 0.240 | 0.153 / 0.154 |

#### Calibration (RQ2 metrics)

Calibration of P(relevant) on the judged pairs of TREC DL (relevant = grade >= 2): expected calibration error (15 bins) and Brier score, per collection (the paper's Table 3 averages DL19-23).

| System | ECE DL19 paper / ours | ECE DL20 paper / ours | ECE DL21 paper / ours | ECE DL22 paper / ours | ECE DL23 paper / ours | ECE DL19-23 mean paper / ours | Brier DL19-23 mean paper / ours |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.625 / 0.625 | 0.786 / 0.786 | 0.684 / 0.684 | 0.843 / 0.843 | 0.812 / 0.812 | 0.750 / 0.750 | 0.750 / 0.750 |
| Kev-0.6B joint | 0.395 / 0.395 | 0.531 / 0.531 | 0.450 / 0.450 | 0.584 / 0.584 | 0.554 / 0.554 | 0.503 / 0.503 | 0.441 / 0.441 |
| Kev-0.6B isolated | 0.409 / 0.408 | 0.516 / 0.516 | 0.453 / 0.453 | 0.574 / 0.573 | 0.562 / 0.562 | 0.503 / 0.503 | 0.463 / 0.463 |
| Qwen3-Reranker-0.6B | 0.390 / 0.390 | 0.462 / 0.462 | 0.542 / 0.542 | 0.572 / 0.572 | 0.589 / 0.589 | 0.511 / 0.511 | 0.481 / 0.481 |
| Qwen3-8B (untuned) | 0.229 / 0.229 | 0.222 / 0.222 | 0.262 / 0.262 | 0.182 / 0.182 | 0.261 / 0.261 | 0.231 / 0.231 | 0.233 / 0.233 |
| Kev-8B joint | 0.102 / 0.102 | 0.116 / 0.116 | 0.133 / 0.133 | 0.076 / 0.076 | 0.137 / 0.137 | 0.113 / 0.113 | 0.177 / 0.177 |
| Kev-8B isolated | 0.119 / 0.119 | 0.127 / 0.127 | 0.175 / 0.175 | 0.142 / 0.142 | 0.207 / 0.207 | 0.154 / 0.154 | 0.191 / 0.191 |
| Qwen3-Reranker-8B | 0.123 / 0.123 | 0.188 / 0.189 | 0.309 / 0.309 | 0.298 / 0.298 | 0.365 / 0.365 | 0.257 / 0.257 | 0.238 / 0.238 |
| Qwen3.5-0.8B (untuned) | 0.506 / 0.506 | 0.627 / 0.627 | 0.566 / 0.566 | 0.703 / 0.703 | 0.682 / 0.682 | 0.617 / 0.617 | 0.566 / 0.566 |
| Kev-0.8B joint | 0.315 / 0.315 | 0.430 / 0.430 | 0.366 / 0.366 | 0.455 / 0.455 | 0.423 / 0.423 | 0.398 / 0.398 | 0.336 / 0.336 |
| Kev-0.8B isolated | 0.259 / 0.259 | 0.340 / 0.340 | 0.298 / 0.298 | 0.403 / 0.403 | 0.380 / 0.380 | 0.336 / 0.336 | 0.297 / 0.297 |
| Prism-0.8B (reranker FT) | 0.163 / 0.163 | 0.261 / 0.261 | 0.229 / 0.229 | 0.285 / 0.285 | 0.277 / 0.277 | 0.243 / 0.243 | 0.193 / 0.193 |
| Qwen3.5-4B (untuned) | 0.138 / 0.138 | 0.182 / 0.182 | 0.195 / 0.195 | 0.186 / 0.186 | 0.205 / 0.204 | 0.181 / 0.181 | 0.195 / 0.195 |
| Kev-4B joint | 0.126 / 0.126 | 0.222 / 0.222 | 0.211 / 0.211 | 0.229 / 0.229 | 0.218 / 0.218 | 0.201 / 0.201 | 0.199 / 0.199 |
| Kev-4B isolated | 0.077 / 0.076 | 0.123 / 0.123 | 0.151 / 0.151 | 0.141 / 0.141 | 0.168 / 0.169 | 0.132 / 0.132 | 0.175 / 0.175 |
| Prism-4B (reranker FT) | 0.142 / 0.142 | 0.245 / 0.245 | 0.217 / 0.217 | 0.244 / 0.244 | 0.244 / 0.244 | 0.218 / 0.218 | 0.172 / 0.172 |
| Qwen3.5-9B (untuned) | 0.127 / 0.127 | 0.171 / 0.171 | 0.187 / 0.187 | 0.140 / 0.140 | 0.199 / 0.199 | 0.165 / 0.165 | 0.181 / 0.181 |
| Kev-9B joint | 0.074 / 0.074 | 0.154 / 0.154 | 0.167 / 0.167 | 0.195 / 0.195 | 0.209 / 0.209 | 0.160 / 0.160 | 0.177 / 0.177 |
| Kev-9B isolated | 0.134 / 0.134 | 0.227 / 0.227 | 0.232 / 0.232 | 0.239 / 0.239 | 0.271 / 0.271 | 0.221 / 0.221 | 0.221 / 0.221 |
| Clef-Flash joint | 0.045 / 0.044 | 0.133 / 0.134 | 0.129 / 0.129 | 0.122 / 0.123 | 0.132 / 0.132 | 0.112 / 0.112 | 0.158 / 0.158 |
| Clef-Flash isolated | 0.099 / 0.098 | 0.114 / 0.115 | 0.197 / 0.197 | 0.129 / 0.129 | 0.180 / 0.179 | 0.144 / 0.144 | 0.175 / 0.175 |
| Prism-9B (reranker FT) | 0.176 / 0.176 | 0.270 / 0.270 | 0.232 / 0.232 | 0.260 / 0.260 | 0.271 / 0.271 | 0.242 / 0.242 | 0.183 / 0.183 |
| Qwen3.8-27B (untuned) | 0.107 / 0.108 | 0.104 / 0.104 | 0.153 / 0.153 | 0.078 / 0.079 | 0.140 / 0.141 | 0.117 / 0.117 | 0.144 / 0.144 |
| Kev-27B joint | 0.041 / 0.041 | 0.066 / 0.066 | 0.100 / 0.099 | 0.079 / 0.079 | 0.095 / 0.095 | 0.076 / 0.076 | 0.130 / 0.130 |
| Kev-27B isolated | 0.124 / 0.124 | 0.186 / 0.186 | 0.212 / 0.212 | 0.170 / 0.170 | 0.208 / 0.208 | 0.180 / 0.180 | 0.166 / 0.166 |
| Clef (27B) joint | 0.048 / 0.054 | 0.099 / 0.100 | 0.111 / 0.113 | 0.086 / 0.085 | 0.112 / 0.113 | 0.091 / 0.093 | 0.139 / 0.139 |
| Clef (27B) isolated | 0.113 / 0.114 | 0.147 / 0.146 | 0.183 / 0.186 | 0.133 / 0.134 | 0.191 / 0.190 | 0.153 / 0.154 | 0.180 / 0.180 |
| bge-reranker-v2-m3 (Table 2 context) | – / 0.156 | – / 0.212 | 0.291 / 0.291 | 0.226 / 0.226 | 0.269 / 0.269 | – / 0.231 | – / 0.228 |
| monoT5-3B (Table 2 context) | 0.185 / 0.186 | 0.248 / 0.248 | 0.359 / 0.359 | 0.347 / 0.347 | 0.421 / 0.421 | 0.312 / 0.312 | 0.295 / 0.295 |
| Qwen3-0.6B (untuned), S1Rank q. | 0.625 / 0.625 | 0.785 / 0.785 | 0.684 / 0.684 | 0.843 / 0.843 | 0.812 / 0.812 | 0.750 / 0.750 | 0.750 / 0.750 |
| Kev-0.6B joint, S1Rank q. | 0.463 / 0.463 | 0.617 / 0.617 | 0.542 / 0.542 | 0.682 / 0.683 | 0.653 / 0.653 | 0.591 / 0.592 | 0.539 / 0.539 |
| Kev-0.6B isolated, S1Rank q. | 0.468 / 0.468 | 0.606 / 0.606 | 0.531 / 0.531 | 0.655 / 0.655 | 0.637 / 0.637 | 0.579 / 0.579 | 0.543 / 0.543 |
| Qwen3-8B (untuned), S1Rank q. | 0.336 / 0.336 | 0.401 / 0.401 | 0.399 / 0.399 | 0.364 / 0.364 | 0.416 / 0.415 | 0.383 / 0.383 | 0.380 / 0.380 |
| Kev-8B joint, S1Rank q. | 0.182 / 0.182 | 0.219 / 0.219 | 0.263 / 0.263 | 0.256 / 0.256 | 0.293 / 0.293 | 0.243 / 0.243 | 0.248 / 0.248 |
| Kev-8B isolated, S1Rank q. | 0.241 / 0.241 | 0.261 / 0.261 | 0.306 / 0.306 | 0.276 / 0.276 | 0.332 / 0.332 | 0.283 / 0.283 | 0.269 / 0.269 |
| Qwen3.5-0.8B, S1Rank q. | 0.593 / 0.593 | 0.741 / 0.741 | 0.655 / 0.655 | 0.811 / 0.811 | 0.779 / 0.779 | 0.716 / 0.716 | 0.694 / 0.694 |
| Kev-0.8B joint, S1Rank q. | 0.307 / 0.307 | 0.424 / 0.424 | 0.361 / 0.361 | 0.457 / 0.457 | 0.427 / 0.427 | 0.395 / 0.395 | 0.332 / 0.332 |
| Kev-0.8B isolated, S1Rank q. | 0.270 / 0.270 | 0.370 / 0.370 | 0.316 / 0.316 | 0.429 / 0.429 | 0.399 / 0.399 | 0.357 / 0.357 | 0.309 / 0.309 |
| Qwen3.5-4B, S1Rank q. | 0.233 / 0.233 | 0.291 / 0.291 | 0.318 / 0.318 | 0.319 / 0.319 | 0.316 / 0.316 | 0.296 / 0.296 | 0.269 / 0.269 |
| Kev-4B joint, S1Rank q. | 0.174 / 0.174 | 0.259 / 0.259 | 0.243 / 0.243 | 0.297 / 0.297 | 0.283 / 0.283 | 0.251 / 0.251 | 0.218 / 0.218 |
| Kev-4B isolated, S1Rank q. | 0.137 / 0.137 | 0.214 / 0.214 | 0.234 / 0.234 | 0.244 / 0.244 | 0.249 / 0.249 | 0.216 / 0.216 | 0.207 / 0.207 |
| Qwen3.5-9B, S1Rank q. | 0.237 / 0.237 | 0.296 / 0.296 | 0.299 / 0.299 | 0.274 / 0.274 | 0.311 / 0.311 | 0.283 / 0.283 | 0.265 / 0.265 |
| Kev-9B joint, S1Rank q. | 0.147 / 0.147 | 0.227 / 0.227 | 0.243 / 0.243 | 0.277 / 0.277 | 0.289 / 0.289 | 0.237 / 0.237 | 0.209 / 0.209 |
| Kev-9B isolated, S1Rank q. | 0.274 / 0.274 | 0.346 / 0.346 | 0.363 / 0.363 | 0.358 / 0.358 | 0.398 / 0.398 | 0.348 / 0.348 | 0.298 / 0.298 |
| Clef-Flash joint, S1Rank q. | 0.066 / 0.067 | 0.157 / 0.157 | 0.156 / 0.156 | 0.154 / 0.154 | 0.167 / 0.167 | 0.140 / 0.140 | 0.165 / 0.165 |
| Clef-Flash isolated, S1Rank q. | 0.115 / 0.115 | 0.154 / 0.154 | 0.214 / 0.214 | 0.171 / 0.171 | 0.210 / 0.210 | 0.173 / 0.173 | 0.190 / 0.190 |
| Qwen3.8-27B, S1Rank q. | 0.125 / 0.124 | 0.168 / 0.167 | 0.214 / 0.212 | 0.131 / 0.131 | 0.190 / 0.189 | 0.166 / 0.165 | 0.180 / 0.180 |
| Kev-27B joint, S1Rank q. | 0.098 / 0.098 | 0.145 / 0.145 | 0.186 / 0.186 | 0.163 / 0.163 | 0.189 / 0.188 | 0.156 / 0.156 | 0.159 / 0.159 |
| Kev-27B isolated, S1Rank q. | 0.203 / 0.203 | 0.257 / 0.257 | 0.309 / 0.309 | 0.253 / 0.253 | 0.290 / 0.290 | 0.262 / 0.262 | 0.212 / 0.212 |
| Clef (27B) joint, S1Rank q. | 0.094 / 0.094 | 0.155 / 0.155 | 0.161 / 0.161 | 0.151 / 0.151 | 0.172 / 0.172 | 0.147 / 0.146 | 0.157 / 0.157 |
| Clef (27B) isolated, S1Rank q. | 0.175 / 0.175 | 0.238 / 0.239 | 0.272 / 0.272 | 0.232 / 0.233 | 0.282 / 0.282 | 0.240 / 0.240 | 0.228 / 0.229 |

#### Post-hoc calibration (paper Table 3, T/P columns)

Paper Table 3, post-hoc calibration of the reranker fine-tunes: temperature (T) and Platt (P) scaling fitted on the BM25 top-100 of the first 1,000 MS MARCO dev queries (authors' `cdm posthoc`), evaluated on TREC DL 2019–2023 (means; ECE on judged pairs, F1@.5 = fixed cutoff at p ≥ 0.5); paper / ours.

| Reranker | ECE N paper / ours | ECE T paper / ours | ECE P paper / ours | F1@.5 N paper / ours | F1@.5 P paper / ours |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 0.511 / 0.511 | 0.326 / 0.326 | 0.226 / 0.226 | 31.8 / 31.8 | 6.3 / 6.3 |
| Qwen3-Reranker-8B | 0.257 / 0.257 | 0.237 / 0.237 | 0.227 / 0.227 | 46.3 / 46.3 | 7.4 / 7.4 |
| Prism-0.8B | 0.243 / 0.243 | 0.229 / 0.229 | 0.237 / 0.237 | 46.9 / 46.9 | 5.7 / 5.7 |
| Prism-4B | 0.218 / 0.218 | 0.202 / 0.202 | 0.238 / 0.238 | 51.0 / 51.0 | 5.7 / 5.7 |
| Prism-9B | 0.242 / 0.242 | 0.233 / 0.233 | 0.238 / 0.238 | 50.7 / 50.8 | 5.7 / 5.7 |
| monoT5-3B | 0.312 / 0.312 | 0.257 / 0.257 | 0.232 / 0.232 | 42.0 / 42.0 | 5.8 / 5.8 |
| bge-reranker-v2-m3 | 0.231 / 0.231 | 0.226 / 0.226 | 0.236 / 0.236 | 48.2 / 48.2 | 5.7 / 5.7 |

### 4.2 Extension (other MTEB-R / BEIR sets, sampled queries)

nDCG@10 ×100 on the BM25 top-100 (sampled queries where noted in the README).

| System | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 | 39.7 |
| Qwen3-0.6B, answer q. | 16.1 | 22.2 | 7.6 | 6.2 | 41.8 | 4.2 | 6.5 | 1.5 | 4.7 | 12.3 |
| Qwen3-0.6B, task q. | 16.1 | 22.2 | 7.6 | 6.9 | 33.5 | 4.3 | 6.4 | 5.3 | 5.0 | 11.9 |
| Kev-0.6B isolated, answer q. | 19.4 | 24.4 | 7.3 | 0.6 | 62.1 | 7.6 | 17.1 | 7.6 | 11.4 | 17.5 |
| Kev-0.6B isolated, task q. | 19.4 | 24.4 | 7.3 | 6.3 | 70.1 | 5.6 | 15.6 | 4.6 | 12.8 | 18.4 |
| Kev-0.6B joint, answer q. | 5.3 | 4.6 | 2.2 | 1.7 | 58.3 | 2.2 | 3.0 | 1.1 | 3.3 | 9.1 |
| Kev-0.6B joint, task q. | 5.3 | 4.6 | 2.2 | 2.1 | 54.7 | 2.5 | 11.1 | 3.7 | 2.0 | 9.8 |
| Qwen3-Reranker-0.6B, web instr. | 51.1 | 77.6 | 39.5 | 68.9 | 88.3 | 20.2 | 86.0 | 31.6 | 39.0 | 55.8 |
| Qwen3-Reranker-0.6B, task instr. | 53.2 | 79.3 | 42.6 | 75.5 | 86.9 | 21.5 | 88.5 | 36.4 | 41.8 | 58.4 |
| Qwen3-8B, answer q. | 45.6 | 53.1 | 29.7 | 15.0 | 68.7 | 17.0 | 49.1 | 15.6 | 17.8 | 34.6 |
| Qwen3-8B, task q. | 45.6 | 53.1 | 29.7 | 36.4 | 83.9 | 16.9 | 45.6 | 15.0 | 24.3 | 38.9 |
| Kev-8B isolated, answer q. | 45.6 | 50.2 | 32.4 | 15.0 | 77.6 | 18.4 | 43.5 | 15.3 | 24.4 | 35.8 |
| Kev-8B isolated, task q. | 45.6 | 50.2 | 32.4 | 35.9 | 84.4 | 19.5 | 42.7 | 15.8 | 31.8 | 39.8 |
| Qwen3-Reranker-8B, web instr. | 57.2 | 78.8 | 45.4 | 79.4 | 85.8 | 23.4 | 88.5 | 36.5 | 39.8 | 59.4 |
| Qwen3-Reranker-8B, task instr. | 63.9 | 81.0 | 49.3 | 82.9 | 90.2 | 26.6 | 89.6 | 37.2 | 44.7 | 62.8 |
| Qwen3.5-0.8B, answer q. | 29.6 | 45.7 | 11.0 | 6.5 | 68.8 | 5.4 | 23.2 | 9.5 | 10.0 | 23.3 |
| Kev-0.8B isolated, answer q. | 22.5 | 25.4 | 9.1 | 0.4 | 56.5 | 9.7 | 38.4 | 18.2 | 15.1 | 21.7 |
| Prism-0.8B | 50.7 | 68.7 | 38.2 | 47.7 | 81.0 | 18.8 | 81.1 | 20.4 | 34.8 | 49.0 |
| Qwen3.5-4B, answer q. | 48.2 | 58.2 | 33.7 | 16.7 | 68.6 | 17.2 | 53.3 | 15.3 | 18.4 | 36.6 |
| Kev-4B isolated, answer q. | 43.1 | 46.9 | 32.1 | 15.9 | 78.1 | 18.1 | 46.8 | 12.7 | 25.9 | 35.5 |
| Prism-4B | 55.2 | 68.0 | 41.7 | 35.8 | 83.4 | 19.9 | 71.5 | 21.2 | 36.9 | 48.2 |
| Qwen3.5-9B, answer q. | 49.0 | 59.2 | 33.2 | 29.5 | 67.6 | 18.5 | 59.5 | 15.5 | 17.9 | 38.9 |
| Kev-9B isolated, answer q. | 30.5 | 40.3 | 32.9 | 18.4 | 73.3 | 18.5 | 40.1 | 13.5 | 25.5 | 32.5 |
| Prism-9B | 55.5 | 71.1 | 42.8 | 38.0 | 81.2 | 20.8 | 74.7 | 21.6 | 38.1 | 49.3 |
| Qwen3.8-27B, answer q. | 52.7 | 65.6 | 40.9 | 44.2 | 74.4 | 20.7 | 70.5 | 17.6 | 34.5 | 46.8 |
| Kev-27B isolated, answer q. | 55.3 | 68.1 | 45.0 | 43.6 | 65.2 | 23.1 | 81.5 | 22.1 | 37.1 | 49.0 |
| Clef-Flash isolated, answer q. | 50.7 | 48.8 | 36.7 | 17.4 | 69.0 | 20.2 | 48.5 | 14.9 | 35.2 | 37.9 |

BM25 on the sampled queries vs on all test queries (the latter equals Pyserini 2CR):

| | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup |
|---|---|---|---|---|---|---|---|---|---|
| BM25, all queries | 30.5 | 63.3 | 23.6 | 39.7 | 78.9 | 14.9 | 65.1 | 16.5 | 30.2 |
| BM25, sample | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 |

### 4.3 Statistics on our per-query results

#### Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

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
| Qwen3.5-0.8B, S1Rank q. | 47.7 [40.2, 55.2] ✓ | 42.1 [35.4, 48.8] ✓ | 53.4 [48.3, 58.4] ✓ | 30.3 [25.7, 35.1] ✓ | 27.9 [23.8, 32.0] ✓ | 65.4 [58.7, 72.2] ✓ | 20.4 [17.6, 23.3] ✓ | 41.2 [36.8, 45.9] ✓ | 21.9 [17.3, 26.5] ✓ | 25.9 [23.7, 28.1] ✓ |
| Kev-0.8B joint, S1Rank q. | 35.7 [27.7, 43.5] ✓ | 32.2 [25.9, 38.8] ✓ | 38.5 [33.8, 43.3] ✓ | 19.9 [16.1, 24.0] ✓ | 18.2 [14.8, 21.5] ✓ | 45.4 [37.5, 53.5] ✓ | 18.5 [15.8, 21.4] ✓ | 20.2 [16.3, 24.1] ✓ | 9.4 [6.7, 12.3] ✓ | 14.7 [12.9, 16.5] ✓ |
| Kev-0.8B isolated, S1Rank q. | 42.8 [34.6, 51.0] ✓ | 39.8 [32.4, 47.2] ✓ | 48.2 [42.2, 54.4] ✓ | 25.9 [21.3, 30.5] ✓ | 23.8 [20.0, 27.6] ✓ | 71.8 [65.0, 78.2] ✓ | 20.9 [18.1, 23.7] ✓ | 35.9 [31.6, 40.3] ✓ | 18.0 [14.1, 22.0] ✓ | 32.2 [29.8, 34.6] ✓ |
| Qwen3.5-4B, S1Rank q. | 69.1 [61.4, 76.3] ✓ | 63.1 [56.2, 69.9] ✓ | 66.2 [60.7, 71.7] ✓ | 40.4 [35.5, 45.2] ✓ | 40.1 [35.1, 45.0] ✓ | 79.6 [74.1, 84.5] ✓ | 34.1 [30.8, 37.6] ✓ | 72.9 [68.8, 76.8] ✓ | 24.9 [19.0, 30.9] ✓ | 36.9 [34.3, 39.6] ✓ |
| Kev-4B joint, S1Rank q. | 65.5 [58.4, 72.5] ✓ | 62.9 [55.6, 69.9] ✓ | 62.4 [57.0, 67.9] ✓ | 37.7 [33.0, 42.5] ✓ | 38.3 [33.2, 43.4] ✓ | 75.3 [68.8, 81.2] ✓ | 29.3 [26.1, 32.7] ✓ | 62.4 [57.6, 67.3] ✓ | 23.7 [18.2, 29.5] ✓ | 40.7 [38.1, 43.3] ✓ |
| Kev-4B isolated, S1Rank q. | 62.6 [55.5, 69.7] ✓ | 63.4 [56.3, 70.3] ✓ | 62.0 [56.4, 67.4] ✓ | 39.9 [34.8, 45.0] ✓ | 35.4 [30.4, 40.4] ✓ | 82.6 [78.0, 87.1] ✓ | 34.1 [30.8, 37.5] ✓ | 70.7 [66.4, 74.9] ✓ | 23.0 [18.7, 27.4] ✓ | 39.7 [37.0, 42.4] ✓ |
| Qwen3.5-9B, S1Rank q. | 69.6 [62.0, 76.9] ✓ | 65.1 [58.6, 71.3] ✓ | 67.7 [62.4, 72.8] ✓ | 42.9 [37.8, 48.1] ✓ | 37.9 [32.8, 43.1] ✓ | 81.2 [76.1, 85.9] ✓ | 33.6 [30.4, 37.1] ✓ | 75.0 [70.9, 78.9] ✓ | 27.5 [21.1, 34.1] ✓ | 35.9 [33.2, 38.6] ✓ |
| Kev-9B joint, S1Rank q. | 63.1 [56.2, 69.7] ✓ | 65.3 [58.6, 71.7] ✓ | 63.6 [58.8, 68.7] ✓ | 38.9 [34.4, 43.5] ✓ | 39.1 [34.2, 44.0] ✓ | 78.2 [72.1, 83.9] ✓ | 31.6 [28.3, 35.0] ✓ | 60.8 [55.9, 65.6] ✓ | 22.6 [17.5, 28.1] ✓ | 38.5 [35.9, 41.2] ✓ |
| Kev-9B isolated, S1Rank q. | 65.6 [58.3, 72.8] ✓ | 63.4 [56.6, 70.0] ✓ | 60.8 [55.0, 66.3] ✓ | 38.6 [34.0, 43.5] ✓ | 35.4 [30.4, 40.4] ✓ | 77.7 [72.3, 82.8] ✓ | 32.8 [29.7, 36.1] ✓ | 72.6 [68.4, 76.6] ✓ | 19.8 [16.1, 23.7] ✓ | 34.1 [31.5, 36.8] ✓ |
| Clef-Flash joint, S1Rank q. | 68.8 [62.1, 75.2] ✓ | 67.2 [60.1, 73.9] ✓ | 64.4 [59.7, 69.2] ✓ | 44.2 [39.9, 48.5] ✓ | 40.6 [35.7, 45.2] ✓ | 82.2 [77.0, 87.2] ✓ | 35.1 [31.7, 38.6] ✓ | 65.3 [60.7, 69.7] ✓ | 21.5 [15.8, 27.7] ✓ | 38.8 [36.1, 41.6] ✓ |
| Clef-Flash isolated, S1Rank q. | 68.7 [61.1, 75.8] ✓ | 70.0 [63.3, 76.3] ✓ | 66.0 [60.2, 71.7] ✓ | 45.3 [40.6, 50.0] ✓ | 44.1 [39.1, 49.1] ✓ | 82.0 [76.8, 86.7] ✓ | 37.3 [33.9, 40.9] ✓ | 68.6 [64.3, 72.8] ✓ | 22.3 [17.8, 27.0] ✓ | 42.6 [39.8, 45.6] ✓ |
| Qwen3.8-27B, S1Rank q. | 71.2 [63.7, 78.2] ✓ | 69.1 [62.1, 75.8] ✓ | 68.8 [63.6, 73.8] ✓ | 46.4 [41.3, 51.5] ✓ | 44.2 [39.1, 49.2] ✓ | 82.4 [77.5, 87.0] ✓ | 37.7 [34.2, 41.4] ✓ | 78.4 [74.5, 82.0] ✓ | 30.0 [23.5, 36.5] ✓ | 45.0 [42.2, 47.9] ✓ |
| Kev-27B joint, S1Rank q. | 73.9 [67.2, 80.2] ✓ | 73.2 [66.2, 79.7] ✓ | 70.0 [65.1, 74.9] ✓ | 51.2 [46.1, 56.3] ✓ | 49.2 [43.6, 54.9] ✓ | 85.8 [81.0, 90.4] ✓ | 38.8 [35.3, 42.4] ✓ | 81.2 [77.5, 84.7] ✓ | 40.3 [33.7, 46.8] ✓ | 47.1 [44.3, 49.9] ✓ |
| Kev-27B isolated, S1Rank q. | 74.2 [67.7, 80.4] ✓ | 70.9 [63.9, 77.5] ✓ | 69.9 [65.0, 74.8] ✓ | 51.4 [46.4, 56.3] ✓ | 46.8 [41.5, 52.1] ✓ | 85.6 [81.1, 89.7] ✓ | 38.3 [34.8, 41.9] ✓ | 80.0 [76.2, 83.5] ✓ | 33.8 [27.9, 39.5] ✓ | 47.4 [44.6, 50.3] ✓ |
| Clef (27B) joint, S1Rank q. | 71.7 [64.9, 78.3] ✓ | 69.8 [63.0, 76.1] ✓ | 68.4 [63.6, 73.2] ✓ | 49.0 [44.1, 53.9] ✓ | 45.9 [40.8, 50.9] ✓ | 82.6 [77.7, 87.1] ✓ | 36.2 [32.8, 39.8] ✓ | 62.4 [57.6, 67.2] ✓ | 30.8 [24.9, 36.8] ✓ | 43.1 [40.4, 45.9] ✓ |
| Clef (27B) isolated, S1Rank q. | 69.6 [61.5, 77.0] ✓ | 69.0 [61.9, 75.7] ✓ | 66.1 [60.7, 71.3] ✓ | 44.1 [39.2, 49.0] ✓ | 42.6 [37.6, 47.5] ✓ | 83.2 [78.0, 87.9] ✓ | 37.8 [34.3, 41.4] ✓ | 71.8 [67.6, 75.9] ✓ | 33.6 [27.4, 39.8] ✓ | 44.1 [41.3, 46.9] ✓ |

Paper value inside our 95% CI: 490 of 490 cells.

#### Reproduction: the paper's paired t-tests (Holm over 10 collections)

Every test the paper released (results.csv, job = significance) whose two systems we reran, recomputed on our per-query nDCG@10 (the paper released 430 decisions in total, incl. S1Rank-question and Jev tests).

**376 of 380 test decisions agree with the paper; largest |t(ours) − t(paper)| = 0.67.** S1Rank's question: 188 of 190; paper's question: 188 of 190. The paper released 430 decisions; the rest involve systems we could not run (Jev, the authors' own fine-tunes).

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
| kev-27b-joint vs kev-27b-isolated (S1Rank's q.) | joint-vs-isolated | 1 | 1 | 0.67 |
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
| kev-9b-joint vs kev-9b-isolated (S1Rank's q.) | joint-vs-isolated | 2 | 2 | 0.06 |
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


#### Extension: the paper's comparisons on the new sets (paper's question; Δ ×100, Holm over 9 sets)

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
| ∗ reranker − Kev isolated | **+25.1** | **+30.8** | **+9.9** | **+19.6** | **+7.9** | **+2.3** | **+34.6** | **+8.1** | **+12.6** | 9/9 |
| † Kev isolated − untuned | **-18.5** | **-18.8** | -0.3 | **-11.0** | **+5.7** | -0.1 | **-19.4** | **-2.0** | **+7.6** | 7/9 |


#### Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | = | = | = | +0.7 | -8.3* | +0.1 | -0.1 | +3.8* | +0.3 |
| Qwen3-8B | = | = | = | +21.4* | +15.1* | -0.1 | -3.5* | -0.6 | +6.5* |
| Kev-0.6B isolated | = | = | = | +5.6* | +8.0* | -2.0* | -1.5 | -3.0* | +1.3* |
| Kev-8B isolated | = | = | = | +20.9* | +6.7* | +1.1* | -0.8 | +0.5 | +7.4* |
| Qwen3-Reranker-0.6B | +2.1* | +1.7* | +3.0* | +6.6* | -1.4* | +1.4* | +2.5* | +4.8* | +2.8* |
| Qwen3-Reranker-8B | +6.7* | +2.3* | +3.9* | +3.5* | +4.4* | +3.2* | +1.1* | +0.6 | +4.9* |

## 5. Further experiments (beyond the paper)

### 5.1 Task-specific wording on the paper's own BEIR sets

Task-specific wording on the paper's own BEIR sets (nDCG@10 ×100, all queries): Qwen3-Reranker with each dataset's MTEB instruction; untuned/Kev with the evidence question on SciFact (claims).

| System | COVID paper wording → task | NFC paper wording → task | SciF paper wording → task | Touché paper wording → task | DBP paper wording → task |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 86.1 → 87.8 (+1.7) | 36.3 → 36.1 (-0.2) | 76.6 → 77.3 (+0.7) | 35.8 → 43.5 (+7.8) | 42.7 → 44.7 (+2.0) |
| Qwen3-Reranker-8B | 84.0 → 86.1 (+2.1) | 37.3 → 36.6 (-0.8) | 79.9 → 80.4 (+0.5) | 43.1 → 41.3 (-1.7) | 46.2 → 48.4 (+2.3) |
| Qwen3-0.6B (SciFact: evidence q.) | – | – | 14.2 → 14.7 (+0.5) | – | – |
| Qwen3-8B (SciFact: evidence q.) | – | – | 73.3 → 70.2 (-3.1) | – | – |
| Kev-0.6B isolated (SciFact: evidence q.) | – | – | 15.4 → 20.7 (+5.3) | – | – |
| Kev-8B isolated (SciFact: evidence q.) | – | – | 69.8 → 70.3 (+0.6) | – | – |

### 5.2 Question strictness ladder and paraphrases (calibration follows the grade the question names?)

Question strictness and paraphrases (TREC DL grades: 1 related, 2 answers, 3 dedicated + exact): nDCG@10 ×100 averaged over DL19, DL20, TREC-COVID, DBPedia, and ECE on judged TREC DL pairs at grade ≥ 2 (per row, the mean over the TREC DL sets that every question of the row was run on). *answer* = the paper's question, *s1rank* = S1Rank's.

| System | related nDCG / ECE | s1rank nDCG / ECE | answer nDCG / ECE | answer_p1 nDCG / ECE | answer_p2 nDCG / ECE | exact nDCG / ECE | ECE averaged over |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 29.6 / 0.705 | 31.8 / 0.705 | 35.5 / 0.705 | 30.2 / 0.705 | 27.6 / 0.705 | 28.5 / 0.704 | DL19, DL20 |
| Kev-0.6B isolated | 39.7 / 0.569 | 35.6 / 0.579 | 36.2 / 0.503 | 35.6 / 0.619 | 30.2 / 0.657 | 39.1 / 0.466 | DL19–23 |
| Qwen3-Reranker-0.6B (instruction) | 65.8 / 0.428 | – | 65.6 / 0.511 | – | – | 66.0 / 0.381 | DL19–23 |
| Qwen3-8B (untuned) | 63.0 / 0.504 | 63.2 / 0.383 | 60.0 / 0.231 | 58.4 / 0.299 | 60.3 / 0.328 | 63.2 / 0.219 | DL19–23 |
| Kev-8B isolated | 62.8 / 0.356 | 63.5 / 0.283 | 62.9 / 0.154 | 61.5 / 0.169 | 62.1 / 0.225 | 64.4 / 0.094 | DL19–23 |
| Kev-8B joint | 52.4 / 0.215 | 51.5 / 0.200 | 51.8 / 0.109 | – | – | 49.9 / 0.123 | DL19, DL20 |
| Qwen3-Reranker-8B (instruction) | 67.9 / 0.227 | – | 67.5 / 0.257 | – | – | 68.0 / 0.203 | DL19–23 |

### 5.3 Does scale close the gap? Untuned Qwen3 judges from 0.6B to 32B

Does scale close the gap? Untuned Qwen3 models of increasing size asked the paper's question (nDCG@10 ×100), against the 0.6B/8B reranker fine-tunes.

| Untuned Qwen3, paper's question | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg7 | Avg10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | 43.4 | 32.8 | 37.6 | 22.2 | 18.0 | 50.7 | 15.2 | 14.2 | 16.7 | 15.3 | 26.9 | 26.6 |
| 1.7B | 49.1 | 42.0 | 51.7 | 27.3 | 27.6 | 70.5 | 21.2 | 51.9 | 24.2 | 19.6 | 39.8 | 38.5 |
| 4B | 68.2 | 62.7 | 61.7 | 38.1 | 36.9 | 76.8 | 31.8 | 67.8 | 25.3 | 32.9 | 52.2 | 50.2 |
| 8B | 67.3 | 63.7 | 62.0 | 38.3 | 39.0 | 77.5 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | 51.1 |
| 14B (bf16) | 68.2 | 65.5 | 63.4 | 41.1 | 41.8 | 79.6 | 34.6 | 74.5 | 27.0 | 35.0 | 54.9 | 53.1 |
| 30B-A3B MoE (bf16) | 71.0 | 66.2 | 65.1 | 43.6 | 41.7 | 80.5 | 34.4 | 69.8 | 27.0 | 36.7 | 55.1 | 53.6 |
| 32B (bf16) | 66.1 | 65.4 | 61.5 | 41.7 | 38.7 | 76.4 | 33.5 | 73.9 | 28.4 | 31.4 | 53.6 | 51.7 |
| 8B, bf16 control | 67.1 | 63.4 | 61.6 | 38.3 | 38.8 | 77.3 | 32.7 | 73.3 | 26.2 | 31.5 | 53.1 | 51.0 |
| 0.6B-Base (completion) | 34.0 | 28.0 | 36.0 | 20.2 | 16.3 | 54.1 | 18.3 | 19.9 | 17.5 | 19.6 | 27.3 | 26.4 |
| 8B-Base (completion) | 57.9 | 51.7 | 52.3 | 33.7 | 29.5 | 74.9 | 26.0 | 56.1 | 28.7 | 30.0 | 46.5 | 44.1 |
| ref: Qwen3-Reranker-0.6B | 69.5 | 64.1 | 65.2 | 46.4 | 38.7 | 86.1 | 36.3 | 76.6 | 35.8 | 42.7 | 58.7 | 56.1 |
| ref: Qwen3-Reranker-8B | 73.2 | 66.8 | 67.0 | 51.2 | 45.2 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | 59.4 |

### 5.4 Graded 0-3 relevance instead of yes/no

Binary yes/no vs graded 0-3 relevance (nDCG@10 ×100). Untuned models read the logits of the digits 0-3 after a prompt with the TREC DL grade definitions; Kev answers a Score question with the same four levels. Ranking by the expected grade; P(relevant) = P(grade ≥ 2) on TREC DL.

| System | readout | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg10 | ECE DL19-23 (P(grade ≥ 2)) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | yes/no (paper) | 43.4 | 32.8 | 37.6 | 22.2 | 18.0 | 50.7 | 15.2 | 14.2 | 16.7 | 15.3 | 26.6 | 0.750 |
| Qwen3-0.6B (untuned) | graded 0-3 | 25.1 | 19.4 | 26.6 | 14.4 | 12.5 | 44.5 | 14.4 | 6.2 | 10.4 | 9.5 | 18.3 | 0.403 |
| Qwen3-8B (untuned) | yes/no (paper) | 67.3 | 63.7 | 62.0 | 38.3 | 39.0 | 77.5 | 32.7 | 73.3 | 25.5 | 31.6 | 51.1 | 0.231 |
| Qwen3-8B (untuned) | graded 0-3 | 69.0 | 64.5 | 65.2 | 39.2 | 39.1 | 80.9 | 34.1 | 72.8 | 28.6 | 38.1 | 53.1 | 0.347 |
| Kev-0.6B isolated | yes/no (paper) | 35.3 | 30.5 | 40.1 | 22.7 | 18.9 | 56.1 | 16.5 | 15.4 | 14.1 | 23.0 | 27.3 | 0.503 |
| Kev-0.6B isolated | graded 0-3 | 41.9 | 31.4 | 37.0 | 22.7 | 22.3 | 60.4 | 17.4 | 27.7 | 17.4 | 23.0 | 30.1 | 0.147 |
| Kev-8B isolated | yes/no (paper) | 69.0 | 63.1 | 61.9 | 38.6 | 36.4 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 51.7 | 0.154 |
| Kev-8B isolated | graded 0-3 | 71.1 | 65.1 | 63.7 | 41.4 | 39.3 | 78.0 | 34.7 | 77.1 | 26.7 | 40.4 | 53.8 | 0.145 |

### 5.5 Why does joint mode collapse? (window sweep, order, position, lag)

Generated by `repro/joint_anatomy.py` from the stored per-pair outputs (scores.jsonl.gz, perquery.csv) and the shard responses (responses.jsonl.gz). Kev-0.6B and Kev-8B, the paper's question ("Does document {doc} answer the query?"), joint (all candidates of a query in one state, halved if over 64k tokens) vs isolated (one candidate per state), 7 reproduction collections, all queries.

#### (i) Joint − isolated gap vs state length and window splits

Per query: gap = joint − isolated nDCG@10 (×100); tokens/state = summed `usage.input_tokens` of the query's joint states / number of states; cands/state = candidates per state (from the shard responses). Queries without BM25 candidates (15 on NFCorpus) have no state and are left out. 95% CI: query bootstrap.

**Kev-0.6B** (1204 queries)

| tokens/state | queries | collections (queries) | cands/state | isolated | joint | gap [95% CI] | joint/isolated |
|---|---|---|---|---|---|---|---|
| <8k | 77 | NFC 76, DBP 1 | 6 | 34.4 | 31.6 | -2.8 [-4.9, -1.0] | 0.92 |
| 8-16k | 505 | DL19 43, DL20 54, NFC 13, DBP 395 | 98 | 25.0 | 10.5 | -14.6 [-16.6, -12.6] | 0.42 |
| 16-32k | 35 | COVID 6, NFC 15, SciF 10, DBP 4 | 82 | 32.7 | 16.2 | -16.5 [-21.2, -11.3] | 0.50 |
| >32k | 587 | COVID 44, NFC 204, SciF 290, Touché 49 | 97 | 15.9 | 7.4 | -8.6 [-10.6, -6.6] | 0.46 |

**Kev-8B** (1204 queries)

| tokens/state | queries | collections (queries) | cands/state | isolated | joint | gap [95% CI] | joint/isolated |
|---|---|---|---|---|---|---|---|
| <8k | 77 | NFC 76, DBP 1 | 6 | 37.1 | 37.7 | +0.6 [-0.6, +2.0] | 1.02 |
| 8-16k | 505 | DL19 43, DL20 54, NFC 13, DBP 395 | 98 | 44.2 | 40.7 | -3.5 [-5.2, -1.9] | 0.92 |
| 16-32k | 35 | COVID 6, NFC 15, SciF 10, DBP 4 | 82 | 57.3 | 42.3 | -14.9 [-25.3, -5.6] | 0.74 |
| >32k | 587 | COVID 44, NFC 204, SciF 290, Touché 49 | 97 | 54.3 | 17.8 | -36.5 [-39.6, -33.4] | 0.33 |

Per collection: median tokens/state, queries with a split state, mean gap and the within-collection Spearman ρ(tokens/state, gap).

| Collection | median tokens/state | split queries | gap 0.6B | ρ 0.6B (p) | gap 8B | ρ 8B (p) |
|---|---|---|---|---|---|---|
| DL19 | 11,083 | 0 | -12.2 | +0.19 (0.21) | -6.3 | +0.15 (0.33) |
| DL20 | 11,452 | 0 | -15.4 | -0.11 (0.42) | -7.9 | +0.08 (0.58) |
| COVID | 37,292 | 0 | -19.3 | -0.01 (0.95) | -27.5 | -0.14 (0.34) |
| NFC | 37,670 | 0 | -4.3 | -0.01 (0.89) | -14.0 | -0.47 (1.5e-18) |
| SciF | 38,536 | 0 | -10.8 | +0.25 (9.1e-06) | -51.9 | -0.25 (9.6e-06) |
| Touché | 49,035 | 36 | -8.9 | +0.12 (0.43) | -12.8 | -0.13 (0.39) |
| DBP | 11,774 | 0 | -14.7 | +0.01 (0.8) | -2.8 | -0.05 (0.29) |

Collection fixed-effects OLS of the gap (nDCG points per doubling, 95% CI): (a) on log2 tokens/state; (b) on log2 tokens/state and log2 cands/state together (NFCorpus has many queries with < 100 BM25 hits, so its short states are also small ones).

| Model | (a) tokens | (b) tokens | (b) cands |
|---|---|---|---|
| Kev-0.6B | -0.1 [-1.2, +1.1] | +7.6 [+1.1, +14.0] | -8.0 [-14.6, -1.4] |
| Kev-8B | -4.4 [-5.7, -3.0] | -14.9 [-22.5, -7.3] | +11.1 [+3.2, +18.9] |

Window splits (a state over Kev's 64k-token limit is halved). Only Touché has split queries:

| Model | Touché, 0 splits: queries, gap | ≥ 1 split: queries, gap | median tokens/state (0 / ≥ 1) |
|---|---|---|---|
| Kev-0.6B | 13, -12.2 | 36, -7.7 | 59,873 / 45,594 |
| Kev-8B | 13, -13.7 | 36, -12.5 | 59,873 / 45,594 |

#### (ii) Position: mean P(yes) by BM25 position decile

Mean over the 7 collections of each collection's mean P(yes) per decile of the BM25 rank (1-10, ..., 91-100; in joint mode also the position in the state, except in split Touché states). rel = relevant (grade ≥ 2 on DL, ≥ 1 on BEIR), non = judged non-relevant or unjudged; sep = rel − non.

| Model | Row | 1-10 | 11-20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-70 | 71-80 | 81-90 | 91-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kev-0.6B | isolated rel | 0.841 | 0.834 | 0.811 | 0.829 | 0.773 | 0.823 | 0.837 | 0.805 | 0.847 | 0.807 |
| Kev-0.6B | isolated non | 0.794 | 0.779 | 0.774 | 0.772 | 0.775 | 0.769 | 0.765 | 0.760 | 0.760 | 0.762 |
| Kev-0.6B | joint rel | 0.728 | 0.720 | 0.719 | 0.728 | 0.734 | 0.701 | 0.736 | 0.736 | 0.745 | 0.756 |
| Kev-0.6B | joint non | 0.709 | 0.705 | 0.706 | 0.718 | 0.716 | 0.720 | 0.722 | 0.725 | 0.727 | 0.743 |
| Kev-0.6B | isolated sep | +0.047 | +0.055 | +0.038 | +0.057 | -0.001 | +0.054 | +0.072 | +0.045 | +0.087 | +0.045 |
| Kev-0.6B | joint sep | +0.020 | +0.015 | +0.013 | +0.011 | +0.018 | -0.019 | +0.015 | +0.011 | +0.018 | +0.013 |
| Kev-8B | isolated rel | 0.607 | 0.515 | 0.500 | 0.477 | 0.480 | 0.493 | 0.492 | 0.458 | 0.500 | 0.449 |
| Kev-8B | isolated non | 0.229 | 0.183 | 0.162 | 0.148 | 0.138 | 0.147 | 0.127 | 0.120 | 0.114 | 0.116 |
| Kev-8B | joint rel | 0.391 | 0.306 | 0.283 | 0.298 | 0.304 | 0.294 | 0.282 | 0.269 | 0.267 | 0.249 |
| Kev-8B | joint non | 0.233 | 0.152 | 0.169 | 0.170 | 0.172 | 0.171 | 0.163 | 0.153 | 0.139 | 0.157 |
| Kev-8B | isolated sep | +0.378 | +0.332 | +0.338 | +0.330 | +0.343 | +0.346 | +0.366 | +0.337 | +0.385 | +0.333 |
| Kev-8B | joint sep | +0.158 | +0.154 | +0.115 | +0.128 | +0.132 | +0.123 | +0.119 | +0.116 | +0.128 | +0.092 |

Within-query AUC (a relevant candidate scored above a non-relevant one of the same query, pairs pooled over queries) in the first and second half of the BM25 top-100, isolated vs joint. A position effect of the joint state shows as a larger joint drop from 1-50 to 51-100 than the isolated one.

| Collection | 0.6B iso 1-50 / 51-100 | 0.6B joint 1-50 / 51-100 | 8B iso 1-50 / 51-100 | 8B joint 1-50 / 51-100 |
|---|---|---|---|---|
| DL19 | 0.635 / 0.662 | 0.489 / 0.515 | 0.868 / 0.861 | 0.844 / 0.822 |
| DL20 | 0.640 / 0.654 | 0.459 / 0.523 | 0.854 / 0.887 | 0.815 / 0.794 |
| COVID | 0.623 / 0.623 | 0.479 / 0.507 | 0.820 / 0.807 | 0.601 / 0.627 |
| NFC | 0.539 / 0.531 | 0.506 / 0.495 | 0.762 / 0.683 | 0.572 / 0.569 |
| SciF | 0.700 / 0.545 | 0.651 / 0.598 | 0.926 / 0.894 | 0.592 / 0.616 |
| Touché | 0.535 / 0.521 | 0.413 / 0.489 | 0.593 / 0.610 | 0.588 / 0.498 |
| DBP | 0.679 / 0.711 | 0.518 / 0.527 | 0.768 / 0.762 | 0.734 / 0.729 |
| mean of 7 | 0.621 / 0.607 | 0.502 / 0.522 | 0.799 / 0.786 | 0.678 / 0.665 |

#### (iii) Lag test: does the joint answer for document i come from its neighbours?

ρ(s) = per-query Spearman between the first model's P(D_i) and the second's P(D_{i+s}) (i = BM25 rank = position in the joint state; s < 0: a document earlier in the state), averaged per collection, then over the collections. 95% CI: query bootstrap within collection (1,000 resamples). The null pair are two isolated scorers (no shared state), so its ρ(±s) is what the similarity of BM25 neighbours alone produces. asym = ρ(−1) − ρ(+1). In the reversed-order runs D_{i+1} is the earlier document in the state, so a leak that follows the state order would turn asym negative.

| Pair | ρ(s=-3) | ρ(s=-2) | ρ(s=-1) | ρ(s=+0) | ρ(s=+1) | ρ(s=+2) | ρ(s=+3) | asym |
|---|---|---|---|---|---|---|---|---|
| Kev-0.6B joint vs Kev-0.6B isolated | -0.011 [-0.021, 0.000] | -0.003 [-0.013, 0.007] | 0.033 [0.021, 0.044] | 0.018 [0.008, 0.027] | 0.001 [-0.010, 0.011] | 0.002 [-0.008, 0.013] | -0.001 [-0.010, 0.008] | +0.032 [+0.023, +0.041] |
| Kev-8B joint vs Kev-8B isolated | 0.037 [0.025, 0.050] | 0.048 [0.036, 0.059] | 0.095 [0.081, 0.109] | 0.245 [0.229, 0.261] | 0.067 [0.054, 0.079] | 0.061 [0.049, 0.074] | 0.052 [0.040, 0.064] | +0.029 [+0.019, +0.038] |
| null: Kev-8B isolated vs Qwen3-8B (untuned) | 0.092 [0.080, 0.103] | 0.091 [0.079, 0.103] | 0.135 [0.121, 0.148] | 0.641 [0.629, 0.653] | 0.133 [0.120, 0.146] | 0.092 [0.080, 0.106] | 0.093 [0.080, 0.106] | +0.002 [-0.007, +0.010] |
| Kev-0.6B joint, reversed order vs Kev-0.6B isolated (3/7 sets: DL19,DL20,COVID) | 0.044 [0.021, 0.066] | 0.050 [0.027, 0.074] | 0.062 [0.039, 0.083] | 0.077 [0.056, 0.099] | 0.096 [0.073, 0.120] | 0.052 [0.030, 0.075] | 0.046 [0.023, 0.068] | -0.034 [-0.051, -0.019] |
| Kev-8B joint, reversed order vs Kev-8B isolated (3/7 sets: DL19,DL20,COVID) | 0.083 [0.060, 0.107] | 0.101 [0.078, 0.125] | 0.097 [0.074, 0.121] | 0.392 [0.363, 0.418] | 0.155 [0.131, 0.180] | 0.084 [0.060, 0.107] | 0.055 [0.030, 0.079] | -0.059 [-0.074, -0.041] |

Partial Spearman of the first model's P(D_i) with the second's P(D_{i+s}) given the second's own P(D_i): what a neighbour's isolated judgement adds beyond the document's own.

| Pair | s=-3 | s=-2 | s=-1 | s=+1 | s=+2 | s=+3 |
|---|---|---|---|---|---|---|
| Kev-0.6B joint vs Kev-0.6B isolated | -0.010 [-0.021, +0.000] | -0.003 [-0.014, +0.007] | +0.033 [+0.022, +0.043] | +0.000 [-0.010, +0.010] | +0.001 [-0.009, +0.012] | -0.001 [-0.011, +0.008] |
| Kev-8B joint vs Kev-8B isolated | +0.013 [+0.002, +0.023] | +0.026 [+0.016, +0.036] | +0.066 [+0.055, +0.078] | +0.030 [+0.020, +0.040] | +0.041 [+0.031, +0.052] | +0.027 [+0.017, +0.037] |
| null: Kev-8B isolated vs Qwen3-8B (untuned) | +0.032 [+0.023, +0.041] | +0.027 [+0.018, +0.036] | +0.042 [+0.032, +0.052] | +0.039 [+0.030, +0.048] | +0.027 [+0.017, +0.036] | +0.035 [+0.025, +0.045] |
| Kev-0.6B joint, reversed order vs Kev-0.6B isolated (3/7 sets: DL19,DL20,COVID) | +0.039 [+0.017, +0.060] | +0.047 [+0.025, +0.070] | +0.056 [+0.035, +0.075] | +0.091 [+0.070, +0.113] | +0.048 [+0.028, +0.070] | +0.041 [+0.020, +0.062] |
| Kev-8B joint, reversed order vs Kev-8B isolated (3/7 sets: DL19,DL20,COVID) | +0.048 [+0.027, +0.068] | +0.067 [+0.048, +0.089] | +0.037 [+0.018, +0.056] | +0.106 [+0.085, +0.126] | +0.047 [+0.027, +0.067] | +0.014 [-0.006, +0.033] |

Excess over the null pair on the same collections (pair − null, paired query bootstrap): ρ(0), partial ρ at s = −1 and s = +1, asym. The forward joint runs are repeated on the collections of the reversed-order runs.

| Pair | collections | Δρ(0) | Δ partial s=−1 | Δ partial s=+1 | Δ asym |
|---|---|---|---|---|---|
| Kev-0.6B joint vs Kev-0.6B isolated | all 7 | -0.623 [-0.639, -0.607] | -0.009 [-0.025, +0.005] | -0.039 [-0.053, -0.026] | +0.030 [+0.018, +0.042] |
| Kev-8B joint vs Kev-8B isolated | all 7 | -0.396 [-0.413, -0.380] | +0.024 [+0.009, +0.038] | -0.009 [-0.022, +0.004] | +0.027 [+0.014, +0.040] |
| Kev-0.6B joint vs Kev-0.6B isolated | DL19,DL20,COVID | -0.710 [-0.734, -0.685] | +0.029 [-0.000, +0.057] | -0.030 [-0.055, -0.006] | +0.057 [+0.033, +0.080] |
| Kev-0.6B joint, reversed order vs Kev-0.6B isolated | DL19,DL20,COVID | -0.670 [-0.699, -0.641] | +0.019 [-0.006, +0.043] | +0.052 [+0.024, +0.077] | -0.033 [-0.053, -0.014] |
| Kev-8B joint vs Kev-8B isolated | DL19,DL20,COVID | -0.366 [-0.394, -0.336] | +0.055 [+0.028, +0.081] | -0.008 [-0.031, +0.015] | +0.051 [+0.027, +0.075] |
| Kev-8B joint, reversed order vs Kev-8B isolated | DL19,DL20,COVID | -0.355 [-0.381, -0.331] | -0.000 [-0.025, +0.023] | +0.067 [+0.040, +0.092] | -0.058 [-0.080, -0.034] |

Per collection, ρ(−1) / ρ(0) / ρ(+1):

| Pair | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|
| Kev-0.6B joint vs Kev-0.6B isolated | 0.11 / 0.07 / 0.04 | 0.09 / 0.04 / 0.02 | -0.01 / -0.01 / -0.03 | -0.02 / -0.01 / -0.01 | 0.00 / -0.02 / -0.02 | 0.01 / 0.03 / 0.02 | 0.04 / 0.01 / -0.01 |
| Kev-8B joint vs Kev-8B isolated | 0.13 / 0.48 / 0.09 | 0.15 / 0.42 / 0.10 | 0.15 / 0.25 / 0.09 | 0.09 / 0.14 / 0.06 | 0.02 / 0.06 / 0.02 | 0.06 / 0.07 / 0.06 | 0.07 / 0.30 / 0.05 |
| null: Kev-8B isolated vs Qwen3-8B (untuned) | 0.12 / 0.73 / 0.12 | 0.16 / 0.73 / 0.16 | 0.19 / 0.78 / 0.19 | 0.15 / 0.64 / 0.16 | 0.12 / 0.47 / 0.12 | 0.10 / 0.49 / 0.08 | 0.10 / 0.65 / 0.10 |
| Kev-0.6B joint, reversed order vs Kev-0.6B isolated | 0.07 / 0.09 / 0.13 | 0.07 / 0.09 / 0.11 | 0.04 / 0.05 / 0.04 | not run | not run | not run | not run |
| Kev-8B joint, reversed order vs Kev-8B isolated | 0.11 / 0.48 / 0.19 | 0.14 / 0.49 / 0.20 | 0.04 / 0.21 / 0.08 | not run | not run | not run | not run |

#### (iv) Window sweep: nDCG@10 (×100) vs candidates per state k

k = 1 is isolated mode and k = 100 joint mode (existing runs; on SciFact restricted to the same 100 sampled queries, seed 42). rev: joint state with the candidates in reversed BM25 order.

| Model | Collection | k=1 | k=2 | k=5 | k=10 | k=25 | k=50 | k=100 | rev |
|---|---|---|---|---|---|---|---|---|---|
| Kev-0.6B | DL19 | 35.3 | 40.1 | 40.0 | 33.6 | 28.3 | 22.9 | 23.1 | 41.9 |
| Kev-0.6B | DL20 | 30.5 | 36.1 | 34.2 | 28.3 | 22.4 | 20.2 | 15.1 | 35.7 |
| Kev-0.6B | COVID | 56.1 | 45.3 | 39.6 | 39.4 | 39.9 | 36.1 | 36.8 | 55.0 |
| Kev-0.6B | SciF (s100) | 16.6 | 6.0 | 0.0 | 0.0 | 0.2 | 0.6 | 4.7 | 45.1 |
| Kev-0.6B | mean of 4 | 34.6 | 31.9 | 28.4 | 25.3 | 22.7 | 20.0 | 19.9 | 44.4 |
| Kev-8B | DL19 | 69.0 | 68.3 | 70.2 | 68.3 | 65.9 | 64.2 | 62.7 | 59.9 |
| Kev-8B | DL20 | 63.1 | 61.7 | 61.1 | 62.1 | 60.7 | 60.2 | 55.2 | 53.1 |
| Kev-8B | COVID | 80.6 | 76.6 | 79.9 | 80.5 | 76.2 | 64.1 | 53.1 | 56.3 |
| Kev-8B | SciF (s100) | 70.7 | 66.9 | 64.8 | 60.1 | 52.0 | 38.4 | 19.4 | 59.5 |
| Kev-8B | mean of 4 | 70.8 | 68.4 | 69.0 | 67.7 | 63.7 | 56.7 | 47.6 | 57.2 |

Position bias inside a state: mean per-query Spearman ρ(position in the state, P), run / isolated mode under the same positions (> 0: later candidates of a state get higher P; relevance alone makes it ≤ 0, noise 0), and in brackets the share of top-10 slots held by candidates in the last ~30% of their state (the last one for k = 2), run / isolated; with no position preference it is about 30% (50% for k = 2) minus the pull of relevance towards early BM25 ranks.

| Model | Collection | k=2 | k=5 | k=10 | k=25 | k=50 | k=100 | rev |
|---|---|---|---|---|---|---|---|---|
| Kev-0.6B | DL19 | -0.14 / -0.01 (45% / 49%) | +0.11 / +0.03 (51% / 43%) | +0.17 / +0.01 (50% / 29%) | +0.17 / -0.01 (56% / 32%) | +0.12 / -0.06 (36% / 24%) | +0.14 / -0.09 (45% / 25%) | +0.41 / +0.09 (72% / 37%) |
| Kev-0.6B | DL20 | -0.14 / +0.00 (47% / 50%) | +0.08 / -0.02 (47% / 35%) | +0.15 / -0.02 (49% / 29%) | +0.15 / -0.04 (51% / 27%) | +0.08 / -0.07 (31% / 22%) | +0.06 / -0.12 (46% / 20%) | +0.42 / +0.12 (71% / 45%) |
| Kev-0.6B | COVID | +0.32 / -0.02 (82% / 45%) | +0.56 / -0.00 (88% / 42%) | +0.54 / -0.01 (87% / 32%) | +0.41 / -0.03 (89% / 32%) | +0.37 / -0.04 (71% / 26%) | +0.59 / -0.06 (73% / 29%) | +0.62 / +0.06 (76% / 34%) |
| Kev-0.6B | SciF (s100) | +0.35 / +0.01 (91% / 50%) | +0.67 / -0.02 (88% / 37%) | +0.62 / -0.01 (91% / 30%) | +0.40 / -0.05 (90% / 29%) | +0.43 / -0.05 (79% / 26%) | +0.56 / -0.09 (78% / 27%) | +0.57 / +0.09 (80% / 37%) |
| Kev-8B | DL19 | -0.11 / +0.02 (38% / 51%) | -0.10 / -0.01 (25% / 39%) | -0.09 / -0.04 (20% / 27%) | -0.11 / -0.11 (20% / 23%) | -0.12 / -0.19 (15% / 16%) | -0.20 / -0.25 (14% / 14%) | +0.31 / +0.25 (55% / 56%) |
| Kev-8B | DL20 | -0.09 / +0.00 (39% / 51%) | -0.10 / -0.01 (26% / 36%) | -0.10 / -0.07 (19% / 24%) | -0.09 / -0.09 (21% / 20%) | -0.05 / -0.16 (20% / 16%) | -0.15 / -0.30 (22% / 11%) | +0.33 / +0.30 (52% / 60%) |
| Kev-8B | COVID | -0.13 / -0.01 (34% / 50%) | -0.08 / +0.01 (29% / 43%) | -0.04 / -0.03 (24% / 28%) | +0.01 / -0.03 (27% / 30%) | -0.06 / -0.11 (28% / 23%) | -0.26 / -0.17 (23% / 20%) | -0.05 / +0.17 (31% / 44%) |
| Kev-8B | SciF (s100) | +0.28 / +0.01 (68% / 48%) | +0.30 / -0.02 (48% / 37%) | +0.28 / -0.04 (48% / 24%) | +0.30 / -0.09 (52% / 23%) | +0.10 / -0.16 (38% / 17%) | -0.08 / -0.25 (26% / 15%) | +0.16 / +0.25 (32% / 59%) |

#### Findings

- Kev-8B degrades with the state length: gap by tokens/state <8k +0.6 (n=77, joint/isolated 1.02); 8-16k -3.5 (n=505, joint/isolated 0.92); 16-32k -14.9 (n=35, joint/isolated 0.74); >32k -36.5 (n=587, joint/isolated 0.33) (wider in every bin). It holds within collections too: -4.4 [-5.7, -3.0] nDCG points per doubling of tokens/state, -14.9 [-22.5, -7.3] at a fixed number of candidates per state. Halving at 64k does not help: the 36 split Touché queries (halves of 34-65k tokens) lose -12.5 vs -13.7 unsplit.
- Kev-0.6B is already broken at TREC DL length: gap by tokens/state <8k -2.8 (n=77, joint/isolated 0.92); 8-16k -14.6 (n=505, joint/isolated 0.42); 16-32k -16.5 (n=35, joint/isolated 0.50); >32k -8.6 (n=587, joint/isolated 0.46); within collections -0.1 [-1.2, +1.1] per doubling. Only the <8k bin is close to isolated, and it consists of NFCorpus queries with a handful of candidates (mean 6 per state), where reranking has little room. This is consistent with the ≤ 7,552-token training states the paper quotes from the Kev-0.8B/4B model cards.
- Position: Kev-0.6B favours the later candidates of a state. In joint mode its mean P rises from ranks 1-10 to 91-100 (relevant 0.728 → 0.756, non-relevant 0.709 → 0.743) while isolated it falls (non-relevant 0.794 → 0.762), and its within-query AUC is at chance (0.502 / 0.522 in positions 1-50 / 51-100, isolated 0.621 / 0.607). The window runs make it plain: with k = 5 on SciF 88% of the top-10 slots go to the last ~30% of each state (isolated 37%), ρ(position, P) +0.67 vs -0.02 isolated, nDCG@10 0.0. Reversing the candidate order, which puts the BM25 top at the end of the state, turns the bias into a BM25 prior: Kev-0.6B joint reversed DL19 41.9 (forward 23.1, isolated 35.3), DL20 35.7 (forward 15.1, isolated 30.5), COVID 55.0 (forward 36.8, isolated 56.1), SciF 45.1 (forward 4.7, isolated 16.6). Kev-8B in full joint mode keeps ρ(position, P) negative (DL19 -0.20 vs -0.25 isolated, DL20 -0.15 vs -0.30 isolated, COVID -0.26 vs -0.17 isolated, SciF -0.08 vs -0.25 isolated); its joint loss is spread over all positions (AUC 0.799 / 0.786 isolated vs 0.678 / 0.665 joint) and falls on the relevant passages (mean P in ranks 1-10 0.607 → 0.391, non-relevant 0.229 → 0.233).
- Lag test: the joint answer for D_i mostly loses D_i's own signal (ρ(0) far below the null), and what it keeps leans towards the document before it in the state. Null pair (two isolated scorers): ρ(−1) / ρ(0) / ρ(+1) = 0.135 / 0.641 / 0.133, symmetric. Kev-0.6B ρ(−1) / ρ(0) / ρ(+1) = 0.033 / 0.018 / 0.001, asymmetry ρ(−1) − ρ(+1) above the null by +0.030 [+0.018, +0.042], partial ρ with the preceding document above the null by -0.009 [-0.025, +0.005]; Kev-8B ρ(−1) / ρ(0) / ρ(+1) = 0.095 / 0.245 / 0.067, asymmetry ρ(−1) − ρ(+1) above the null by +0.027 [+0.014, +0.040], partial ρ with the preceding document above the null by +0.024 [+0.009, +0.038]. With the candidate order reversed the asymmetry changes sign, so the leak follows the order of the state, not BM25 adjacency: Kev-0.6B joint (DL19,DL20,COVID): asym excess over the null -0.033 [-0.053, -0.014] reversed vs +0.057 [+0.033, +0.080] forward; ρ with the isolated P of the document before D_i in the state vs of D_i itself: forward ρ(−1) 0.066 vs ρ(0) 0.037, reversed ρ(+1) 0.096 vs ρ(0) 0.077; Kev-8B joint (DL19,DL20,COVID): asym excess over the null -0.058 [-0.080, -0.034] reversed vs +0.051 [+0.027, +0.075] forward; ρ with the isolated P of the document before D_i in the state vs of D_i itself: forward ρ(−1) 0.142 vs ρ(0) 0.381, reversed ρ(+1) 0.155 vs ρ(0) 0.392.
- Window sweep (nDCG@10 by candidates per state; 48 of 48 sweep/rev cells finished): Kev-0.6B DL19: k=1 35.3, k=2 40.1, k=5 40.0, k=10 33.6, k=25 28.3, k=50 22.9, k=100 23.1, rev 41.9; Kev-0.6B DL20: k=1 30.5, k=2 36.1, k=5 34.2, k=10 28.3, k=25 22.4, k=50 20.2, k=100 15.1, rev 35.7; Kev-0.6B COVID: k=1 56.1, k=2 45.3, k=5 39.6, k=10 39.4, k=25 39.9, k=50 36.1, k=100 36.8, rev 55.0; Kev-0.6B SciF: k=1 16.6, k=2 6.0, k=5 0.0, k=10 0.0, k=25 0.2, k=50 0.6, k=100 4.7, rev 45.1; Kev-8B DL19: k=1 69.0, k=2 68.3, k=5 70.2, k=10 68.3, k=25 65.9, k=50 64.2, k=100 62.7, rev 59.9; Kev-8B DL20: k=1 63.1, k=2 61.7, k=5 61.1, k=10 62.1, k=25 60.7, k=50 60.2, k=100 55.2, rev 53.1; Kev-8B COVID: k=1 80.6, k=2 76.6, k=5 79.9, k=10 80.5, k=25 76.2, k=50 64.1, k=100 53.1, rev 56.3; Kev-8B SciF: k=1 70.7, k=2 66.9, k=5 64.8, k=10 60.1, k=25 52.0, k=50 38.4, k=100 19.4, rev 59.5.

### 5.6 The paper's RQ2 statistics (fixed cutoff, count) and calibration by grade

Generated by `repro/rq2_check.py` from our stored per-pair outputs and the paper's released results.csv. The paper's Table 3 reports DL19-23 means; here every number is per collection (DL19, DL20).

#### 1. Fixed cutoff p ≥ 0.5 (paper Table 3 statistics), per collection, ours vs paper

Computed with the authors' `cdm.cutoff.cutoff_analysis` (relevant = grade ≥ 2, unjudged = non-relevant, macro over judged queries). F1@.5 and Regret ×100; |S| = passages kept at p ≥ 0.5 (of 100); Count = MAE of the summed probabilities over judged passages vs the number of relevant ones. Cells: ours (paper). *largest |Δ|*: the largest difference over all 13 stored statistics (F1@0.3/0.5/0.7, oracle F1, regret, P/R@0.5, top-5/10/20 F1 in ×100 points; |S|@0.5, count MAE, count MAE incl. unjudged in passages).

**DL19**

| System | Question | F1@.5 | Regret | \|S\| | Count | oracle τ | largest \|Δ\| (statistic) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | answer | 28.3 (28.3) | 0.0 (0.0) | 100.0 (100.0) | 32.8 (32.8) | 0.999 (0.999) | 0.367 pts (topk_F1@5) |
| Qwen3-0.6B (untuned) | S1Rank | 28.3 (28.3) | 0.0 (0.0) | 100.0 (100.0) | 32.8 (32.8) | 0.998 (0.998) | 0.368 pts (topk_F1@10) |
| Kev-0.6B joint | answer | 25.4 (25.4) | 2.9 (2.9) | 91.5 (91.4) | 21.8 (21.8) | 0.254 (0.255) | 2.326 pts (cut_F1@0.7) |
| Kev-0.6B joint | S1Rank | 28.3 (28.3) | 0.1 (0.1) | 98.8 (98.8) | 25.0 (25.0) | 0.492 (0.492) | 0.000 psg (count_MAE_full) |
| Kev-0.6B isolated | answer | 29.5 (29.5) | 1.1 (1.1) | 81.7 (81.7) | 22.2 (22.2) | 0.699 (0.700) | 0.160 pts (topk_F1@20) |
| Kev-0.6B isolated | S1Rank | 29.0 (29.0) | 1.3 (1.3) | 88.7 (88.7) | 24.7 (24.7) | 0.861 (0.861) | 0.065 pts (cut_F1@oracle) |
| Qwen3-Reranker-0.6B | instr. | 43.9 (43.9) | 11.7 (11.7) | 54.9 (54.9) | 20.7 (20.7) | 0.976 (0.976) | 0.020 pts (cut_F1@oracle) |
| Qwen3-8B (untuned) | answer | 52.0 (52.0) | 2.4 (2.4) | 29.3 (29.3) | 10.3 (10.3) | 0.006 (0.006) | 0.000 psg (count_MAE) |
| Qwen3-8B (untuned) | S1Rank | 51.1 (51.1) | 2.9 (2.9) | 47.5 (47.5) | 16.6 (16.6) | 0.999 (0.999) | 0.000 psg (count_MAE_full) |
| Kev-8B joint | answer | 40.7 (40.7) | 3.6 (3.6) | 17.2 (17.2) | 9.1 (9.1) | 0.260 (0.260) | 0.000 pts (cut_regret) |
| Kev-8B joint | S1Rank | 45.6 (45.6) | 1.6 (1.6) | 39.4 (39.4) | 11.8 (11.8) | 0.728 (0.728) | 0.000 psg (count_MAE_full) |
| Kev-8B isolated | answer | 55.8 (55.8) | 0.5 (0.5) | 28.6 (28.6) | 7.8 (7.8) | 0.390 (0.390) | 0.000 psg (count_MAE_full) |
| Kev-8B isolated | S1Rank | 53.2 (53.2) | 5.2 (5.2) | 41.0 (41.0) | 13.3 (13.3) | 0.866 (0.866) | 0.000 psg (count_MAE_full) |
| Qwen3-Reranker-8B | instr. | 61.3 (61.3) | 4.3 (4.3) | 30.3 (30.3) | 10.1 (10.1) | 0.716 (0.716) | 0.060 pts (cut_R@0.5) |

**DL20**

| System | Question | F1@.5 | Regret | \|S\| | Count | oracle τ | largest \|Δ\| (statistic) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | answer | 19.1 (19.1) | 0.0 (0.0) | 100.0 (100.0) | 41.6 (41.6) | 0.999 (0.999) | 0.195 pts (topk_F1@10) |
| Qwen3-0.6B (untuned) | S1Rank | 19.1 (19.1) | 0.0 (0.0) | 100.0 (100.0) | 41.6 (41.6) | 0.999 (0.999) | 0.167 pts (topk_F1@20) |
| Kev-0.6B joint | answer | 19.1 (19.1) | 2.5 (2.5) | 98.9 (98.9) | 28.2 (28.2) | 0.655 (0.654) | 0.433 pts (topk_F1@5) |
| Kev-0.6B joint | S1Rank | 19.1 (19.1) | 2.1 (2.1) | 100.0 (100.0) | 32.7 (32.7) | 0.784 (0.784) | 0.000 pts (cut_regret) |
| Kev-0.6B isolated | answer | 20.1 (20.1) | 2.3 (2.3) | 79.4 (79.4) | 27.5 (27.5) | 0.856 (0.856) | 0.097 pts (topk_F1@20) |
| Kev-0.6B isolated | S1Rank | 19.6 (19.6) | 2.1 (2.1) | 88.9 (88.8) | 32.2 (32.2) | 0.907 (0.907) | 0.019 psg (cut_size@0.5) |
| Qwen3-Reranker-0.6B | instr. | 36.4 (36.4) | 14.1 (14.1) | 48.8 (48.8) | 24.4 (24.4) | 0.989 (0.989) | 0.003 psg (count_MAE_full) |
| Qwen3-8B (untuned) | answer | 46.4 (46.4) | 2.6 (2.6) | 22.7 (22.7) | 8.7 (8.7) | 0.994 (0.994) | 0.000 psg (count_MAE) |
| Qwen3-8B (untuned) | S1Rank | 39.1 (39.1) | 4.6 (4.6) | 42.4 (42.4) | 20.6 (20.6) | 0.999 (0.999) | 0.000 psg (count_MAE_full) |
| Kev-8B joint | answer | 38.4 (38.4) | 1.6 (1.6) | 11.8 (11.8) | 8.2 (8.2) | 0.317 (0.317) | 0.000 pts (topk_F1@20) |
| Kev-8B joint | S1Rank | 41.4 (41.4) | 3.2 (3.2) | 26.7 (26.7) | 12.7 (12.7) | 0.679 (0.679) | 0.000 psg (count_MAE_full) |
| Kev-8B isolated | answer | 52.0 (52.0) | 1.1 (1.1) | 19.0 (19.0) | 8.3 (8.3) | 0.599 (0.599) | 0.000 psg (count_MAE_full) |
| Kev-8B isolated | S1Rank | 44.7 (44.7) | 8.1 (8.1) | 30.2 (30.2) | 14.1 (14.1) | 0.921 (0.921) | 0.000 psg (count_MAE_full) |
| Qwen3-Reranker-8B | instr. | 54.4 (54.4) | 5.8 (5.8) | 23.7 (23.7) | 9.9 (9.9) | 0.783 (0.783) | 0.000 psg (count_MAE_full) |

Over the 28 matched (system, question, collection) cells, the largest differences of the Table 3 statistics are: F1@.5 0.014 pts, Regret 0.065 pts, |S| 0.047 passages, Count 0.008 passages. The largest difference of any statistic is 2.326 (cut_F1@0.7, Kev-0.6B joint answer DL19; = 1/43, one query changes its set at that cutoff).

#### 2. Calibration by relevance grade: does it follow the grade the question names?

Judged pairs only (cdm.evaluation.calibration, 15 bins). The paper scores every question at grade ≥ 2 ("answers the query"). The S1Rank question asks a looser one ("relevant ... or contains information that directly addresses it"), closer to TREC DL grade ≥ 1 ("related"). *base* = share of judged pairs at the grade; ECE ≥ 2 paper = the paper's rerank row.

**DL19**

| System | Question | mean P | base ≥1 | base ≥2 | ECE ≥1 | ECE ≥2 | ECE ≥2 paper | Brier ≥1 | Brier ≥2 | F1@.5 ≥1 | F1@.5 ≥2 | Count ≥1 | Count ≥2 | lower ECE at |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | answer | 1.000 | 0.608 | 0.375 | 0.392 | 0.625 | 0.625 | 0.392 | 0.625 | 43.6 | 28.3 | 20.6 | 32.8 | ≥1 |
| Qwen3-0.6B (untuned) | S1Rank | 1.000 | 0.608 | 0.375 | 0.392 | 0.625 | 0.625 | 0.392 | 0.625 | 43.6 | 28.3 | 20.6 | 32.8 | ≥1 |
| Kev-0.6B joint | answer | 0.739 | 0.608 | 0.375 | 0.173 | 0.395 | 0.395 | 0.255 | 0.379 | 40.4 | 25.4 | 12.6 | 21.8 | ≥1 |
| Kev-0.6B joint | S1Rank | 0.838 | 0.608 | 0.375 | 0.230 | 0.463 | 0.463 | 0.283 | 0.447 | 43.5 | 28.3 | 14.3 | 25.0 | ≥1 |
| Kev-0.6B isolated | answer | 0.769 | 0.608 | 0.375 | 0.200 | 0.408 | 0.409 | 0.265 | 0.408 | 44.2 | 29.5 | 12.7 | 22.2 | ≥1 |
| Kev-0.6B isolated | S1Rank | 0.840 | 0.608 | 0.375 | 0.250 | 0.468 | 0.468 | 0.288 | 0.461 | 44.3 | 29.0 | 14.1 | 24.7 | ≥1 |
| Qwen3-Reranker-0.6B | instr. | 0.763 | 0.608 | 0.375 | 0.186 | 0.390 | 0.390 | 0.212 | 0.381 | 64.4 | 43.9 | 10.5 | 20.7 | ≥1 |
| Qwen3-8B (untuned) | answer | 0.446 | 0.608 | 0.375 | 0.284 | 0.229 | 0.229 | 0.284 | 0.232 | 55.5 | 52.0 | 12.7 | 10.3 | ≥2 |
| Qwen3-8B (untuned) | S1Rank | 0.675 | 0.608 | 0.375 | 0.213 | 0.336 | 0.336 | 0.215 | 0.335 | 67.5 | 51.1 | 8.8 | 16.6 | ≥1 |
| Kev-8B joint | answer | 0.324 | 0.608 | 0.375 | 0.284 | 0.102 | 0.102 | 0.283 | 0.185 | 42.6 | 40.7 | 16.4 | 9.1 | ≥2 |
| Kev-8B joint | S1Rank | 0.546 | 0.608 | 0.375 | 0.115 | 0.182 | 0.182 | 0.194 | 0.223 | 57.4 | 45.6 | 8.9 | 11.8 | ≥1 |
| Kev-8B isolated | answer | 0.466 | 0.608 | 0.375 | 0.151 | 0.119 | 0.119 | 0.188 | 0.171 | 62.3 | 55.8 | 9.2 | 7.8 | ≥2 |
| Kev-8B isolated | S1Rank | 0.614 | 0.608 | 0.375 | 0.101 | 0.241 | 0.241 | 0.156 | 0.242 | 68.7 | 53.2 | 6.7 | 13.3 | ≥1 |
| Qwen3-Reranker-8B | instr. | 0.490 | 0.608 | 0.375 | 0.128 | 0.123 | 0.123 | 0.182 | 0.169 | 70.3 | 61.3 | 9.7 | 10.1 | ≥2 |

**DL20**

| System | Question | mean P | base ≥1 | base ≥2 | ECE ≥1 | ECE ≥2 | ECE ≥2 paper | Brier ≥1 | Brier ≥2 | F1@.5 ≥1 | F1@.5 ≥2 | Count ≥1 | Count ≥2 | lower ECE at |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | answer | 1.000 | 0.447 | 0.214 | 0.553 | 0.786 | 0.786 | 0.553 | 0.785 | 34.9 | 19.1 | 29.3 | 41.6 | ≥1 |
| Qwen3-0.6B (untuned) | S1Rank | 1.000 | 0.447 | 0.214 | 0.553 | 0.785 | 0.785 | 0.553 | 0.785 | 34.9 | 19.1 | 29.3 | 41.6 | ≥1 |
| Kev-0.6B joint | answer | 0.746 | 0.447 | 0.214 | 0.299 | 0.531 | 0.531 | 0.340 | 0.459 | 34.9 | 19.1 | 17.9 | 28.2 | ≥1 |
| Kev-0.6B joint | S1Rank | 0.832 | 0.447 | 0.214 | 0.385 | 0.617 | 0.617 | 0.398 | 0.554 | 34.9 | 19.1 | 21.1 | 32.7 | ≥1 |
| Kev-0.6B isolated | answer | 0.722 | 0.447 | 0.214 | 0.298 | 0.516 | 0.516 | 0.340 | 0.467 | 35.5 | 20.1 | 16.3 | 27.5 | ≥1 |
| Kev-0.6B isolated | S1Rank | 0.816 | 0.447 | 0.214 | 0.380 | 0.606 | 0.606 | 0.397 | 0.563 | 35.3 | 19.6 | 20.4 | 32.2 | ≥1 |
| Qwen3-Reranker-0.6B | instr. | 0.676 | 0.447 | 0.214 | 0.279 | 0.462 | 0.462 | 0.294 | 0.426 | 54.3 | 36.4 | 15.3 | 24.4 | ≥1 |
| Qwen3-8B (untuned) | answer | 0.358 | 0.447 | 0.214 | 0.245 | 0.222 | 0.222 | 0.251 | 0.222 | 57.1 | 46.4 | 9.4 | 8.7 | ≥2 |
| Qwen3-8B (untuned) | S1Rank | 0.602 | 0.447 | 0.214 | 0.265 | 0.401 | 0.401 | 0.266 | 0.396 | 57.5 | 39.1 | 11.1 | 20.6 | ≥1 |
| Kev-8B joint | answer | 0.238 | 0.447 | 0.214 | 0.223 | 0.116 | 0.116 | 0.272 | 0.174 | 34.3 | 38.4 | 14.3 | 8.2 | ≥2 |
| Kev-8B joint | S1Rank | 0.422 | 0.447 | 0.214 | 0.134 | 0.219 | 0.219 | 0.226 | 0.226 | 47.4 | 41.4 | 10.4 | 12.7 | ≥1 |
| Kev-8B isolated | answer | 0.330 | 0.447 | 0.214 | 0.165 | 0.127 | 0.127 | 0.205 | 0.166 | 54.4 | 52.0 | 10.1 | 8.3 | ≥2 |
| Kev-8B isolated | S1Rank | 0.475 | 0.447 | 0.214 | 0.123 | 0.261 | 0.261 | 0.191 | 0.240 | 59.8 | 44.7 | 8.3 | 14.1 | ≥1 |
| Qwen3-Reranker-8B | instr. | 0.397 | 0.447 | 0.214 | 0.117 | 0.189 | 0.188 | 0.183 | 0.177 | 64.3 | 54.4 | 8.7 | 9.9 | ≥1 |

**Matched grade (mean of DL19 and DL20).** ECE of the answer question at ≥ 2 (paper setting), of the S1Rank question at ≥ 2 (paper Table 4) and at ≥ 1 (its own grade). Δ = S1Rank@≥1 − answer@≥2 with a 95% query-bootstrap CI (1000 resamples, queries resampled within each collection).

| Model | ECE answer@≥2 | ECE S1Rank@≥2 | ECE S1Rank@≥1 | Δ (S1R@≥1 − ans@≥2) [95% CI] | Count answer@≥2 | Count S1Rank@≥2 | Count S1Rank@≥1 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.705 | 0.705 | 0.473 | -0.233 [-0.273, -0.194] | 37.2 | 37.2 | 24.9 |
| Kev-0.6B joint | 0.463 | 0.540 | 0.308 | -0.156 [-0.196, -0.110] | 25.0 | 28.8 | 17.7 |
| Kev-0.6B isolated | 0.462 | 0.537 | 0.315 | -0.147 [-0.188, -0.104] | 24.9 | 28.5 | 17.2 |
| Qwen3-8B (untuned) | 0.226 | 0.368 | 0.239 | +0.013 [-0.019, +0.046] | 9.5 | 18.6 | 9.9 |
| Kev-8B joint | 0.109 | 0.200 | 0.125 | +0.015 [-0.013, +0.044] | 8.6 | 12.2 | 9.7 |
| Kev-8B isolated | 0.123 | 0.251 | 0.112 | -0.011 [-0.039, +0.022] | 8.1 | 13.7 | 7.5 |

#### 3. RQ1 significance tests: our paired t vs the paper's (answer question, 7 collections)

`cdm.significance.paired_t` on our perquery.csv; paper = its job=significance rows (Holm over 10 collections there, so only t and the uncorrected p are comparable). Cells: t ours (paper).

| Test | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | max\|Δt\| |
|---|---|---|---|---|---|---|---|---|
| ∗ Qwen3-Reranker-0.6B − Kev-0.6B isolated | 8.36 (8.36) | 10.11 (10.10) | 9.16 (9.25) | 14.44 (14.43) | 27.89 (27.77) | 6.42 (6.47) | 15.51 (15.57) | 0.13 |
| † Kev-0.6B isolated − Qwen3-0.6B | -2.50 (-2.48) | -0.91 (-0.87) | 1.53 (1.46) | 1.81 (1.95) | 0.58 (0.68) | -1.07 (-1.11) | 7.76 (7.70) | 0.15 |
| ‡ Kev-0.6B joint − isolated | -3.12 (-3.09) | -4.87 (-4.91) | -5.77 (-5.82) | -5.80 (-5.81) | -6.29 (-6.43) | -4.05 (-4.06) | -12.68 (-12.62) | 0.13 |
| ∗ Qwen3-Reranker-8B − Kev-8B isolated | 2.13 (2.13) | 1.92 (1.92) | 1.46 (1.46) | 5.01 (5.01) | 6.03 (6.03) | 5.84 (5.84) | 7.55 (7.55) | 0.00 |
| † Kev-8B isolated − Qwen3-8B | 1.07 (1.07) | -0.32 (-0.32) | 1.86 (1.81) | 1.85 (1.85) | -2.17 (-2.17) | -0.13 (-0.13) | 9.46 (9.46) | 0.05 |
| ‡ Kev-8B joint − isolated | -2.29 (-2.29) | -2.60 (-2.60) | -8.28 (-8.28) | -10.55 (-10.55) | -21.63 (-21.63) | -5.17 (-5.17) | -2.98 (-2.98) | 0.00 |

42 tests matched; max |Δt| = 0.149; uncorrected p < 0.05 decision differs in 0 of 42.

#### Findings

- The fixed-cutoff statistics reproduce: over 28 (system, question, collection) cells on DL19/DL20 the Table 3 statistics differ from the paper's job=cutoff rows by at most F1@.5 0.014 pts, Regret 0.065 pts, |S| 0.047 and Count 0.008 passages; the largest difference of any stored statistic is 2.326 (cut_F1@0.7, Kev-0.6B joint answer DL19; = 1/43, one query changes its set at that cutoff).
- 8B, DL19/20 mean: F1@.5 Qwen3-Reranker-8B 57.9 vs Kev-8B isolated 53.9 / joint 39.5 vs untuned 49.2; Regret 5.1 vs 0.8 / 2.6; Count MAE 10.0 vs 8.1 / 8.6. The reranker keeps the better set at 0.5; the Kevs are closer to their best cutoff and count better.
- Calibration follows the grade the question names for the 8B models: in 12 of 12 8B (model, question, collection) cells the answer question has its lower ECE at ≥ 2 and the S1Rank question at ≥ 1. Kev-8B isolated (DL19/20 mean): ECE answer@≥2 0.123, S1Rank@≥2 0.251 (the paper's Table 4 comparison, about 2x worse), S1Rank@≥1 0.112; Δ(S1Rank@≥1 − answer@≥2) = -0.011 [-0.039, +0.022]. Its mean P is 0.398 with the answer question and 0.544 with S1Rank's, against base rates of 0.295 (≥ 2) and 0.527 (≥ 1). Untuned Qwen3-8B: 0.226 / 0.368 / 0.239, Δ = +0.013 [-0.019, +0.046].
- The 0.6B models say yes to most pairs (mean P 0.72-1.00); 12 of 12 of their (model, question, collection) cells have the lower ECE at ≥ 1 whatever the question, so 6 of 12 follow the named grade only because the higher base rate absorbs over-confidence. Kev-0.6B isolated: answer@≥2 0.462, S1Rank@≥2 0.537, S1Rank@≥1 0.315.
- Significance: 42 paired t-tests (∗/†/‡, answer question, 7 collections) match the paper's t within 0.149; the p < 0.05 call differs in 0.

### 5.7 Rerank depth, BM25 fusion, agreement, cost

Analyses of our stored per-pair outputs (no new model runs), by `repro/extra_analyses.py` (2026-12-03 17:10 UTC; 1090 merged configurations). nDCG@10 ×100 from the authors' `cdm.evaluation.evaluate`; fused and compared rankings break score ties by BM25 rank, depth runs keep the stored scores.

#### (a) Rerank depth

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
| Kev-0.6B joint ≈, answer q. | 30.0 | 22.8 | 19.1 | 13.7 | 9.1 | 10 | +20.9 | 9/9 |
| Kev-0.6B joint ≈, task q. | 28.9 | 22.7 | 20.2 | 15.5 | 9.8 | 10 | +19.1 | 9/9 |
| Qwen3-Reranker-0.6B, web instr. | 46.6 | 51.2 | 53.0 | 54.4 | 55.8 | 100 | +0.0 | 0/9 |
| Qwen3-Reranker-0.6B, task instr. | 47.8 | 52.8 | 55.0 | 56.7 | 58.4 | 100 | +0.0 | 1/9 |
| Qwen3-8B, answer q. | 38.1 | 37.6 | 37.1 | 35.9 | 34.6 | 10 | +3.4 | 7/9 |
| Qwen3-8B, task q. | 40.3 | 40.9 | 40.7 | 39.9 | 38.9 | 20 | +2.0 | 7/9 |
| Kev-8B isolated, answer q. | 38.8 | 38.3 | 38.0 | 37.0 | 35.8 | 10 | +3.0 | 7/9 |
| Kev-8B isolated, task q. | 40.9 | 41.8 | 41.6 | 40.7 | 39.8 | 20 | +1.9 | 7/9 |
| Qwen3-Reranker-8B, web instr. | 47.9 | 53.0 | 55.4 | 57.4 | 59.4 | 100 | +0.0 | 1/9 |
| Qwen3-Reranker-8B, task instr. | 49.4 | 55.2 | 57.9 | 60.2 | 62.8 | 100 | +0.0 | 0/9 |

Parity check: k = 100 reproduces the stored perquery.csv for all 1090 configurations (max |Δ nDCG@10| = 1.1e-16).

#### (b) Fusion with BM25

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
| Kev-0.6B joint, answer q. | 0.15 | 9.1 | 39.9 | 25.5 | 9/0 of 9 | 1/0 of 9 |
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

#### (c) Ranking agreement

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

#### (d) Cost and quality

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


#### (e) Query-bootstrap 95% CIs on the extension averages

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

#### Findings

- **Depth.** On the 7 reproduction sets, 5 of 8 systems peak before k=100: Qwen3-0.6B 42.9 at k=10 vs 26.9 at k=100 (7/7 sets peak below 100); Kev-0.6B joint 40.9 at k=10 vs 15.1 at k=100 (7/7 sets peak below 100); Kev-0.6B iso 43.4 at k=10 vs 27.3 at k=100 (7/7 sets peak below 100); Qwen3-8B 53.6 at k=30 vs 53.1 at k=100 (4/7 sets peak below 100); Kev-8B joint 44.5 at k=10 vs 36.8 at k=100 (7/7 sets peak below 100). Of these, only Qwen3-8B beats BM25 (47.7) at any depth. Peaking at k=100: QR-0.6B 50.7 → 58.7 from k=10 to 100; Kev-8B iso 50.3 → 54.3 from k=10 to 100; QR-8B 51.7 → 61.5 from k=10 to 100. Extension (14 finished rows): 10 peak before k=100, all of them untuned or Kev rows; e.g. Qwen3-8B, answer q. 38.1 at k=10 vs 34.6; Qwen3-8B, task q. 40.9 at k=20 vs 38.9; Kev-8B isolated, answer q. 38.8 at k=10 vs 35.8; Kev-8B isolated, task q. 41.8 at k=20 vs 39.8. Every Qwen3-Reranker row peaks at k=100.
- **Fusion, decision models.** On BEIR-5, fusion does not lift the 0.6B models more than 0.5 points above BM25: α* = 0.45/0.40/0.15 (Qwen3-0.6B/Kev-0.6B iso/Kev-0.6B joint), BEIR-5 fused 47.0/47.3/47.2 vs BM25 47.1 (DL19+20, in-sample: 53.7/50.7/49.4 vs 49.3), extension 39.0/39.5 vs 39.7. At 8B it helps Kev: Kev-8B iso 49.7 → 53.4 on BEIR-5 (α* = 0.75; significantly better than alone on 4/5 sets), Kev-8B joint 28.0 → 37.1 (still below BM25, significantly on 3/5); it helps the untuned Qwen3-8B too (48.1 → 53.2, α* = 0.70), so after fusion Kev-8B iso − untuned Qwen3-8B is +0.2 points on BEIR-5 (alone: +1.5); fused Kev-8B iso stays 4.7 points below Qwen3-Reranker-8B alone (58.1).
- **Fusion, rerankers and RRF.** The DL-tuned weight is α* = 0.90 (QR-0.6B) and 0.95 (QR-8B), so interpolation moves BEIR-5 by +0.6/+0.4 and the extension by -0.1/+0.2; RRF hurts them (QR-8B 58.1 → 54.9 on BEIR-5, 59.4 → 49.9 on the extension). For the untuned Qwen3-8B, interpolation and RRF both help: BEIR-5 48.1 → 53.2 fused / 52.0 RRF, extension 34.6 → 42.3 / 41.5. Interpolating the raw P(yes) instead of its min-max log-odds fails where P saturates: α*_P = 1.00 / 0.10 (Qwen3-8B / Qwen3-0.6B) and BEIR-5 48.2 / 47.1, i.e. the model alone or BM25 (48.1 / 47.1).
- **Agreement.** At 8B, Kev isolated ranks more like its untuned sibling than like Qwen3-Reranker-8B: RBO 0.516 vs 0.462 (τ 0.476 vs 0.388) on the 7 sets, closer to the untuned model on 6/7 (not on Touché); untuned ↔ reranker 0.450; extension without CQADupStack 0.515 vs 0.442. At 0.6B the three rank almost independently (RBO 0.204–0.217; random ≈ 0.10), Kev-0.6B no closer to its untuned sibling (0.204) than to the reranker (0.217).
- **Cost (H100, per query).** Frontier: Qwen3-0.6B, QR-0.6B, QR-8B. QR-0.6B needs 0.64 GPU-s and 0.34 kJ for 58.7, QR-8B 2.37 GPU-s and 1.60 kJ for 61.5; Kev-8B iso 12.56 GPU-s and 8.34 kJ (5.3× / 5.2× QR-8B) for 54.3, Kev-8B joint 29.56 GPU-s for 36.8. Untuned Qwen3-8B has the same size and fp32 weights and needs 2.18 GPU-s, so Kev's 5.8× comes from its inference path as run (kev package, LoRA), not model size.
- **Extension CIs.** The 9-set averages have 95% half-widths of ±0.6 to ±0.9 points (single sets up to ±3.7). Gaps: Qwen3-Reranker-0.6B − Kev-0.6B isolated (paper q./web instr.) +38.3 [+37.4, +39.2]; Kev-0.6B isolated − Qwen3-0.6B (paper q.) +5.2 [+4.4, +5.9]; Qwen3-0.6B: task − answer q. -0.4 [-0.9, +0.1]; Kev-0.6B isolated: task − answer q. +0.9 [+0.5, +1.4]; Qwen3-Reranker-0.6B: task − web instr. +2.6 [+2.2, +3.0]; Qwen3-Reranker-8B − Kev-8B isolated (paper q./web instr.) +23.6 [+22.7, +24.4]; Kev-8B isolated − Qwen3-8B (paper q.) +1.2 [+0.5, +1.9]; Qwen3-8B: task − answer q. +4.3 [+3.8, +4.8]; Kev-8B isolated: task − answer q. +4.0 [+3.5, +4.5]; Qwen3-Reranker-8B: task − web instr. +3.4 [+3.0, +3.8]. Only Qwen3-0.6B: task − answer q. includes 0.

### 5.8 System One vs System Two: does thinking before yes/no help? (Qwen3-8B, DL19/20)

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



All rows of our runs (incl. R@100, ECE, tokens, GPU time): `results/all_rows.csv`.
<!-- RESULTS:END -->

## What is incomplete and why

| Missing | Why | Impact |
|---|---|---|
| All Jev rows (Tables 1–4) | No TypeSafe API key. The client code is ready (`jev-1.13.0`, $0.042 per 1M input tokens). Joint + isolated with the paper's question on 10 collections would cost about $4.6, or $9.4 with S1Rank's question too (the paper's own API costs) | The closed-model comparison point (paper: Jev joint 59.1 Avg10) is taken from the paper, not rerun |
| Authors' own reranker fine-tunes (Ours-9B, Ours-27B) | Their LoRA adapters are not released | The 27B "tie" (Kev-27B 60.1 vs Ours-27B 59.6) cannot be checked; we reproduce Kev-27B and Clef only |
| Per-query / per-passage comparison with the paper | The paper's footnote promises raw outputs, but the public repo releases only per-collection aggregates (`results.csv`) | We compare per collection (CIs) and against every released significance test whose systems we reran (376 of 380 agree), not query by query |
| Table 2 literature rows (RankGPT-4, RankZephyr-7B, Set-Encoder, Laya) | The paper itself takes most of them from the literature; Set-Encoder needs a separate `transformers < 5` environment; RankZephyr and Laya were not attempted in the 12 h | Context only; bge-reranker-v2-m3 and monoT5-3B were rerun and match on TREC DL |
| Extension on full query sets | 500 seeded queries per set (100 per CQADupStack forum) to fit the time budget | BM25 on the samples is within 1–3 points of the full sets; CIs in `results/extra_analyses.md` |
| Extension coverage | Task-specific questions only for the Qwen3-0.6B/8B systems; Kev-8B joint and Clef (27B) not run on the new sets (40k-token BEIR states, too slow) | The Qwen3.5 / 27B rows use the paper's question only |
| `causal-conv1d` kernel for Qwen3.5 | Not built (no CUDA 13 toolchain); transformers' exact PyTorch fallback is used | Qwen3.5 rows still within ±0.1 Avg10 of the paper |
| System Two experiment | One model (untuned Qwen3-8B), TREC DL 2019/20 only, greedy thinking | Indicative, not general |

## 6. How to rerun

The scripts in `repro/` were written for this cluster. They hard-code the work directory
(`W=/lustre/.../hanning/cs291a_work`), this repo's path, the Slurm account (`nvr_elm_llm`), the partitions and two
excluded nodes. Edit those first. Every GPU script runs one 8-way sharded configuration list; `update_results.sh`
merges finished shards and rebuilds every table and figure.

```bash
# 0. Code: the authors' repo at the paper's commit + our patch (sharding, datasets, questions, offline loading).
git clone https://github.com/KanishkaGD/decision-rerank $W/decision-rerank
git -C $W/decision-rerank checkout c1d5442 && git -C $W/decision-rerank apply $PWD/repro/decision-rerank.patch
# 1. Environment (Python 3.12 venv at $W/venv, versions of the authors' requirements-frozen.txt, torch 2.14.1+cu126)
sbatch repro/setup_env.sbatch
#    Java: jdk4py==21.0.8.2 wheel unpacked to $W/jdk4py (JAVA_HOME in repro/env.sh), then patch Pyserini:
patch -d $W/venv/lib/python3.12/site-packages -p1 < repro/pyserini_jvm.patch
#    Qwen3.5 models need flash-linear-attention 0.5.2 in $W/pyext/fla (setup_q35.sbatch installs it)
# 2. Weights (parallel ranged downloads, linked into the HF cache at the pinned revisions; repro/fetch_repo.py, pdl.py)
#    Qwen3-0.6B, Qwen3-8B and Qwen3-Reranker-0.6B were local copies linked with repro/link_hf_cache.sh;
#    otherwise: python repro/fetch_repo.py Qwen/Qwen3-0.6B c1899de... $MODELS/Qwen3-0.6B (same for the others)
sbatch repro/setup_models.sbatch   # Kev-0.6B/8B, Qwen3-*-Base, Qwen3-Reranker-8B shards
sbatch repro/setup_q35.sbatch      # Qwen3.5, Prism, Kev-0.8B/4B/9B (+ Base), Clef-Flash, fla
sbatch repro/fetch_27b.sbatch; sbatch repro/fetch_clef.sbatch; sbatch repro/fetch_scale.sbatch
# 3. First stage (indexes prefetched with repro/prefetch_indexes.py)
sbatch -J bm25 repro/first_stage.sbatch "dl19 dl20 trec-covid nfcorpus scifact touche dbpedia"
sbatch -J bm25-ext repro/first_stage.sbatch "nq hotpotqa fiqa arguana quora scidocs fever climate-fever cqadupstack-android ..."
sbatch repro/dl2x_first_stage.sbatch   # TREC DL 2021-2023: official top-100 pools + msmarco-v2-passage texts
# 4. Reranking: 8-task 1-GPU arrays, "SYSTEM:PHRASINGS" specs x datasets ("nq:500" = seeded 500-query sample)
D10="dl19 dl20 dl21 dl22 dl23 trec-covid nfcorpus scifact touche dbpedia"
sbatch -p batch -t 04:00:00 -J qwen3 repro/rerank_shard.sbatch "qwen3-reranker-0.6b:none qwen3-0.6b-prompted-answer:none kev-0.6b-isolated:answer,s1rank kev-0.6b-joint:answer" "$D10"
sbatch -p batch -t 04:00:00 -J q35 repro/rerank_shard_q35.sbatch "qwen3.5-0.8b-prompted-answer:none prism-0.8b:none kev-0.8b-isolated:answer" "$D10"
sbatch -p batch -t 04:00:00 -J ext repro/rerank_shard.sbatch "qwen3-reranker-8b:none qwen3-reranker-8b-task:none" "$(cat repro/ext_tokens.txt)"
sbatch -J rerun repro/rerun_shards.sbatch clef-joint answer touche 1 "1 2"   # re-run single shards (e.g. after OOM)
# 5. System Two (vLLM 0.19.1 container): repro/system_two.sbatch
# 6. Merge, tables, analyses, figures, README
repro/update_results.sh
```

## 7. Status log

| Time (UTC) | Update |
|---|---|
| 2026-12-03 05:57 | Repo set up, README skeleton pushed. |
| 2026-12-03 06:35 | Background research: paper, code (`KanishkaGD/decision-rerank`), exact settings and released numbers extracted. Qwen3-Reranker-0.6B/4B/8B weights downloaded; Pyserini + Java 21 environment being installed. Jev API key not yet available. |
| 2026-12-03 07:15 | Code ready: authors' `cdm` package (commit c1d5442) + our patch (`repro/decision-rerank.patch`: query sharding across GPUs, extension datasets, task-specific questions); shard driver/merge/table scripts in `repro/`. Env (torch 2.14.1+cu126, transformers 5.19, Pyserini 2.4 + Java 21) and model downloads running on CPU nodes; BM25 and 4 GPU node jobs queued behind them. Login-node network is throttled, so downloads moved to compute nodes. |
| 2026-12-03 07:19 | Qwen3-Reranker-8B weights and Kev-0.6B adapter downloaded (parallel ranged downloads on a CPU node: ~4 GB/shard in ~3 min); torch installed, remaining Python deps installing; Kev-8B / Qwen3-Base downloads running. No results yet (BM25 and GPU jobs wait on the environment). |
| 2026-12-03 07:58 | Environment ready (torch 2.14.1+cu126, transformers 5.19.0, Pyserini 2.4.0, Kev @5e42a7a). All model weights in place (Qwen3-0.6B/8B, Qwen3-Reranker-0.6B/8B, Kev-0.6B/8B + Qwen3-0.6B/8B-Base). First BM25 attempt failed: the bundled Java 21 runtime lacks `jdk.incubator.vector`, which Pyserini requests; the option is now only added when the module exists (BM25 scores do not depend on it). Pyserini's single-stream index download was too slow (1.4 GB in 27 min), so indexes are now prefetched with parallel ranged downloads (`repro/prefetch_indexes.py`). BM25 jobs restarted; GPU jobs wait on them. |
| 2026-12-03 08:05 | **BM25 reproduces the paper exactly on all 7 collections** (e.g. DL19 50.58, DBPedia 31.80) and Pyserini 2CR on the extension sets (FiQA 23.61, ArguAna 39.70 with `--remove-query`, SCIDOCS 14.90). First reranker results: Kev-0.6B isolated DL19 35.3 / DL20 30.5 / COVID 56.1 vs paper 35.3 / 30.5 / 55.9. Smoke tests pass for Qwen3-Reranker, untuned Qwen3 and Kev (Kev needed a local-snapshot fix for offline nodes). Qwen3-Reranker-8B failed in the first node job (HF cache linked before its download finished) and was resubmitted. 13 GPU node jobs (reproduction + extension) queued or running. |
| 2026-12-03 08:16 | Extension BM25 done for all 20 sets; every nDCG@10 equals Pyserini 2CR (e.g. FEVER 65.13, Climate-FEVER 16.51, NQ 30.55, HotpotQA 63.30, Quora 78.86, CQADupStack forums 20.15–48.22). Whole-node GPU jobs waited for idle nodes, so the remaining work now runs as 1-GPU Slurm arrays (`repro/rerank_shard.sbatch`, 8 shards each): 74 GPUs busy (reproduction: untuned Qwen3, Qwen3-Reranker-0.6B/8B, Kev-0.6B/8B isolated + joint, S1Rank-question ablation; extension: all systems × answer/task questions). |
| 2026-12-03 08:18 | Qwen3-Reranker-0.6B reproduced on all 7 collections (69.5/64.1/86.1/36.3/76.6/35.8/42.7 vs paper 69.5/64.0/86.2/36.4/76.6/35.7/42.7), Kev-0.6B isolated on all 7 (avg within 0.1). All 24 finished cells have the paper's value inside our query-bootstrap 95% CI. Added `repro/analysis.py` (bootstrap CIs, the paper's paired t-tests with Holm; extension answer-vs-task tests) and `notes/slide_fact_check.md`. |
| 2026-12-03 08:25 | **Qwen3-Reranker-8B reproduces the paper exactly on all 7 collections** (avg 61.5 = paper), untuned Qwen3-0.6B within 0.2 per collection (avg 26.9 = paper), Kev-0.6B isolated avg 27.3 = paper. Kev-8B (joint/isolated), untuned Qwen3-8B, Kev-0.6B joint and the S1Rank-question ablation are running; first extension numbers in (BM25 on the samples; Qwen3-Reranker-0.6B on 8 of 9 sets). Jev rows stay pending: no TypeSafe API key. |
| 2026-12-03 08:54 | **Whole 0.6B triplet reproduced**: untuned Qwen3-0.6B 26.9, Kev-0.6B joint 15.1, Kev-0.6B isolated 27.3, Qwen3-Reranker-0.6B 58.7 (7-collection averages, all equal to the paper; every cell within 0.2). Untuned Qwen3-8B (53.1) and Qwen3-Reranker-8B (61.5) also equal the paper; S1Rank-question ablation matches for untuned 0.6B/8B and Kev-0.6B. Extension: 0.6B systems complete on all 9 sets (Qwen3-Reranker-0.6B 55.8 avg vs BM25 39.7, Kev-0.6B isolated 17.5, untuned Qwen3-0.6B 12.3); the task instruction lifts Qwen3-Reranker-0.6B to 58.4. Added Kev-0.6B joint on the extension. Still running: Kev-8B (both modes), 8B extension systems. |
| 2026-12-03 08:55 | Kev-8B isolated reproduced on all 7 collections (avg 54.3 = paper, every cell +0.0). Kev-8B joint 4/7 done (all equal to the paper so far). Running: Kev-8B joint (NFC→DBP), Kev-8B isolated S1Rank question, extension 8B systems and Kev-0.6B joint. |
| 2026-12-03 08:56 | Calibration (paper RQ2) also reproduces: ECE and Brier on the judged DL19/DL20 pairs equal the paper's to 3 decimals for all 12 finished system/question rows (one cell 0.001 off). New table `results/calibration.md`. |
| 2026-12-03 09:17 | Extension: untuned Qwen3-8B done on all 9 sets (paper's question 34.6 avg, task question 38.9: ArguAna 15.0→36.4, Quora 68.7→83.9); Kev-0.6B isolated task question 18.4 vs 17.5. Qwen3-Reranker-8B task instructions better on all 8 finished sets (e.g. NQ 57.2→63.9). BM25 on the 500-query samples is within 1–3 points of the full sets (new table). Reproduction: Kev-8B joint 5/7, Kev-8B isolated S1Rank question 6/7, all equal to the paper. |
| 2026-12-03 09:25 | Reproduction: Kev-8B isolated with the S1Rank question complete (avg 55.7 = paper); Kev-8B joint 6/7 (DBPedia running), every cell equal to the paper. Extension: Qwen3-Reranker-8B done (web instruction 59.4 avg, task instructions 62.8). The paper's comparisons hold on the new sets: reranker fine-tune > Kev isolated on 9/9 sets at 0.6B (Holm-significant) and on every finished set at 8B. Remaining: Kev-8B isolated + Kev-0.6B joint on the extension. |
| 2026-12-03 09:29 | Figures for the slides in `results/figures/` (ours vs paper scatter; triplet bars on the paper's and the new sets; task-specific wording). Started TREC DL 2021–2023 (MS MARCO v2 index download + official top-100 pools) to cover all 10 of the paper's collections. Planning further extensions. |
| 2026-12-03 09:56 | **Reproduction complete for every open-model system in scope**: Kev-8B joint 36.8 (= paper). All 4 × 2 triplet rows + the S1Rank-question ablation (4 rows) equal the paper on all 7 collections (max deviation 0.2 nDCG@10). Only Jev (no API key) is missing. MS MARCO v2 index for DL21–23 downloading (36 GB done). |
| 2026-12-03 10:11 | Extensions launched (planned by a 3-lens design workflow): DL21–23 for every system (full 10-collection Tables 1/3/4); task wording on the paper's BEIR sets; Kev joint with the S1Rank question (last missing Qwen3 rows of Table 4); a question-strictness ladder (related / answer / exact + 2 paraphrases) for calibration; joint-collapse mechanism (window sweep k = 2…50, reversed order); Qwen3.5 triplets (untuned / Kev / Prism / Clef-Flash at 0.8B, 4B, 9B) and a scale curve of untuned Qwen3 judges (1.7B–32B) — weights downloading. CPU analyses (RQ2 cutoff/count check, joint anatomy, rerank depth, fusion, agreement, cost) running in parallel. |
| 2026-12-03 10:23 | TREC DL 2021–2023 first stage reproduces the paper exactly (official top-100: 44.58 / 26.92 / 26.24). All in-scope systems now running on DL21–23. Qwen3.5 stack ready (flash-linear-attention side-install; smoke: untuned Qwen3.5-0.8B DL19 45.8 vs paper 46.0) and launched: untuned Qwen3.5-0.8B/4B/9B, Kev-0.8B/4B/9B (joint+isolated), Prism-0.8B/4B/9B, Clef-Flash on 10 collections. Scale curve (Qwen3-1.7B/4B/14B/30B-A3B/32B + Base/bf16 controls) launched. ~100 GPUs busy. |
| 2026-12-03 10:25 | Task wording on the paper's own BEIR sets done (section 5.1): MTEB instructions help Qwen3-Reranker-0.6B on 4 of 5 sets (Touché +7.8) and Qwen3-Reranker-8B on 3 of 5; the SciFact evidence question helps Kev-0.6B (+5.3) but hurts untuned Qwen3-8B (−3.1). 21 arrays (~160 GPUs) running: DL21–23, ladder, window sweep, Qwen3.5 triplets, scale curve. |
| 2026-12-03 10:53 | **Paper's full 10-collection Table 1 reproduced** for both Qwen3 triplets (DL21–23 added; Avg10 equal to the paper for all 8 rows + S1Rank-question rows) and most of the Qwen3.5 triplets (untuned Qwen3.5-0.8B/4B/9B, Prism-0.8B/4B/9B, Clef-Flash joint: Avg10 = paper; Kev-0.8B/4B/9B and Clef-Flash isolated on 5 DL sets so far, all within ±0.5). CPU analyses added (now sections 5.5–5.7, independently verified): RQ2 cutoff/count statistics and all 42 paired t-tests agree with the paper; calibration follows the grade the question names; Kev joint collapse has two mechanisms (8B: state length, −4.4 nDCG per doubling; 0.6B: bias to late state positions — reversing the order lifts DL19 from 23.1 to 41.9). |
| 2026-12-03 10:55 | Scale curve done (section 5.3, fig 6): untuned Qwen3 plateaus at 50–54 Avg10 from 4B to 32B and never reaches the 0.6B reranker (56.1); Base 8B with a completion prompt 44.1, bf16 = fp32. Ladder (5.2): for Kev-8B isolated and untuned Qwen3-8B, ECE at grade ≥ 2 falls monotonically with question strictness (Kev-8B isolated on DL19/20: related 0.328 → S1Rank 0.251 → answer 0.123 → exact 0.075) while nDCG barely moves; not monotonic for Kev-8B joint or Qwen3-Reranker-8B. Launched: ladder on DL21–23 and the paper's 27B row (untuned Qwen3.8-27B, Kev-27B joint/isolated; weights downloading). |
| 2026-12-03 11:00 | Checkpoint: 31 more configurations merged (Qwen3.5 Kev rows, ladder, window sweep); tables, analyses and figures regenerated. Running: Kev-0.8B/4B/9B (joint+isolated), Kev-8B joint S1Rank question, ladder on DL21–23, Kev-0.6B joint on the extension; 27B weights downloading. |
| 2026-12-03 11:05 | Launched the paper's 27B row (untuned Qwen3.8-27B, Kev-27B isolated + joint, bf16) and a graded-relevance extension: untuned Qwen3-0.6B/8B read the digit logits 0–3 after a prompt with the TREC DL grade definitions, and Kev-0.6B/8B answer a native Score question with the same four levels (rank by expected grade; P(relevant) = P(grade ≥ threshold)). |
| 2026-12-03 11:32 | **All Qwen3.5 rows of the paper's Table 1 reproduced** (untuned / Kev-0.8B/4B/9B joint+isolated / Clef-Flash joint+isolated / Prism-0.8B/4B/9B: every 10-collection average within ±0.1 of the paper). Untuned Qwen3.8-27B 56.5 vs paper 56.4; Kev-27B running. Ladder now on DL19–23; Kev-8B joint S1Rank question done. |
| 2026-12-03 11:34 | Statistics upgraded to the paper's 10 collections: the paper's value lies inside our query-bootstrap 95% CI in every finished cell, and **all 160 paper's-question t-test decisions released for the systems finished then (16 system pairs × 10 collections, Holm over 10) agree with ours** (max \|Δt\| 0.37). Launched the Qwen3.5 backbones (untuned, Kev isolated, Prism) and untuned Qwen3.8-27B on the 9 extension sets; a System One vs System Two (thinking) experiment for Qwen3-8B on DL19/20 is being built. |
| 2026-12-03 11:51 | System One vs System Two (section 5.8): letting untuned Qwen3-8B think before the yes/no readout (vLLM, greedy, all 9,700 DL19/20 pairs) does not help ranking (512-token budget, same pipeline: DL19 67.2 → 64.8, DL20 63.7 → 63.0, n.s.), though yes/no accuracy (75.6 → 79.0 %) and ECE improve slightly; after thinking 98 % of P(yes) are < 0.01 or > 0.99, so the score loses ranking information. |
| 2026-12-03 12:05 | **27B row**: untuned Qwen3.8-27B 56.5 (paper 56.4) and Kev-27B joint 60.1 (paper 60.1) reproduced — the paper's one decision fine-tune that beats its base; Kev-27B isolated finishing. Graded 0–3: Kev-8B Score question 53.8 vs 51.7 yes/no. Ladder ECE now over TREC DL 2019–2023 (where comparable it equals the paper's Table 4: Kev-8B isolated answer 0.154 / S1Rank 0.283, untuned Qwen3-8B 0.231 / 0.383); 'exact' is best calibrated for Kev-8B isolated (0.094), untuned Qwen3-8B and Qwen3-Reranker-8B, but not for Kev-8B joint. Draft slide content in `notes/slides_17_18.md`. |
| 2026-12-03 12:08 | Kev-27B isolated 59.0 (paper 59.0): every released-model row of Table 1 is now reproduced except the 27B Clef (downloading; runs queued). Key findings rewritten with the final reproduction numbers. |
| 2026-12-03 12:32 | Checkpoint: Clef (27B) joint + isolated running on 10 collections; extension runs for the Qwen3.5 backbones and Qwen3.8-27B mostly done (Kev-4B/9B isolated slow on the PyTorch conv fallback, will be partial). Tables regenerated. |
| 2026-12-03 13:03 | Clef (27B) isolated reproduced (Avg10 54.1 vs paper 53.9); Clef joint matches on 9 of 10 collections (within ±0.6), Touché shards ran out of GPU memory (27B bf16, 16k-token states, batch 8) and are being re-run with batch 1. Remaining: Kev-4B/9B isolated on the extension (partial). |
| 2026-12-03 13:15 | **Every released model of the paper's Table 1 reproduced**, incl. Clef (27B) joint 54.8 (= paper) after re-running the out-of-memory Touché shards with batch 1. Final checks: paper value inside our 95% CI in 330 of 330 cells; 188 of 190 released significance decisions agree (the 2 others are borderline 27B bf16 tests). |
| 2026-12-03 13:37 | Independent review of the README and slide draft (2 verifier agents, 199 claims checked): 29 issues fixed — over-generalisations (windows of 2–5 only beat isolated on DL19/20; calibration-follows-the-question only for Kev-8B isolated and untuned Qwen3-8B; S1Rank ablation only for Qwen3-0.6B/8B; task questions only for the Qwen3 systems), precise statistics wording (188/190 = all paper's-question tests of the systems we reran; ECE ≤ 0.001 except Clef 27B), unrounded deltas, System Two at the 512-token budget, scale revisions pinned (Qwen3-4B/14B/32B), the Pyserini in-place change shipped as `repro/pyserini_jvm.patch`, and a complete rerun section. |
| 2026-12-03 13:38 | Paper Table 4 (question wording) now a table of its own: the 6 Qwen3 rows equal the paper on Avg Rel./Ans., Δ and ECE Rel./Ans. Launched the S1Rank-question runs for all other backbones (Qwen3.5 untuned / Kev-0.8B/4B/9B / Clef-Flash, Qwen3.8-27B / Kev-27B / Clef) to complete Table 4. |
| 2026-12-03 14:03 | Checkpoint: Table 4 completion runs (S1Rank question for the Qwen3.5 / 27B backbones) and Kev-9B isolated on the extension running; tables regenerated. |
| 2026-12-03 14:32 | Paper Table 4 nearly complete for all backbones: 20 of 22 rows done, every 10-collection average with S1Rank's and the paper's question and their difference within ±0.3 of the paper (Clef 27B isolated the largest gap). Remaining: Kev-9B joint and Kev-27B isolated with the S1Rank question; Kev-9B isolated on the extension. |
| 2026-12-03 14:33 | Significance check extended to S1Rank-question tests: 356 of 360 released decisions agree (paper's question 188/190, S1Rank's 168/170); the 4 others are borderline. |
| 2026-12-03 15:01 | **All runs finished.** Paper Table 4 complete for every backbone (S1Rank vs paper's question: all 22 rows within ±0.3). Final checks: the paper's value lies inside our 95% CI in 490 of 490 cells (49 rows × 10 collections); 376 of 380 released significance decisions agree (188/190 per question). Extension complete for Kev-4B / Kev-9B isolated (35.5 / 32.5 avg, below their untuned bases). |
| 2026-12-03 15:04 | Last additions launched: the paper's Table 2 context rerankers (bge-reranker-v2-m3, monoT5-3B) on 10 collections, and Table 3's post-hoc calibration (temperature / Platt scaling fitted on 1,000 MS MARCO dev queries with the authors' `cdm posthoc`) for 7 rerankers. |
| 2026-12-03 15:25 | Table 2 context rerankers: bge-reranker-v2-m3 and monoT5-3B reproduce the paper's own TREC DL 2019–2023 runs to ±0.1 (the paper takes their BEIR cells from the literature; our full 10-collection reruns average 57.0 / 57.2 vs the paper's literature-mixed 56.6 / 57.5). Post-hoc calibration waits for the last 3 MS MARCO dev runs. |
| 2026-12-03 15:49 | Paper Table 3 post-hoc columns reproduced: temperature / Platt scaling of 7 rerankers fitted on 1,000 MS MARCO dev queries (authors' `cdm posthoc`) gives the paper's ECE N/T/P and F1@.5 N/P (one cell 0.1 off). With this every table of the paper (1–4) is reproduced for all released open models; only Jev (no API key) and the authors' unreleased fine-tunes are missing. |
| 2026-12-03 15:50 | Final consistency pass over the README (plan, settings for the Table 2/3 runs, statistics wording, exact deviation summary: ±0.07 for 46 of 49 rows, the rest Clef 27B). |
| 2026-12-03 15:54 | Checkpoint: no jobs running; all experiments finished, results and README final (only Jev missing: no API key). |
| 2026-12-03 16:27 | Checkpoint: Kev-27B isolated and Clef-Flash isolated on the 9 extension sets running (does the 27B decision fine-tune's advantage hold on new data?); finished sets merged. |
| 2026-12-03 16:56 | Extension, 27B: Kev-27B isolated beats untuned Qwen3.8-27B on 6 of the 8 finished new sets (e.g. FEVER 81.5 vs 70.5, HotpotQA 68.1 vs 65.6) but not on ArguAna (43.6 vs 44.2) or Quora (65.2 vs 74.4); CQADupStack forums finishing. Clef-Flash isolated on the new sets: 37.9 avg (untuned Qwen3.5-9B 38.9, Prism-9B 49.3). |
| 2026-12-03 17:10 | Last extension finished: Kev-27B isolated on the 9 new sets averages 49.0 vs 46.8 for untuned Qwen3.8-27B (better on 7 of 9) — the paper's 27B exception carries over to new data; it still trails the 0.6B Qwen3-Reranker (55.8). All experiments complete; tables, analyses and figures regenerated. |
| 2026-12-03 17:24 | Checkpoint: nothing running; results final. |
| 2026-12-03 17:38 | **Final.** All experiments finished and merged; added "What is incomplete and why". Summary: every released open model of the paper's Tables 1–4 reproduced (490/490 cells inside our 95% CI, 376/380 released significance decisions agree); the conclusion holds on 9 more BEIR sets; further experiments in section 5. |
