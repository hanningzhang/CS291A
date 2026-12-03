# CS291A · System One decision models for search

Course project by Haonan Ge, Chengxuan Qian, Hanning Zhang. Slides: `System One Decision Models for Search (1).pdf`.
This README is the running record of the experiments on slides 17–18 and is updated about every 30 minutes.

## 1. Background

A **System One decision model** answers a question about an input with a probability over a fixed set of answers
(yes/no, a grade, a choice) in one forward pass, with no generated text. Jev (TypeSafe AI, released 15 Sep 2026) is the
first commercial one; Kev (`jaredpalmer/kev-*`, Apache-2.0) is an open, Jev-like family of LoRA fine-tunes of Qwen
base models.

**Paper we reproduce:** Dinzinger, Ghosh Dastidar & Granitzer, *System One Models Are Not Better Rerankers*,
arXiv:2610.32318 (v1, 23 Oct 2026; code: https://github.com/KanishkaGD/decision-rerank, MIT).
For each Qwen backbone it compares three variants on the BM25 top-100: the **untuned** model asked zero-shot, its
**decision fine-tune** (Kev, joint and isolated mode), and its **reranker fine-tune** (Qwen3-Reranker). Claim: decision
fine-tuning never makes the better reranker. From 0.6B to 9B the reranker fine-tune wins by 5–29 nDCG@10 points, and
up to 9B decision tuning adds nothing over asking the untuned model. Closed Jev (joint, 59.1 avg) ranks about as well as
8–9B reranker fine-tunes. Summary: "If you need a reranker, fine-tune a reranker."

## 2. Plan (slides 17–18)

1. **Reproduce** the paper on 7 of its 10 collections: TREC DL 2019, DL 2020 (MS MARCO v1 passage) and five BEIR sets
   (TREC-COVID, NFCorpus, SciFact, Touché-2020, DBPedia), for BM25, Qwen3-0.6B / Qwen3-8B (untuned), Kev-0.6B / Kev-8B
   (joint + isolated), Qwen3-Reranker-0.6B / 8B, and Jev 1.13.0 (joint + isolated). We skip the 27B models, the
   authors' own fine-tunes, and DL21–23 (they need the 39 GB MS MARCO v2 index).
2. **Compare** with the paper's released numbers (`results/results.csv` of the authors' repo: one row per system ×
   collection, full precision). The paper's footnote promises per-passage outputs, but the public repo only has these
   aggregates, so we compare per collection, not per query.
3. **Extend** the pipeline to the other MTEB-R / BEIR sets: NQ, HotpotQA, FiQA-2018, ArguAna, Quora, SCIDOCS, FEVER,
   Climate-FEVER, CQADupStack (12 forums). Each model is asked both the paper's generic question and a task-specific
   one (ArguAna: counter-argument; Quora, CQADupStack: duplicate question; FEVER, Climate-FEVER: evidence; SCIDOCS:
   citation).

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
| Passage text | MS MARCO: `contents`; BEIR: `title\ntext` |
| Question (untuned + decision models) | "Does document {doc} answer the query?" (paper); S1Rank's "Is document {doc} relevant to the query? Relevant means it answers the query or contains information that directly addresses it." as the ablation |
| Untuned Qwen3-0.6B / 8B | `Qwen/Qwen3-0.6B@c1899de`, `Qwen/Qwen3-8B@b968826`; chat template, thinking off; P(yes) = softmax of the first answer token's yes/no logits; max 1024 tokens; fp32 + TF32 |
| Qwen3-Reranker-0.6B / 8B | `@e61197e`, `@77d193c`; model-card prompt with "Given a web search query, retrieve relevant passages that answer the query" for every collection; sigmoid(logit yes − logit no); max 1024 tokens; fp32 + TF32 |
| Kev-0.6B / 8B | `jaredpalmer/kev-0.6b@dece6db`, `kev-8b@c80773d` (LoRA on Qwen3-0.6B/8B-Base), `kev` package @5e42a7a, fp32; S1Rank state `{"query", "documents": {D1..Dn}}`, one yes/no (Noul) question per document; joint = all 100 in one state (split in halves if too long), isolated = one per request; ties broken by BM25 rank |
| Jev | `jev-1.13.0` via TypeSafe API, same request format; $0.042 per 1M input tokens (output free) |
| Metric | nDCG@10 with `ir_measures` 0.4.3 (graded qrels), queries with no BM25 hit count as 0 |

### Our environment (differences from the authors')

| Item | Ours | Authors |
|---|---|---|
| GPU | NVIDIA H100 80GB (8 per node, each dataset split into 8 query shards, merged before evaluation) | L40/L40S, A100, H200 |
| torch | 2.14.1+cu126 (driver 535 has no CUDA 13) | 2.14.1 (CUDA 13) |
| Python packages | transformers 5.19.0, Pyserini 2.4.0, ir_measures 0.4.3, peft 0.21.2 (their frozen versions) | same |
| Java | Temurin 21.0.8 runtime (`jdk4py`); without `jdk.incubator.vector`, so Pyserini's option for it is skipped (BM25 scores are unaffected, see BM25 row below) | OpenJDK 21 |
| Kev loading | local snapshot directory (compute nodes are offline) | Hub id |

### Extension

| Item | Setting |
|---|---|
| Datasets | BEIR test splits of NQ, HotpotQA, FiQA-2018, ArguAna, Quora, SCIDOCS, FEVER, Climate-FEVER and the 12 CQADupStack forums (MTEB-R minus MS MARCO, which TREC DL already covers) |
| First stage | same BM25 (flat); ArguAna and Quora drop the query's own document (2CR `--remove-query`) |
| Queries | seeded random sample (seed 42) of 500 queries per dataset (FiQA has 648, SCIDOCS 1,000, others more), 100 per CQADupStack forum; BM25 is reported on the same sample |
| Questions | *answer*: the paper's question for every dataset. *task*: ArguAna "Is document {doc} a counterargument to the argument in the query?"; Quora, CQADupStack "Does document {doc} ask the same question as the query?"; FEVER, Climate-FEVER "Does document {doc} contain evidence that supports or refutes the claim in the query?"; SCIDOCS "Would a paper titled as the query cite document {doc}?". Written once before any run, not tuned. |
| Qwen3-Reranker | the web-search instruction (paper setting) and, as *task*, each dataset's MTEB instruction (E5-Mistral / Qwen3-Embedding wording) |
| Kev | isolated mode only (joint collapses for small Kevs on long BEIR states, paper Sect. 5) |

## Key findings (so far)

**Reproduction (7 collections, all open-model systems in scope).**
- Every one of the 84 cells (12 system/question rows × 7 collections) equals the paper's released value within 0.2
  nDCG@10, and the paper's value lies inside our query-bootstrap 95% CI in 84 of 84 cells. Calibration (ECE, Brier on
  judged DL19/DL20 pairs) matches to 3 decimals. BM25 matches exactly (Pyserini 2CR).
- The paper's conclusions reproduce. Reranker fine-tuning beats decision fine-tuning on every collection (7-collection
  mean: Qwen3-Reranker-0.6B 58.7 vs Kev-0.6B 27.3; Qwen3-Reranker-8B 61.5 vs Kev-8B 54.3). Decision tuning adds almost
  nothing over the untuned model (Kev isolated vs untuned: +0.4 at 0.6B, +1.2 at 8B; significant only on DBPedia, as
  in the paper). Joint mode hurts both Kevs badly (−12.2 at 0.6B, −17.5 at 8B vs isolated).
- Significance markers match too. With Holm over our 7 collections, ∗ (reranker vs best Kev) is significant on 7/7 at
  0.6B and on exactly the paper's 4 collections at 8B (NFC, SciFact, Touché, DBPedia), and † only on DBPedia for both
  backbones. ‡ (joint vs isolated) is significant on all 7 for both; the paper has no ‡ on DL19/DL20 for Kev-8B (its
  Holm correction is over 10 collections).
- Not reproduced: Jev (no TypeSafe API key).

**Extension (9 more BEIR/MTEB sets, sampled).** The ranking reranker FT ≫ untuned ≈ Kev holds on the new sets
(Qwen3-Reranker beats Kev-0.6B isolated on 9/9, Holm-significant). Task-specific wording helps the 8B models
(untuned Qwen3-8B +4.3 avg; Qwen3-Reranker with MTEB instructions +2.6 at 0.6B, +3.4 at 8B) but not untuned Qwen3-0.6B. Final numbers below.

## 4. Results

<!-- RESULTS:START -->
![ours vs paper](results/figures/fig1_ours_vs_paper.png)

![triplets](results/figures/fig2_triplets.png)

![task questions](results/figures/fig3_task_questions.png)

### 4.1 Reproduction (TREC DL 2019–2023 + 5 BEIR sets; Avg7 = our original scope, Avg10 = the paper's Table 1 average)

nDCG@10 ×100 on the BM25 top-100. *paper*: the authors' released results.csv; *ours*: our rerun (in brackets: ours − paper).

| System | Source | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg7 | Avg10 | Δ Avg7 | Δ Avg10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | paper | 50.6 | 48.0 | 44.6 | 26.9 | 26.2 | 59.5 | 32.2 | 67.9 | 44.2 | 31.8 | 47.7 | 43.2 | | |
| BM25 | **ours** | 50.6 (+0.0) | 48.0 (+0.0) | 44.6 (+0.0) | 26.9 (+0.0) | 26.2 (+0.0) | 59.5 (+0.0) | 32.2 (+0.0) | 67.9 (+0.0) | 44.2 (+0.0) | 31.8 (+0.0) | 47.7 | 43.2 | +0.0 | +0.0 |
| Qwen3-0.6B (untuned) | paper | 43.3 | 32.7 | 37.7 | 22.1 | 17.9 | 50.9 | 15.1 | 14.2 | 16.8 | 15.3 | 26.9 | 26.6 | | |
| Qwen3-0.6B (untuned) | **ours** | 43.4 (+0.1) | 32.8 (+0.1) | pending | pending | pending | 50.7 (-0.2) | 15.2 (+0.1) | 14.2 (+0.1) | 16.7 (-0.1) | 15.3 (-0.0) | 26.9 | – | +0.0 |  |
| Kev-0.6B joint | paper | 23.3 | 15.1 | 20.4 | 12.8 | 12.1 | 36.8 | 12.4 | 4.5 | 5.2 | 8.4 | 15.1 | 15.1 | | |
| Kev-0.6B joint | **ours** | 23.1 (-0.2) | 15.1 (+0.0) | pending | pending | pending | 36.8 (-0.1) | 12.4 (+0.0) | 4.6 (+0.1) | 5.2 (+0.0) | 8.3 (-0.1) | 15.1 | – | -0.0 |  |
| Kev-0.6B isolated | paper | 35.3 | 30.5 | 40.1 | 22.8 | 19.0 | 55.9 | 16.5 | 15.5 | 14.1 | 22.9 | 27.3 | 27.3 | | |
| Kev-0.6B isolated | **ours** | 35.3 (-0.0) | 30.5 (-0.0) | pending | pending | pending | 56.1 (+0.1) | 16.5 (-0.0) | 15.4 (-0.1) | 14.1 (+0.0) | 23.0 (+0.0) | 27.3 | – | -0.0 |  |
| Qwen3-Reranker-0.6B | paper | 69.5 | 64.0 | 65.2 | 46.4 | 38.8 | 86.2 | 36.4 | 76.6 | 35.7 | 42.7 | 58.7 | 56.1 | | |
| Qwen3-Reranker-0.6B | **ours** | 69.5 (+0.0) | 64.1 (+0.0) | pending | pending | pending | 86.1 (-0.1) | 36.3 (-0.0) | 76.6 (+0.0) | 35.8 (+0.1) | 42.7 (-0.0) | 58.7 | – | -0.0 |  |
| Qwen3-8B (untuned) | paper | 67.3 | 63.7 | 62.0 | 38.3 | 39.0 | 77.6 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | 51.1 | | |
| Qwen3-8B (untuned) | **ours** | 67.3 (+0.0) | 63.7 (+0.0) | pending | pending | pending | 77.5 (-0.1) | 32.7 (+0.0) | 73.3 (+0.0) | 25.5 (+0.0) | 31.6 (+0.0) | 53.1 | – | -0.0 |  |
| Kev-8B joint | paper | 62.7 | 55.2 | 59.1 | 35.5 | 34.3 | 53.1 | 20.4 | 17.9 | 12.3 | 36.2 | 36.8 | 38.7 | | |
| Kev-8B joint | **ours** | 62.7 (+0.0) | 55.2 (+0.0) | pending | pending | pending | 53.1 (+0.0) | 20.4 (+0.0) | 17.9 (+0.0) | 12.3 (+0.0) | 36.2 (+0.0) | 36.8 | – | +0.0 |  |
| Kev-8B isolated | paper | 69.0 | 63.1 | 61.9 | 38.6 | 36.4 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 54.3 | 51.7 | | |
| Kev-8B isolated | **ours** | 69.0 (+0.0) | 63.1 (+0.0) | pending | pending | pending | 80.6 (+0.0) | 33.8 (+0.0) | 69.8 (+0.0) | 25.2 (+0.0) | 39.0 (+0.0) | 54.3 | – | +0.0 |  |
| Qwen3-Reranker-8B | paper | 73.2 | 66.8 | 67.0 | 51.2 | 45.2 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | 59.4 | | |
| Qwen3-Reranker-8B | **ours** | 73.2 (+0.0) | 66.8 (+0.0) | pending | pending | pending | 84.0 (+0.0) | 37.3 (+0.0) | 79.9 (+0.0) | 43.1 (+0.0) | 46.2 (+0.0) | 61.5 | – | +0.0 |  |
| Qwen3.5-0.8B (untuned) | paper | 46.0 | 41.2 | 52.1 | 28.1 | 27.9 | 59.2 | 18.3 | 27.0 | 16.4 | 22.3 | 32.9 | 33.9 | | |
| Qwen3.5-0.8B (untuned) | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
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
| Qwen3-0.6B (untuned), S1Rank q. | **ours** | 32.5 (-0.1) | 30.1 (-0.1) | pending | pending | pending | 50.5 (+0.2) | 16.2 (-0.0) | 18.7 (-0.1) | 11.5 (+0.0) | 14.2 (-0.1) | 24.8 | – | -0.0 |  |
| Kev-0.6B joint, S1Rank q. | paper | 18.4 | 13.9 | 19.1 | 12.3 | 11.0 | 34.0 | 12.0 | 1.1 | 4.5 | 6.1 | 12.9 | 13.2 | | |
| Kev-0.6B joint, S1Rank q. | **ours** | 18.4 (+0.0) | 13.9 (+0.0) | pending | pending | pending | 34.0 (+0.0) | pending | pending | pending | pending | – | – |  |  |
| Kev-0.6B isolated, S1Rank q. | paper | 33.4 | 29.3 | 39.8 | 22.5 | 18.8 | 58.2 | 17.0 | 16.2 | 13.0 | 21.5 | 26.9 | 27.0 | | |
| Kev-0.6B isolated, S1Rank q. | **ours** | 33.4 (+0.0) | 29.3 (-0.0) | pending | pending | pending | 58.2 (+0.0) | 16.9 (-0.0) | 16.2 (-0.0) | 13.0 (-0.0) | 21.5 (+0.0) | 26.9 | – | -0.0 |  |
| Qwen3-8B (untuned), S1Rank q. | paper | 70.4 | 64.9 | 65.8 | 41.4 | 42.1 | 80.2 | 34.1 | 72.8 | 24.0 | 37.1 | 54.8 | 53.3 | | |
| Qwen3-8B (untuned), S1Rank q. | **ours** | 70.4 (+0.0) | 64.9 (+0.0) | pending | pending | pending | 80.2 (+0.0) | 34.1 (+0.0) | 72.8 (+0.0) | 24.0 (-0.0) | 37.1 (-0.0) | 54.8 | – | -0.0 |  |
| Kev-8B joint, S1Rank q. | paper | 63.4 | 57.7 | 60.1 | 37.5 | 35.7 | 48.2 | 19.8 | 19.2 | 9.7 | 36.7 | 36.4 | 38.8 | | |
| Kev-8B joint, S1Rank q. | **ours** | 63.4 (+0.0) | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |
| Kev-8B isolated, S1Rank q. | paper | 71.2 | 62.1 | 61.4 | 38.6 | 37.6 | 80.8 | 35.2 | 73.9 | 26.5 | 40.0 | 55.7 | 52.7 | | |
| Kev-8B isolated, S1Rank q. | **ours** | 71.2 (+0.0) | 62.1 (+0.0) | pending | pending | pending | 80.8 (+0.0) | 35.2 (+0.0) | 73.9 (+0.0) | 26.5 (+0.0) | 40.0 (+0.0) | 55.7 | – | +0.0 |  |
| Jev joint, S1Rank q. | paper | 73.3 | 71.4 | 72.2 | 50.0 | 46.8 | 85.0 | 38.2 | 81.0 | 39.9 | 46.8 | 62.2 | 60.5 | | |
| Jev joint, S1Rank q. | **ours** | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | – | – |  |  |

#### Calibration (RQ2 metrics)

Calibration of P(relevant) on the judged pairs of TREC DL (relevant = grade >= 2): expected calibration error (15 bins) and Brier score, per collection (the paper's Table 3 averages DL19-23).

| System | ECE DL19 paper / ours | ECE DL20 paper / ours | ECE DL21 paper / ours | ECE DL22 paper / ours | ECE DL23 paper / ours | ECE DL19-23 mean paper / ours | Brier DL19-23 mean paper / ours |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | 0.625 / 0.625 | 0.786 / 0.786 | 0.684 / – | 0.843 / – | 0.812 / – | 0.750 / pending | 0.750 / pending |
| Kev-0.6B joint | 0.395 / 0.395 | 0.531 / 0.531 | 0.450 / – | 0.584 / – | 0.554 / – | 0.503 / pending | 0.441 / pending |
| Kev-0.6B isolated | 0.409 / 0.408 | 0.516 / 0.516 | 0.453 / – | 0.574 / – | 0.562 / – | 0.503 / pending | 0.463 / pending |
| Qwen3-Reranker-0.6B | 0.390 / 0.390 | 0.462 / 0.462 | 0.542 / – | 0.572 / – | 0.589 / – | 0.511 / pending | 0.481 / pending |
| Qwen3-8B (untuned) | 0.229 / 0.229 | 0.222 / 0.222 | 0.262 / – | 0.182 / – | 0.261 / – | 0.231 / pending | 0.233 / pending |
| Kev-8B joint | 0.102 / 0.102 | 0.116 / 0.116 | 0.133 / – | 0.076 / – | 0.137 / – | 0.113 / pending | 0.177 / pending |
| Kev-8B isolated | 0.119 / 0.119 | 0.127 / 0.127 | 0.175 / – | 0.142 / – | 0.207 / – | 0.154 / pending | 0.191 / pending |
| Qwen3-Reranker-8B | 0.123 / 0.123 | 0.188 / 0.189 | 0.309 / – | 0.298 / – | 0.365 / – | 0.257 / pending | 0.238 / pending |
| Qwen3-0.6B (untuned), S1Rank q. | 0.625 / 0.625 | 0.785 / 0.785 | 0.684 / – | 0.843 / – | 0.812 / – | 0.750 / pending | 0.750 / pending |
| Kev-0.6B joint, S1Rank q. | 0.463 / 0.463 | 0.617 / 0.617 | 0.542 / – | 0.682 / – | 0.653 / – | 0.591 / pending | 0.539 / pending |
| Kev-0.6B isolated, S1Rank q. | 0.468 / 0.468 | 0.606 / 0.606 | 0.531 / – | 0.655 / – | 0.637 / – | 0.579 / pending | 0.543 / pending |
| Qwen3-8B (untuned), S1Rank q. | 0.336 / 0.336 | 0.401 / 0.401 | 0.399 / – | 0.364 / – | 0.416 / – | 0.383 / pending | 0.380 / pending |
| Kev-8B joint, S1Rank q. | 0.182 / 0.182 | 0.219 / – | 0.263 / – | 0.256 / – | 0.293 / – | 0.243 / pending | 0.248 / pending |
| Kev-8B isolated, S1Rank q. | 0.241 / 0.241 | 0.261 / 0.261 | 0.306 / – | 0.276 / – | 0.332 / – | 0.283 / pending | 0.269 / pending |

### 4.2 Extension (other MTEB-R / BEIR sets, sampled queries)

nDCG@10 ×100 on the BM25 top-100 (sampled queries where noted in the README).

| System | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 | 39.7 |
| Qwen3-0.6B, answer q. | 16.1 | 22.2 | 7.6 | 6.2 | 41.8 | 4.2 | 6.5 | 1.5 | 4.7 | 12.3 |
| Qwen3-0.6B, task q. | 16.1 | 22.2 | 7.6 | 6.9 | 33.5 | 4.3 | 6.4 | 5.3 | 5.0 | 11.9 |
| Kev-0.6B isolated, answer q. | 19.4 | 24.4 | 7.3 | 0.6 | 62.1 | 7.6 | 17.1 | 7.6 | 11.4 | 17.5 |
| Kev-0.6B isolated, task q. | 19.4 | 24.4 | 7.3 | 6.3 | 70.1 | 5.6 | 15.6 | 4.6 | 12.8 | 18.4 |
| Kev-0.6B joint, answer q. | 5.3 | 4.6 | 2.2 | 1.7 | 58.3 | 2.2 | – | 1.1 | – | – |
| Kev-0.6B joint, task q. | 5.3 | 4.6 | 2.2 | 2.1 | 54.7 | 2.5 | 11.1 | 3.7 | – | – |
| Qwen3-Reranker-0.6B, web instr. | 51.1 | 77.6 | 39.5 | 68.9 | 88.3 | 20.2 | 86.0 | 31.6 | 39.0 | 55.8 |
| Qwen3-Reranker-0.6B, task instr. | 53.2 | 79.3 | 42.6 | 75.5 | 86.9 | 21.5 | 88.5 | 36.4 | 41.8 | 58.4 |
| Qwen3-8B, answer q. | 45.6 | 53.1 | 29.7 | 15.0 | 68.7 | 17.0 | 49.1 | 15.6 | 17.8 | 34.6 |
| Qwen3-8B, task q. | 45.6 | 53.1 | 29.7 | 36.4 | 83.9 | 16.9 | 45.6 | 15.0 | 24.3 | 38.9 |
| Kev-8B isolated, answer q. | 45.6 | 50.2 | 32.4 | 15.0 | 77.6 | 18.4 | 43.5 | 15.3 | – | – |
| Kev-8B isolated, task q. | 45.6 | 50.2 | 32.4 | 35.9 | 84.4 | 19.5 | 42.7 | 15.8 | 31.8 | 39.8 |
| Qwen3-Reranker-8B, web instr. | 57.2 | 78.8 | 45.4 | 79.4 | 85.8 | 23.4 | 88.5 | 36.5 | 39.8 | 59.4 |
| Qwen3-Reranker-8B, task instr. | 63.9 | 81.0 | 49.3 | 82.9 | 90.2 | 26.6 | 89.6 | 37.2 | 44.7 | 62.8 |

BM25 on the sampled queries vs on all test queries (the latter equals Pyserini 2CR):

| | NQ | HotpotQA | FiQA | ArguAna | Quora | SCIDOCS | FEVER | C-FEVER | CQADup |
|---|---|---|---|---|---|---|---|---|---|
| BM25, all queries | 30.5 | 63.3 | 23.6 | 39.7 | 78.9 | 14.9 | 65.1 | 16.5 | 30.2 |
| BM25, sample | 31.6 | 62.9 | 22.6 | 38.0 | 78.4 | 15.3 | 62.4 | 16.1 | 30.1 |

### 4.3 Statistics on our per-query results

#### Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI

| System | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 43.4 [36.5, 50.3] ✓ | 32.8 [26.4, 39.2] ✓ | 50.7 [43.2, 58.4] ✓ | 15.2 [12.7, 17.8] ✓ | 14.2 [11.3, 17.3] ✓ | 16.7 [12.5, 21.1] ✓ | 15.3 [13.5, 17.1] ✓ |
| Kev-0.6B joint | 23.1 [16.3, 30.4] ✓ | 15.1 [10.7, 20.1] ✓ | 36.8 [30.0, 43.7] ✓ | 12.4 [10.1, 14.8] ✓ | 4.6 [3.2, 6.1] ✓ | 5.2 [2.8, 8.3] ✓ | 8.3 [7.0, 9.7] ✓ |
| Kev-0.6B isolated | 35.3 [27.0, 43.8] ✓ | 30.5 [23.7, 37.4] ✓ | 56.1 [48.3, 63.8] ✓ | 16.5 [13.9, 19.2] ✓ | 15.4 [12.4, 18.5] ✓ | 14.1 [10.3, 18.0] ✓ | 23.0 [20.8, 25.3] ✓ |
| Qwen3-Reranker-0.6B | 69.5 [62.6, 76.1] ✓ | 64.1 [57.3, 70.5] ✓ | 86.1 [80.9, 90.8] ✓ | 36.3 [32.9, 39.9] ✓ | 76.6 [72.7, 80.4] ✓ | 35.8 [29.5, 41.9] ✓ | 42.7 [40.2, 45.3] ✓ |
| Qwen3-8B | 67.3 [59.1, 75.2] ✓ | 63.7 [57.1, 70.0] ✓ | 77.5 [72.6, 82.2] ✓ | 32.7 [29.6, 36.0] ✓ | 73.3 [69.0, 77.4] ✓ | 25.5 [19.3, 31.7] ✓ | 31.6 [29.1, 34.1] ✓ |
| Kev-8B joint | 62.7 [55.2, 69.7] ✓ | 55.2 [47.5, 62.6] ✓ | 53.1 [45.7, 60.6] ✓ | 20.4 [17.5, 23.3] ✓ | 17.9 [14.7, 21.3] ✓ | 12.3 [8.8, 16.2] ✓ | 36.2 [33.6, 38.9] ✓ |
| Kev-8B isolated | 69.0 [61.9, 75.8] ✓ | 63.1 [56.3, 69.7] ✓ | 80.6 [75.2, 85.7] ✓ | 33.8 [30.4, 37.2] ✓ | 69.8 [65.3, 74.1] ✓ | 25.2 [20.3, 30.1] ✓ | 39.0 [36.3, 41.8] ✓ |
| Qwen3-Reranker-8B | 73.2 [66.4, 79.6] ✓ | 66.8 [60.3, 72.9] ✓ | 84.0 [78.7, 88.9] ✓ | 37.3 [33.9, 40.9] ✓ | 79.9 [76.2, 83.4] ✓ | 43.1 [36.3, 49.7] ✓ | 46.2 [43.5, 48.9] ✓ |
| Qwen3-0.6B, S1Rank q. | 32.5 [26.4, 39.2] ✓ | 30.1 [24.2, 36.1] ✓ | 50.5 [43.6, 57.6] ✓ | 16.2 [13.6, 19.0] ✓ | 18.7 [15.3, 22.2] ✓ | 11.5 [8.2, 15.1] ✓ | 14.2 [12.5, 15.9] ✓ |
| Qwen3-8B, S1Rank q. | 70.4 [62.8, 77.6] ✓ | 64.9 [58.4, 71.1] ✓ | 80.2 [75.5, 84.9] ✓ | 34.1 [30.8, 37.6] ✓ | 72.8 [68.6, 76.9] ✓ | 24.0 [18.4, 29.7] ✓ | 37.1 [34.5, 39.8] ✓ |
| Kev-0.6B isolated, S1Rank q. | 33.4 [25.0, 42.1] ✓ | 29.3 [22.8, 35.9] ✓ | 58.2 [50.9, 65.3] ✓ | 16.9 [14.2, 19.7] ✓ | 16.2 [13.1, 19.4] ✓ | 13.0 [9.6, 16.5] ✓ | 21.5 [19.3, 23.7] ✓ |
| Kev-8B isolated, S1Rank q. | 71.2 [64.3, 77.8] ✓ | 62.1 [55.0, 69.0] ✓ | 80.8 [75.7, 85.6] ✓ | 35.2 [31.8, 38.7] ✓ | 73.9 [69.8, 78.0] ✓ | 26.5 [21.6, 31.5] ✓ | 40.0 [37.3, 42.9] ✓ |

Paper value inside our 95% CI: 84 of 84 cells.

#### Reproduction: paired t-tests per backbone (Holm over 7 collections, α = 0.05)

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
| ‡ Kev joint − isolated | **-6.3** | **-7.9** | **-27.5** | **-13.3** | **-51.9** | **-12.8** | **-2.8** | 7/7 |


#### Extension: the paper's comparisons on the new sets (paper's question; Δ ×100, Holm over 9 sets)

**Qwen3-0.6B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+31.7** | **+53.2** | **+32.2** | **+68.3** | **+26.2** | **+12.6** | **+68.9** | **+24.0** | **+27.6** | 9/9 |
| † Kev isolated − untuned | +3.3 | +2.2 | -0.3 | **-5.6** | **+20.3** | **+3.4** | **+10.6** | **+6.1** | **+6.8** | 6/9 |
| ‡ Kev joint − isolated | **-14.2** | **-19.8** | **-5.1** | **+1.1** | **-3.8** | **-5.3** | – | **-6.5** | – | 7/7 |

**Qwen3-8B**

| Test | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| ∗ reranker − Kev isolated | **+11.6** | **+28.5** | **+13.1** | **+64.5** | **+8.2** | **+4.9** | **+45.0** | **+21.2** | – | 8/8 |
| † Kev isolated − untuned | +0.0 | **-2.9** | **+2.7** | -0.1 | **+8.9** | **+1.4** | **-5.6** | -0.3 | – | 5/8 |


#### Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)

Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based systems) are omitted. * = p < 0.05 (uncorrected).

| System | nq | hotpotqa | fiqa | arguana | quora | scidocs | fever | climate-fever | cqadupstack |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | = | = | = | +0.7 | -8.3* | +0.1 | -0.1 | +3.8* | +0.3 |
| Qwen3-8B | = | = | = | +21.4* | +15.1* | -0.1 | -3.5* | -0.6 | +6.5* |
| Kev-0.6B isolated | = | = | = | +5.6* | +8.0* | -2.0* | -1.5 | -3.0* | +1.3* |
| Kev-8B isolated | = | = | = | +20.9* | +6.7* | +1.1* | -0.8 | +0.5 | – |
| Qwen3-Reranker-0.6B | +2.1* | +1.7* | +3.0* | +6.6* | -1.4* | +1.4* | +2.5* | +4.8* | +2.8* |
| Qwen3-Reranker-8B | +6.7* | +2.3* | +3.9* | +3.5* | +4.4* | +3.2* | +1.1* | +0.6 | +4.9* |

## 5. Further experiments (beyond the paper)

### 5.1 Task-specific wording on the paper's own BEIR sets

Task-specific wording on the paper's own BEIR sets (nDCG@10 ×100, all queries): Qwen3-Reranker with each dataset's MTEB instruction; untuned/Kev with the evidence question on SciFact (claims).

| System | COVID paper wording → task | NFC paper wording → task | SciF paper wording → task | Touché paper wording → task | DBP paper wording → task |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 86.1 → 87.8 (+1.7) | 36.3 → 36.1 (-0.2) | 76.6 → 77.3 (+0.7) | 35.8 → 43.5 (+7.8) | 42.7 → 44.7 (+2.0) |
| Qwen3-Reranker-8B | 84.0 → 86.1 (+2.1) | – | – | – | – |
| Qwen3-0.6B (SciFact: evidence q.) | – | – | 14.2 → 14.7 (+0.5) | – | – |
| Qwen3-8B (SciFact: evidence q.) | – | – | 73.3 → 70.2 (-3.1) | – | – |

### 5.2 Question strictness ladder and paraphrases (calibration follows the grade the question names?)

Question strictness and paraphrases (TREC DL grades: 1 related, 2 answers, 3 dedicated + exact): nDCG@10 ×100 averaged over DL19, DL20, TREC-COVID, DBPedia, and ECE on judged DL19/DL20 pairs at grade ≥ 2. *answer* = the paper's question, *s1rank* = S1Rank's.

| System | related nDCG / ECE | s1rank nDCG / ECE | answer nDCG / ECE | answer_p1 nDCG / ECE | answer_p2 nDCG / ECE | exact nDCG / ECE |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (untuned) | – | 31.8 / 0.705 | 35.5 / 0.705 | – | – | – |
| Kev-0.6B isolated | – | 35.6 / 0.537 | 36.2 / 0.462 | – | – | – |
| Qwen3-Reranker-0.6B (instruction) | – | – | 65.6 / 0.426 | – | – | – |
| Qwen3-8B (untuned) | – | 63.2 / 0.368 | 60.0 / 0.226 | – | – | – |
| Kev-8B isolated | – | 63.5 / 0.251 | 62.9 / 0.123 | – | – | – |
| Kev-8B joint | – | – | 51.8 / 0.109 | – | – | – |
| Qwen3-Reranker-8B (instruction) | – | – | 67.5 / 0.156 | – | – | – |

### 5.3 Does scale close the gap? Untuned Qwen3 judges from 0.6B to 32B

Does scale close the gap? Untuned Qwen3 models of increasing size asked the paper's question (nDCG@10 ×100), against the 0.6B/8B reranker fine-tunes.

| Untuned Qwen3, paper's question | DL19 | DL20 | DL21 | DL22 | DL23 | COVID | NFC | SciF | Touché | DBP | Avg7 | Avg10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | 43.4 | 32.8 | – | – | – | 50.7 | 15.2 | 14.2 | 16.7 | 15.3 | 26.9 | – |
| 8B | 67.3 | 63.7 | – | – | – | 77.5 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 | – |
| ref: Qwen3-Reranker-0.6B | 69.5 | 64.1 | – | – | – | 86.1 | 36.3 | 76.6 | 35.8 | 42.7 | 58.7 | – |
| ref: Qwen3-Reranker-8B | 73.2 | 66.8 | – | – | – | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 | – |



All rows of our runs (incl. R@100, ECE, tokens, GPU time): `results/all_rows.csv`.
<!-- RESULTS:END -->

## 6. How to rerun

```bash
W=<work dir>; git clone https://github.com/KanishkaGD/decision-rerank $W/decision-rerank
git -C $W/decision-rerank checkout c1d5442 && git -C $W/decision-rerank apply $PWD/repro/decision-rerank.patch
# environment: repro/setup_env.sbatch; weights: repro/setup_models.sbatch (+ repro/fetch_repo.py, repro/pdl.py)
sbatch -J bm25 repro/first_stage.sbatch "dl19 dl20 trec-covid nfcorpus scifact touche dbpedia"
sbatch -p batch -t 04:00:00 -J g1 repro/rerank_node.sbatch "qwen3-reranker-0.6b:none kev-0.6b-isolated:answer" "dl19 dl20"
repro/update_results.sh   # merge finished shards, rebuild results/*.md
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
