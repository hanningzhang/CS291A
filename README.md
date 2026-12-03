# CS291A · System One decision models for search

Course project by Haonan Ge, Chengxuan Qian, Hanning Zhang. Slides: `System One Decision Models for Search (1).pdf`.
This README is the running record of the experiments on slides 17–18 and is updated about every 30 minutes.

## 1. Background

A **System One decision model** answers a question about an input with a probability over a fixed set of answers
(yes/no, a grade, a choice) in one forward pass, with no generated text. Jev (TypeSafe AI, released 15 Sep 2026) is the
first commercial one; Kev (`jaredpalmer/kev-*`) is an open, Jev-like family of LoRA fine-tunes of Qwen base models.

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
2. **Compare** with the paper's released numbers (`results/results.csv`: one row per system × collection, full
   precision). Note: the paper's footnote promises per-passage outputs, but the public repo only has the aggregates.
   So we compare at collection level, not per query.
3. **Extend** the same pipeline to the remaining MTEB-R / BEIR sets (NQ, HotpotQA, FiQA-2018, ArguAna, Quora, SCIDOCS,
   FEVER, Climate-FEVER, CQADupStack). ArguAna, Quora and FEVER need task-specific questions.

## 3. Settings (matching the paper's code)

| Item | Setting |
|---|---|
| First stage | Pyserini BM25, k1 = 0.9, b = 0.4, top-100; `msmarco-v1-passage` (DL19/20) and `beir-v1.0.0-<id>.flat` indexes; only queries with qrels |
| Passage text | MS MARCO: `contents`; BEIR: `title\ntext` |
| Question (untuned + decision models) | "Does document {doc} answer the query?" (paper); S1Rank's "Is document {doc} relevant to the query? …" only as an ablation |
| Untuned Qwen3 | chat template, thinking off; P(yes) from the first answer token's yes/no logits; max 1024 tokens, fp32 |
| Qwen3-Reranker | model-card prompt, instruction "Given a web search query, retrieve relevant passages that answer the query" for every collection; sigmoid(logit yes − logit no); max 1024 tokens, fp32 |
| Kev / Jev | S1Rank state format `{"query", "documents": {D1..Dn}}`, one `noul` (yes/no) question per document; joint = all 100 in one request, isolated = one per request; ties broken by BM25 rank |
| Metric | nDCG@10 (`ir_measures`), graded qrels |
| Jev cost | $0.042 per 1M input tokens (output free); paper reports $1.11 per 1k queries (joint) |
| Hardware | 8×GPU Slurm nodes, vLLM 0.19.1 container |

## 4. Results (nDCG@10 × 100)

The "paper" rows are taken from the paper's released `results/results.csv`; "ours" rows are filled in as runs finish.

| System | Source | DL19 | DL20 | COVID | NFC | SciF | Touché | DBP | Avg7 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | paper | 50.6 | 48.0 | 59.5 | 32.2 | 67.9 | 44.2 | 31.8 | 47.7 |
| BM25 | ours | pending | pending | pending | pending | pending | pending | pending | |
| Qwen3-0.6B (untuned) | paper | 43.3 | 32.7 | 50.9 | 15.1 | 14.2 | 16.8 | 15.3 | 26.9 |
| Kev-0.6B joint | paper | 23.3 | 15.1 | 36.8 | 12.4 | 4.5 | 5.2 | 8.4 | 15.1 |
| Kev-0.6B isolated | paper | 35.3 | 30.5 | 55.9 | 16.5 | 15.5 | 14.1 | 22.9 | 27.3 |
| Qwen3-Reranker-0.6B | paper | 69.5 | 64.0 | 86.2 | 36.4 | 76.6 | 35.7 | 42.7 | 58.7 |
| Qwen3-8B (untuned) | paper | 67.3 | 63.7 | 77.6 | 32.7 | 73.3 | 25.5 | 31.6 | 53.1 |
| Kev-8B joint | paper | 62.7 | 55.2 | 53.1 | 20.4 | 17.9 | 12.3 | 36.2 | 36.8 |
| Kev-8B isolated | paper | 69.0 | 63.1 | 80.6 | 33.8 | 69.8 | 25.2 | 39.0 | 54.3 |
| Qwen3-Reranker-8B | paper | 73.2 | 66.8 | 84.0 | 37.3 | 79.9 | 43.1 | 46.2 | 61.5 |
| Jev joint | paper | 73.0 | 70.9 | 83.3 | 37.8 | 80.3 | 33.5 | 45.5 | 60.6 |
| Jev isolated | paper | 71.1 | 68.1 | 82.4 | 37.2 | 79.1 | 31.3 | 41.3 | 58.7 |

Ours rows for every model: pending (environment and first stage being set up).

## 5. Status log

| Time (UTC) | Update |
|---|---|
| 2026-12-03 05:57 | Repo set up, README skeleton pushed. |
| 2026-12-03 06:35 | Background research: paper, code (`KanishkaGD/decision-rerank`), exact settings and released numbers extracted. Qwen3-Reranker-0.6B/4B/8B weights downloaded; Pyserini + Java 21 environment being installed. Jev API key not yet available. |
| 2026-12-03 07:15 | Code ready: authors' `cdm` package (commit c1d5442) + our patch (`repro/decision-rerank.patch`: query sharding across GPUs, extension datasets, task-specific questions); shard driver/merge/table scripts in `repro/`. Env (torch 2.14.1+cu126, transformers 5.19, Pyserini 2.4 + Java 21) and model downloads running on CPU nodes; BM25 and 4 GPU node jobs queued behind them. Login-node network is throttled, so downloads moved to compute nodes. |
| 2026-12-03 07:19 | Qwen3-Reranker-8B weights and Kev-0.6B adapter downloaded (parallel ranged downloads on a CPU node: ~4 GB/shard in ~3 min); torch installed, remaining Python deps installing; Kev-8B / Qwen3-Base downloads running. No results yet (BM25 and GPU jobs wait on the environment). |
| 2026-12-03 07:58 | Environment ready (torch 2.14.1+cu126, transformers 5.19.0, Pyserini 2.4.0, Kev @5e42a7a). All model weights in place (Qwen3-0.6B/8B, Qwen3-Reranker-0.6B/8B, Kev-0.6B/8B + Qwen3-0.6B/8B-Base). First BM25 attempt failed: the bundled Java 21 runtime lacks `jdk.incubator.vector`, which Pyserini requests; the option is now only added when the module exists (BM25 scores do not depend on it). Pyserini's single-stream index download was too slow (1.4 GB in 27 min), so indexes are now prefetched with parallel ranged downloads (`repro/prefetch_indexes.py`). BM25 jobs restarted; GPU jobs wait on them. |
