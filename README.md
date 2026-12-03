# CS291A · System One decision models for search

Course project by Haonan Ge, Chengxuan Qian, Hanning Zhang. Slides: `System One Decision Models for Search (1).pdf`.

## Project (slides 17–18)

1. **Reproduce** Dinzinger, Ghosh Dastidar & Granitzer, *System One Models Are Not Better Rerankers* (arXiv:2610.32318):
   BM25 top-100 (Pyserini) → rerank with Jev (API) and open models (Qwen3-Reranker, untuned Qwen3 0.6B/8B, Kev) → nDCG@10 per collection
   on TREC DL 2019–20 and 5 BEIR sets in MTEB-R; compare with the paper's numbers and its released outputs.
   Out of scope: 27B models and the authors' own fine-tunes.
2. **Extend** the same pipeline to the remaining MTEB-R datasets (ArguAna, Quora and FEVER need task-specific questions).

## Status

_Work in progress. This README is updated about every 30 minutes with background, settings and results._

| Time (UTC) | Update |
|---|---|
| 2026-12-03 06:10 | Repo set up; background research on the paper, its code, the Jev API and the data pipeline in progress. |
