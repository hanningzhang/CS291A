#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p cpu_short
#SBATCH -N 1 -c 32 --mem=200G
#SBATCH -t 04:00:00
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# BM25 top-100 candidates with the authors' `cdm first-stage` (Pyserini prebuilt flat indexes, k1 0.9, b 0.4).
#   sbatch -J <name> first_stage.sbatch "DATASETS"
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
export PYTHONPATH=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank/src CDM_ROOT=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank CDM_DATA=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/data CDM_RUNS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/runs
export CDM_OUTPUTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/outputs CDM_RESULTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/results_ours PYTHONUNBUFFERED=1
PY=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python
echo "[$(date -u +%T)] prefetching indexes"
$PY /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro/prefetch_indexes.py $1 2>&1 | grep -vE "GB, .* MB/s"
fail=0
for d in $1; do
  echo "[$(date -u +%T)] $d"
  $PY -m cdm.cli first-stage $d --threads 32 2>&1 | grep -vE 'it/s\]|%\|' | tail -8
  [ -f $W/runs/$d/bm25-d100/candidates.jsonl.gz ] || { echo "FAILED: $d"; fail=1; }
done
echo "[$(date -u +%T)] all done (fail=$fail)"
exit $fail
