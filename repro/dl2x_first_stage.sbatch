#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p cpu_short
#SBATCH -N 1 -c 32 --mem=200G
#SBATCH -t 04:00:00
#SBATCH -J cs291a-dl2x
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# TREC DL 2021-2023: the paper reads the tracks' official top-100 files (MS MARCO v2 passage), with passage texts
# from Pyserini's msmarco-v2-passage index (parallel download here), then `cdm first-stage` (official pools).
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
export PYTHONPATH=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank/src CDM_ROOT=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank CDM_DATA=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/data CDM_RUNS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/runs
export CDM_OUTPUTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/outputs CDM_RESULTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/results_ours PYTHONUNBUFFERED=1
PY=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python
echo "[$(date -u +%T)] index"
$PY /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro/prefetch_indexes.py dl21 2>&1 | grep -vE "GB, .* MB/s" ; $PY /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro/prefetch_indexes.py dl21 2>&1 | tail -1
echo "[$(date -u +%T)] pools"
$PY -m cdm.cli prefetch --datasets dl21,dl22,dl23 --systems "" 2>&1 | tail -6
for d in dl21 dl22 dl23; do
  echo "[$(date -u +%T)] $d"
  $PY -m cdm.cli first-stage $d 2>&1 | grep -vE 'it/s\]|%\|' | tail -3
done
echo "[$(date -u +%T)] all done"
