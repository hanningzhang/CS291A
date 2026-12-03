#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1 --gpus-per-node=1 -c 32 --mem=128G
#SBATCH -t 01:30:00
#SBATCH -J cs291a-prep-ctx-posthoc
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# Paper Table 2 context rows (bge-reranker-v2-m3, monoT5-3B) and Table 3 post-hoc scaling (fitted on the BM25 top-100
# of the first 1,000 MS MARCO dev queries): weights + the msmarco-dev first stage.
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
export PYTHONPATH=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank/src CDM_ROOT=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank CDM_DATA=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/data CDM_RUNS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/runs
export CDM_OUTPUTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/outputs CDM_RESULTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/results_ours PYTHONUNBUFFERED=1
cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro
P=/home/hcai/workspace/anaconda3/bin/python3
f() { $P fetch_repo.py $1 $2 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/$3 --parts 16 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log 2>&1; tail -n1 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log; }
f BAAI/bge-reranker-v2-m3 main bge-reranker-v2-m3 &
f castorini/monot5-3b-msmarco-10k bc0c419a438c81f592f878ce32430a1823f5db6c monot5-3b &
f google-t5/t5-base a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 t5-base &
/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python -m cdm.cli prefetch --datasets msmarco-dev --systems "" 2>&1 | tail -2
/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python -m cdm.cli first-stage msmarco-dev --max-queries 1000 --threads 32 2>&1 | grep -vE "it/s|WARNING" | tail -2
wait
echo "[$(date -u +%T)] all done"
