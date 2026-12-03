#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1 --gpus-per-node=1 -c 16 --mem=160G
#SBATCH -t 03:00:00
#SBATCH --exclude=pool0-01688,pool0-00943
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/shards/%x_%j.log
# Re-run single shards that failed (e.g. out of GPU memory) with a smaller batch; batching does not change results.
#   sbatch -J <name> rerun_shards.sbatch SYSTEM PHRASING DATASET BATCH "SHARD [SHARD ...]"
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
export PYTHONPATH=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank/src:/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/pyext/fla TRITON_CACHE_DIR=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/cache/triton TRITON_HOME=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/cache
export CDM_ROOT=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/decision-rerank CDM_DATA=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/data CDM_RUNS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/runs CDM_OUTPUTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/outputs CDM_RESULTS=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/results_ours
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
for i in $5; do
  echo "[$(date -u +%T)] $1 [$2] $3 shard $i/8 batch $4"
  /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python -m cdm.cli rerank $1 $3 --phrasings $2 --shard $i/8 --batch-size $4 --overwrite 2>&1 | grep -vE "it/s|Warning|warn" | tail -3
done
