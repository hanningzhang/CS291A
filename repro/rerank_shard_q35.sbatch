#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --array=0-7
#SBATCH --exclude=pool0-01688,pool0-00943
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/shards/%x_%A_%a.log
# [Qwen3.5 backbones: flash-linear-attention from $W/pyext/fla] One GPU per array task: task i runs shard i/8 of every SYSTEM:PHRASINGS spec on every dataset (repro/run_shard.py).
# 1-GPU tasks fit the many partly used nodes, so they start much sooner than whole-node jobs. Merge with
# repro/merge_ready.py (repro/update_results.sh) once all 8 tasks of a configuration are done.
#   sbatch -p <partitions> -t <time> -J <name> rerank_shard.sbatch "SYS:PHR [SYS:PHR ...]" "DATASETS"
# A dataset token "nq:500" samples 500 of its queries (seeded).
set -u
W=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work
REPO=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A
source $W/env.sh
export PYTHONPATH=$W/decision-rerank/src:$W/pyext/fla TRITON_CACHE_DIR=$W/cache/triton TRITON_HOME=$W/cache CDM_ROOT=$W/decision-rerank CDM_DATA=$W/data CDM_RUNS=$W/runs
export CDM_OUTPUTS=$W/outputs CDM_RESULTS=$W/results_ours HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
echo "[$(date -u +%T)] job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) GPU $CUDA_VISIBLE_DEVICES: [$1] on [$2]"
$W/venv/bin/python $REPO/repro/run_shard.py --shard $SLURM_ARRAY_TASK_ID/8 --specs "$1" --datasets "$2"
echo "[$(date -u +%T)] done"
