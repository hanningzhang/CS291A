#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --exclude=pool0-01688,pool0-00943
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# One 8-GPU node: GPU i runs shard i/8 of every SYSTEM:PHRASINGS spec on every dataset (repro/run_shard.py, the
# authors' `cdm rerank` in-process), then repro/merge_shards.py writes one row per (system, phrasing, dataset) to
# $CDM_RESULTS/results.csv. Resumable: shards already in results.csv are skipped by `cdm rerank`.
#   sbatch -p <partitions> -t <time> -J <name> rerank_node.sbatch "SYS:PHR [SYS:PHR ...]" "DATASETS" [SAMPLE]
# A dataset token "nq:500" samples 500 of its queries (seeded); SAMPLE applies to tokens without ":N".
# PHR: none (rerankers, untuned models) | answer | s1rank | answer,s1rank | task (System One models)
set -u
W=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work
REPO=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A
source $W/env.sh
export PYTHONPATH=$W/decision-rerank/src CDM_ROOT=$W/decision-rerank CDM_DATA=$W/data CDM_RUNS=$W/runs
export CDM_OUTPUTS=$W/outputs CDM_RESULTS=$W/results_ours HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
PY=$W/venv/bin/python
SPECS=$1; DATASETS=$2; SAMPLE=${3:-}
N=8
mkdir -p $W/logs/shards
echo "[$(date -u +%T)] job $SLURM_JOB_ID on $(hostname): [$SPECS] on [$DATASETS] ${SAMPLE:+sample $SAMPLE}"
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$i $PY $REPO/repro/run_shard.py --shard $i/$N --specs "$SPECS" --datasets "$DATASETS" \
    ${SAMPLE:+--sample $SAMPLE} > $W/logs/shards/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_$i.log 2>&1 &
done
wait
echo "[$(date -u +%T)] shards finished; merging"
for spec in $SPECS; do
  system=${spec%%:*}; phr=${spec#*:}
  for tok in $DATASETS; do
    d=${tok%%:*}; smp=$SAMPLE; [ "$tok" != "$d" ] && smp=${tok#*:}
    for p in ${phr//,/ }; do
      [ "$p" = task ] && p=$($PY -c "from cdm.phrasings import task_phrasing; print(task_phrasing('$d'))")
      $PY $REPO/repro/merge_shards.py $d $system $p --shards $N ${smp:+--sample $smp} --bm25 2>&1 | tail -2
    done
  done
done
echo "[$(date -u +%T)] all done"
