#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J cs291a-system-two
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# System Two probe (repro/system_two.py): untuned Qwen3-8B, thinking on vs off, DL19 + DL20 BM25 top-100.
# Steps (STEPS, default "vllm hf eval"):
#   vllm  GPU i runs shard i/N in the vLLM 0.19.1 container: greedy thinking + bf16 yes/no readout of every condition
#   hf    GPU i re-reads shard i/N with the paper's fp32 readout (cdm PromptedJudge) in the project venv
#   eval  metrics, tests and tables (CPU, project venv)
#   full:  sbatch --gpus-per-node=8 --exclusive system_two.sbatch 8
#   smoke: sbatch --gpus-per-node=1 -t 00:30:00 system_two.sbatch 1 <queries per collection> <out dir>   (no eval)
#   later steps only: sbatch --gpus-per-node=8 --exclusive --export=ALL,STEPS="hf eval" system_two.sbatch 8
set -u
H=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning
W=$H/cs291a_work
REPO=$H/CS291A
N=${1:-8}; LIMIT=${2:-}; OUT=${3:-$W/system_two}
STEPS=${STEPS:-vllm hf eval}
mkdir -p $OUT/logs
echo "[$(date -u +%T)] job $SLURM_JOB_ID on $(hostname): steps [$STEPS], $N shards ${LIMIT:+limit $LIMIT} -> $OUT"
if [[ " $STEPS " == *" vllm "* ]]; then
  srun --overlap -N1 -n1 --container-image=$H/images/vllm-openai-v0.19.1.sqsh --no-container-mount-home \
    --container-mounts=$H:$H \
    bash -c "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
        XDG_CACHE_HOME=/tmp/vllm-cache HOME=/tmp/vllm-home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1; \
      mkdir -p /tmp/vllm-cache /tmp/vllm-home; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'; \
      for i in \$(seq 0 $((N - 1))); do \
        CUDA_VISIBLE_DEVICES=\$i python3 $REPO/repro/system_two.py run --shard \$i --nshards $N --out $OUT \
          ${LIMIT:+--limit $LIMIT} > $OUT/logs/shard\${i}of${N}_$SLURM_JOB_ID.log 2>&1 & \
      done; wait"
  echo "[$(date -u +%T)] vllm shards finished"
  grep -h "done\|Error" $OUT/logs/shard*of${N}_$SLURM_JOB_ID.log | tail -20
fi
source $W/env.sh
export PYTHONPATH=$W/decision-rerank/src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
if [[ " $STEPS " == *" hf "* ]]; then
  for i in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=$i $W/venv/bin/python $REPO/repro/system_two.py readhf --shard $i --nshards $N --out $OUT \
      ${LIMIT:+--limit $LIMIT} > $OUT/logs/hf_shard${i}of${N}_$SLURM_JOB_ID.log 2>&1 &
  done
  wait
  echo "[$(date -u +%T)] hf shards finished"
  grep -h "done\|Error" $OUT/logs/hf_shard*of${N}_$SLURM_JOB_ID.log | tail -20
fi
if [[ " $STEPS " == *" eval "* ]] && [ -z "$LIMIT" ]; then
  $W/venv/bin/python $REPO/repro/system_two.py eval --nshards $N --out $OUT > $OUT/eval.log 2>&1
  head -30 $OUT/eval.log
  echo "[$(date -u +%T)] eval done"
fi
