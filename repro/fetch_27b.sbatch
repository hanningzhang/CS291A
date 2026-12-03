#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1 --gpus-per-node=1 -c 32 --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J cs291a-fetch-27b
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# The paper's 27B row: untuned Qwen3.8-27B and Kev-27B (full fine-tune of the post-trained model).
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro
P=/home/hcai/workspace/anaconda3/bin/python3
f() { $P fetch_repo.py $1 $2 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/$3 --parts 16 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log 2>&1; tail -n1 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log; }
f Qwen/Qwen3.8-27B 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 Qwen3.8-27B &
f jaredpalmer/kev-27b af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf kev-27b &
wait
/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python -c "from kev.checkpoint import Checkpoint; m=Checkpoint('/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/kev-27b').meta; print('kev-27b base', m.base, m.base_revision)" 2>&1 | tail -1
echo "[$(date -u +%T)] all done"
