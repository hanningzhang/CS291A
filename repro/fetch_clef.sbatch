#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1 --gpus-per-node=1 -c 32 --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J cs291a-fetch-clef
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# Cloudflare Clef (27B, open-weight Jev-compatible System One model), the last released-model rows of Table 1.
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro
P=/home/hcai/workspace/anaconda3/bin/python3
f() { $P fetch_repo.py $1 $2 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/$3 --parts 16 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log 2>&1; tail -n1 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log; }
f Cloudflare/clef 2f3de3dd85f379784083b0814d997ab627200f0c clef
wait
echo "[$(date -u +%T)] all done"
