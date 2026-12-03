#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p cpu_long,cpu
#SBATCH -N 1 -c 16 --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J cs291a-models
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# Model weights for the reproduction (compute nodes reach HF; the login node's network is throttled).
export HF_HOME=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/cache/hf
cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro
P=/home/hcai/workspace/anaconda3/bin/python3
for i in 1 2 3 4; do
  $P pdl.py --hf Qwen/Qwen3-Reranker-8B 77d193c791ed757ca307ee72715aa132723da912 model-0000$i-of-00005.safetensors /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/Qwen3-Reranker-8B --parts 8 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_rr8b_$i.log 2>&1 &
done
$P fetch_repo.py jaredpalmer/kev-0.6b dece6dba8d43f0f7ded45e9f5b9df12474d90843 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/kev-0.6b > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_kev06.log 2>&1 &
$P fetch_repo.py jaredpalmer/kev-8b c80773da7f383f93c4dbff0c0b008e0463f9145a /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/kev-8b > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_kev8.log 2>&1 &
$P fetch_repo.py Qwen/Qwen3-0.6B-Base main /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/Qwen3-0.6B-Base > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_q06base.log 2>&1 &
$P fetch_repo.py Qwen/Qwen3-8B-Base 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/Qwen3-8B-Base --parts 8 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_q8base.log 2>&1 &
wait
tail -n 2 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_rr8b_*.log /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_kev*.log /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_q*base.log
