#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p batch,backfill
#SBATCH -N 1 --gpus-per-node=1 -c 32 --mem=128G
#SBATCH -t 03:00:00
#SBATCH -J cs291a-setup-q35
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# Qwen3.5 triplets (paper Table 1): flash-linear-attention side-install (outside the venv used by running jobs) and
# weights: untuned Qwen3.5-0.8B/4B/9B, Prism-0.8B/4B/9B, Kev-0.8B/4B/9B (+ their Base checkpoints), Clef-Flash.
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A/repro
P=/home/hcai/workspace/anaconda3/bin/python3; PY=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python
echo "[$(date -u +%T)] fla"
$PY -m pip install -q --no-deps --target /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/pyext/fla flash-linear-attention==0.5.2 fla-core==0.5.2 einops 2>&1 | tail -2
PYTHONPATH=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/pyext/fla $PY -c "import fla, einops; print('fla', fla.__version__)"
f() { $P fetch_repo.py $1 $2 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/$3 --parts 16 > /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log 2>&1; tail -n1 /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/dl_$3.log; }
f Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 Qwen3.5-0.8B &
f Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a Qwen3.5-4B &
f Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a Qwen3.5-9B-pinned &
f infgrad/Prism-Qwen3.5-Reranker-0.8B c60729783cb2f0662c0b054a02964402a211e3f4 Prism-0.8B &
f infgrad/Prism-Qwen3.5-Reranker-4B bfa8c64ffd688abd4a4dc2c724dd1d83a60a6e92 Prism-4B &
f infgrad/Prism-Qwen3.5-Reranker-9B 1c40be94424cde2e8a3be44487492e63861e1601 Prism-9B &
f Cloudflare/clef-flash 17f0b0ad64efb65d273590632833508766b2aae6 clef-flash &
f jaredpalmer/kev-0.8b bf75a6a8848ea6960ff2ed108d9ed44c2941174f kev-0.8b
f jaredpalmer/kev-4b 6cfce5c2fa4b4bd64026336ab649c5ca78857d52 kev-4b
f jaredpalmer/kev-9b db029f08b290afd9fee4aa4bbcd9ae48602d1eb0 kev-9b
for s in 0.8b 4b 9b; do
  read base rev < <($PY -c "from kev.checkpoint import Checkpoint; m=Checkpoint('/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/models/kev-$s').meta; print(m.base, m.base_revision or 'main')" 2>/dev/null | tail -1)
  echo "kev-$s base: $base @ $rev"
  [ -n "$base" ] && f $base $rev $(basename $base) &
done
wait
echo "[$(date -u +%T)] all done"
