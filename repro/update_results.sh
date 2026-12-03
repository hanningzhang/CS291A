#!/bin/bash
# Checkpoint helper: merge finished shard sets, then rebuild results/*.md from ours + the paper's results.csv.
W=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work
C=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A
source $W/env.sh
export PYTHONPATH=$W/decision-rerank/src CDM_ROOT=$W/decision-rerank CDM_DATA=$W/data CDM_RUNS=$W/runs
export CDM_OUTPUTS=$W/outputs CDM_RESULTS=$W/results_ours HF_HUB_OFFLINE=1
$W/venv/bin/python $C/repro/merge_ready.py
SAMPLES="fiqa=500,arguana=500,scidocs=500,quora=500,nq=500,hotpotqa=500,climate-fever=500,fever=500"
for f in android english gaming gis mathematica physics programmers stats tex unix webmasters wordpress; do SAMPLES="$SAMPLES,cqadupstack-$f=100"; done
$W/venv/bin/python $C/repro/make_tables.py --paper $W/decision-rerank/results/results.csv \
  --ours $W/results_ours/results.csv --out $C/results --samples "$SAMPLES" > /dev/null
$W/venv/bin/python $C/repro/analysis.py --outputs $W/outputs --paper $W/decision-rerank/results/results.csv \
  --out $C/results/analysis.md > /dev/null
# CPU analyses of the stored outputs (RQ2 cross-check, joint-mode anatomy, depth/fusion/agreement/cost)
for a in rq2_check joint_anatomy extra_analyses; do
  timeout 900 $W/venv/bin/python $C/repro/$a.py > $W/logs/analysis_$a.log 2>&1 || echo "analysis $a failed (see logs/analysis_$a.log)"
done
$W/venv/bin/python $C/repro/make_figures.py --paper $W/decision-rerank/results/results.csv \
  --ours $W/results_ours/results.csv --out $C/results/figures > /dev/null 2>&1
echo "tables -> $C/results"
# Put the tables into README.md between the RESULTS markers.
python3 $C/repro/render_readme.py
