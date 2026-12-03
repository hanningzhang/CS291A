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
$W/venv/bin/python $C/repro/make_figures.py --paper $W/decision-rerank/results/results.csv \
  --ours $W/results_ours/results.csv --out $C/results/figures > /dev/null 2>&1
echo "tables -> $C/results"
# Put the tables into README.md between the RESULTS markers.
python3 - <<'PY'
import re
C = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A"
rep = open(f"{C}/results/reproduction.md").read().strip()
ext = open(f"{C}/results/extension.md").read().strip()
cal = open(f"{C}/results/calibration.md").read().strip()
ana = open(f"{C}/results/analysis.md").read().strip().replace("## ", "#### ")
figs = ("![ours vs paper](results/figures/fig1_ours_vs_paper.png)\n\n"
        "![triplets](results/figures/fig2_triplets.png)\n\n"
        "![task questions](results/figures/fig3_task_questions.png)\n\n")
block = (figs + "### 4.1 Reproduction (7 collections)\n\n" + rep +
         "\n\n#### Calibration (RQ2 metrics)\n\n" + cal + "\n\n### 4.2 Extension (other MTEB-R / BEIR sets, sampled queries)\n\n" + ext +
         "\n\n### 4.3 Statistics on our per-query results\n\n" + ana +
         "\n\nAll rows of our runs (incl. R@100, ECE, tokens, GPU time): `results/all_rows.csv`.")
s = open(f"{C}/README.md").read()
s = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", "<!-- RESULTS:START -->\n" + block.replace("\\", "\\\\") + "\n<!-- RESULTS:END -->", s, flags=re.S)
open(f"{C}/README.md", "w").write(s)
PY
