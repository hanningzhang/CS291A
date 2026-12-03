#!/bin/bash
#SBATCH -A nvr_elm_llm
#SBATCH -p cpu_long,cpu
#SBATCH -N 1 -c 16 --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J cs291a-env
#SBATCH -o /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/logs/%x_%j.log
# Python env for the authors' code (versions of their requirements-frozen.txt; torch built for CUDA 12.6 because the
# H100 nodes run driver 535).
source /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/env.sh
export UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=16
UV=/home/hcai/workspace/anaconda3/bin/uv
set -x
$UV pip install --python /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match "torch==2.14.1+cu126" || exit 1
$UV pip install --python /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match "torch==2.14.1+cu126" \
  "transformers==5.19.0" "pyserini==2.4.0" "ir_measures==0.4.3" "pytrec_eval-terrier==0.5.10" "typesafe-sdk==0.7.2" \
  "peft==0.21.2" "accelerate==1.15.0" "click==8.5.0" "numpy==2.5.3" "pandas==3.0.6" "scipy==1.18.1" \
  "pydantic==2.14.0" "huggingface_hub==1.33.0" "tokenizers==0.23.2" "safetensors==0.8.0" \
  "sentence-transformers==6.1.0" "pyjnius==1.7.0" "sentencepiece==0.2.2" pytest || exit 1
mkdir -p /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/src/kev-tar && cd /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/src/kev-tar && curl -sSL --retry 5 -o kev.tar.gz \
  https://codeload.github.com/jaredpalmer/kev/tar.gz/5e42a7a03f28134853dd3ff77461457e921e5ec1 && tar -xzf kev.tar.gz
$UV pip install --python /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python --no-deps /lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/src/kev-tar/kev-5e42a7a03f28134853dd3ff77461457e921e5ec1
/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/venv/bin/python -c "import torch, transformers, pyserini, ir_measures, kev; print(torch.__version__, transformers.__version__)"
