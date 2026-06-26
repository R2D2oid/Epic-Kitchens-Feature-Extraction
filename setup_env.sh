#!/bin/bash
# setup_env.sh — build the GPU feature-extraction venv on Compute Canada.
#
# Run on the LOGIN NODE (needs the wheelhouse; compute nodes are offline):
#     bash setup_env.sh
#
# Creates a fresh venv from the cluster wheelhouse (--no-index, no internet) with
# everything extract_features.py needs. Re-running rebuilds it from zero.
set -euo pipefail

ENV="${1:-$HOME/scratch/envs/epic_extract}"

module load StdEnv/2023 python/3.11.5

rm -rf "$ENV"
virtualenv --no-download "$ENV"
source "$ENV/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index torch torchvision pytorchvideo pillow pandas numpy

echo "env ready: $ENV"
python -c "import torch, pytorchvideo, pandas, PIL; print('torch', torch.__version__)"
