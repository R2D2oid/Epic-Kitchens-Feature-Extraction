#!/bin/bash
#SBATCH --job-name=epic_betons
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
# No GPU needed — CPU-only FFCV write.

set -euo pipefail
module load python/3.11.5 scipy-stack/2024a StdEnv/2023 opencv/4.11 arrow/17.0.0 2>/dev/null || true
source /lustre06/project/6024765/zahrav/repos/ARGO1M-What-can-a-cook/code/ENV/bin/activate

python /home/zahrav/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/make_epic_betons.py \
    --feat_dir /home/zahrav/scratch/epic_slowfast_features \
    --out_dir  /home/zahrav/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/ffcv \
    --domains D1 D2 D3 \
    --variants 3clip

echo "Beton creation done."
