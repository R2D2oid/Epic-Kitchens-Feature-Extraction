#!/bin/bash
#SBATCH --job-name=epic_slowfast
#SBATCH --gres=gpu:a100_1g.5gb:1   # smallest MIG slice (5GB) — job uses <2GB
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# EPIC-Kitchens MM-SADA SlowFast RGB feature extraction, ONE domain per job.
#
#   sbatch extract_features.slurm D1        # domain is a positional arg
#
# Reads frames pre-staged on the login node (untar_frames.sh) — no untarring
# here, so the GPU is never held idle on I/O. Uses the prebuilt venv at
# $HOME/scratch/envs/epic_extract (torch+pytorchvideo from the CC wheelhouse);
# pretrained weights are already cached in ~/.cache/torch, so no internet needed.

set -euo pipefail
module load StdEnv/2023 python/3.11.5 cuda/12.2 2>/dev/null || true
source "$HOME/scratch/envs/epic_extract/bin/activate"

DOM="${1:-D1 D2 D3}"   # positional: domain(s) to extract, e.g. `sbatch extract_features.slurm D1`
cd "$HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens"
python extract_features.py \
    --splits_dir "$HOME/scratch/MM-SADA_Domain_Adaptation_Splits" \
    --frames_dir "$HOME/scratch/EPICKITCHENS_frames" \
    --out_dir    "$HOME/scratch/epic_slowfast_features" \
    --domains    $DOM

echo "Extraction done for: $DOM"
