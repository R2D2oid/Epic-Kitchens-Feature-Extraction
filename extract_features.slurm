#!/bin/bash
#SBATCH --job-name=epic_slowfast
#SBATCH --gres=gpu:a100_2g.10gb:1  # 10GB MIG slice — OOM-safe even with contention
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00        # was 1h — job 64129073 timed out mid-D1. D1 is the throughput
#SBATCH --output=%x-%j.out     #   probe: size D2/D3 walltime from D1's measured runtime.
# EPIC-Kitchens MM-SADA SlowFast RGB feature extraction, ONE domain per job.
#
#   sbatch extract_features.slurm D1        # domain is a positional arg
#
# Reads frames pre-staged on the login node (untar_frames.sh) — no untarring
# here, so the GPU is never held idle on I/O. Uses the prebuilt venv at
# $HOME/scratch/envs/epic_extract (torch+pytorchvideo from the CC wheelhouse);
# pretrained weights are already cached in ~/.cache/torch, so no internet needed.
#
# NOTE: extract_features.py parallelizes JPEG decode via a DataLoader with
# num_workers = SLURM_CPUS_PER_TASK (batch sized for the 5GB MIG slice). Add decode
# workers by raising cpus-per-task; for more GPU throughput raise the GPU slice and
# pass a larger --batch_size.

set -euo pipefail
module load StdEnv/2023 python/3.11.5 cuda/12.2 2>/dev/null || true
source "$HOME/scratch/envs/epic_extract/bin/activate"

DOM="${1:-D1 D2 D3}"   # positional arg; extra args forwarded to python
                       #   sbatch extract_features.slurm D2 --splits test
                       #   sbatch extract_features.slurm D2 --splits train
cd "$HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens"
python extract_features.py \
    --splits_dir "$HOME/scratch/MM-SADA_Domain_Adaptation_Splits" \
    --frames_dir "$HOME/scratch/EPICKITCHENS_frames" \
    --out_dir    "$HOME/scratch/epic_slowfast_features" \
    --domains    $DOM \
    "${@:2}"

echo "Extraction done for: $DOM"
