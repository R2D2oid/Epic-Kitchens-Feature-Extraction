#!/bin/bash
#SBATCH --job-name=p01_clean
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
set -euo pipefail
rm -rf /home/zahrav/scratch/EPICKITCHENS_frames/P01*
echo "P01 frames deleted"
