#!/bin/bash
#SBATCH --job-name=untars
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=04:00:00       
#SBATCH --output=%x-%j.out     
#SBATCH --error=%x_%j.err

set -euo pipefail

TARFILE="$1"
DEST_ROOT="$2"

NAME=$(basename "$TARFILE" .tar)
DEST="${DEST_ROOT}/${NAME}"

mkdir -p "$DEST"

echo "Extracting $TARFILE -> $DEST"
tar -xf "$TARFILE" -C "$DEST"
echo "Done."
