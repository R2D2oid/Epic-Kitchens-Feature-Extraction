#!/bin/bash
#SBATCH --job-name=untar_split
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Stage specific EPIC-Kitchens video frames for a single split.
# Usage: sbatch untar_split.slurm <PART> <VID1> <VID2> ...
#   e.g. sbatch untar_split.slurm P08 P08_01 P08_02 P08_09
# Only stages the listed videos; skips already-staged ones.
# P01/P22 have extra _1xx tarballs not in splits — never pass those.

set -euo pipefail

PART="$1"; shift
VIDS=("$@")

SRC="$HOME/scratch/EPICKITCHENS/$PART/rgb_frames"
DST="$HOME/scratch/EPICKITCHENS_frames"
mkdir -p "$DST"

untar_one() {
    local vid="$1"
    local out="$DST/$vid"
    if compgen -G "$out/frame_*.jpg" > /dev/null 2>&1; then
        echo "  [skip] $vid already staged"; return
    fi
    mkdir -p "$out"
    tar -xf "$SRC/${vid}.tar" -C "$out"
    echo "  [done] $vid ($(ls "$out" | wc -l) frames)"
}
export -f untar_one
export SRC DST

printf '%s\n' "${VIDS[@]}" | xargs -P "$SLURM_CPUS_PER_TASK" -I{} bash -c 'untar_one "$@"' _ {}
echo "Staged ${#VIDS[@]} videos for $PART"
