#!/bin/bash
# untar_frames.sh — stage EPIC RGB frames for the GPU extraction step.
#
# Runs on the LOGIN NODE (no SLURM, no GPU). Untarring is light I/O; doing it
# here keeps the GPU job purely compute-bound so an A100 is never held idle
# unpacking tarballs (that burns fairshare / tanks priority).
#
# Untars only the D1/D2/D3 kitchens (P08/P01/P22) into:
#     $DST/<video_id>/frame_*.jpg
# Skips any video whose frames are already staged, so it is safe to re-run.
#
# Note: each P##_##.tar stores frames with a leading "./", so extracting into a
# per-video dir gives exactly <DST>/<video_id>/frame_*.jpg.
set -euo pipefail

SRC="${1:-$HOME/scratch/EPICKITCHENS}"
DST="${2:-$HOME/scratch/EPICKITCHENS_frames}"
# Participants to stage. Pass as 3rd arg (space-separated) to do ONE domain at a
# time and stay under the scratch 1M-file inode cap, e.g.  `untar_frames.sh "" "" P08`.
read -r -a PARTS <<< "${3:-P08 P01 P22}"   # MM-SADA D1/D2/D3 by default
JOBS="${JOBS:-4}"            # parallel untars; keep modest on a shared login node

mkdir -p "$DST"
echo "staging frames -> $DST (parallel=$JOBS)"

untar_one() {
    local tar="$1" dst="$2"
    local vid; vid="$(basename "${tar%.tar}")"
    local out="$dst/$vid"
    if compgen -G "$out/frame_*.jpg" > /dev/null; then
        echo "  [skip] $vid already staged"; return
    fi
    mkdir -p "$out"
    tar -xf "$tar" -C "$out"
    echo "  [done] $vid ($(ls "$out" | wc -l) frames)"
}
export -f untar_one

for p in "${PARTS[@]}"; do
    ls "$SRC/$p/rgb_frames"/*.tar
done | xargs -P "$JOBS" -I{} bash -c 'untar_one "$@"' _ {} "$DST"

echo "All staged under $DST"
echo "Next (GPU): sbatch extract_features.slurm"
