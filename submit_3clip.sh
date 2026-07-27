#!/bin/bash
# submit_3clip.sh — submit all 5 remaining 3-clip extraction chains with SLURM dependencies.
#
# Chain (sequential to respect inode budget):
#   D3 train (P22 staged) → cleanup P22
#     → untar ALL P08 (D1 train+test, no extras) → extract D1 train ─┐
#                                                 → extract D1 test  ─┤→ cleanup P08
#       → untar P01 train vids → extract D2 train → cleanup P01 train
#         → untar P01 test vids → extract D2 test → cleanup P01 test
#
# Inode peaks (quota 1,000,000; baseline 112,319):
#   D3 train staged now:              824,135  OK
#   D1 train+test staged together:    810,312  OK
#   D2 train (selective P01):         929,103  OK  (70k headroom)
#   D2 test  (selective P01):         298,752  OK
#
# GPU: a100_2g.10gb (10 GB). batch_size=16 uses ~4,340 MB; headroom 5,900 MB. OOM=NO.
# Previous OOM was anomalous contention on 1g.5gb (4.75 GB) slice — not a batch-size bug.

set -euo pipefail
EK="$HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens"

# ── D3 train ─────────────────────────────────────────────────────────────────
# P22_05–P22_17 already staged; submit extract immediately.
JD3TR=$(sbatch --parsable "$EK/extract_features.slurm" D3 --splits train)
echo "D3 train extract  : $JD3TR"

JD3_CLEAN=$(sbatch --parsable --dependency=afterok:$JD3TR \
            "$EK/cleanup_p22_frames.sh")
echo "P22 cleanup        : $JD3_CLEAN"

# ── D1 train + D1 test ────────────────────────────────────────────────────────
# P08 has exactly 28 tarballs, all in splits (no extras). Stage all at once.
# Must wait for P22 cleanup to free inodes (need +698k; only 176k free now).
P08_ALL="P08_01 P08_02 P08_03 P08_04 P08_05 P08_06 P08_07 P08_08 \
         P08_09 P08_10 P08_11 P08_12 P08_13 P08_14 P08_15 P08_16 P08_17 \
         P08_18 P08_19 P08_20 P08_21 P08_22 P08_23 P08_24 P08_25 P08_26 P08_27 P08_28"

JD1_UNTAR=$(sbatch --parsable --dependency=afterok:$JD3_CLEAN \
            "$EK/untar_split.slurm" P08 $P08_ALL)
echo "D1 untar (all P08) : $JD1_UNTAR"

# D1 train and D1 test run concurrently once frames are staged.
JD1TR=$(sbatch --parsable --dependency=afterok:$JD1_UNTAR \
        "$EK/extract_features.slurm" D1 --splits train)
echo "D1 train extract   : $JD1TR"

JD1TE=$(sbatch --parsable --dependency=afterok:$JD1_UNTAR \
        "$EK/extract_features.slurm" D1 --splits test)
echo "D1 test extract    : $JD1TE"

# Cleanup only after BOTH D1 jobs finish.
JD1_CLEAN=$(sbatch --parsable --dependency=afterok:$JD1TR:$JD1TE \
            "$EK/cleanup_p08_frames.sh")
echo "P08 cleanup        : $JD1_CLEAN"

# ── D2 train ──────────────────────────────────────────────────────────────────
# P01 has extra P01_1xx tarballs not in splits — must stage only split videos.
# D2 train + D2 test together would exceed quota; keep separate chains.
P01_TRAIN="P01_01 P01_02 P01_03 P01_04 P01_05 P01_06 P01_07 \
           P01_08 P01_09 P01_10 P01_16 P01_17 P01_18 P01_19"

JD2TR_UNTAR=$(sbatch --parsable --dependency=afterok:$JD1_CLEAN \
              "$EK/untar_split.slurm" P01 $P01_TRAIN)
echo "D2 train untar     : $JD2TR_UNTAR"

JD2TR=$(sbatch --parsable --dependency=afterok:$JD2TR_UNTAR \
        "$EK/extract_features.slurm" D2 --splits train)
echo "D2 train extract   : $JD2TR"

JD2TR_CLEAN=$(sbatch --parsable --dependency=afterok:$JD2TR \
              "$EK/cleanup_p01_frames.sh")
echo "P01 train cleanup  : $JD2TR_CLEAN"

# ── D2 test ───────────────────────────────────────────────────────────────────
P01_TEST="P01_11 P01_12 P01_13 P01_14 P01_15"

JD2TE_UNTAR=$(sbatch --parsable --dependency=afterok:$JD2TR_CLEAN \
              "$EK/untar_split.slurm" P01 $P01_TEST)
echo "D2 test untar      : $JD2TE_UNTAR"

JD2TE=$(sbatch --parsable --dependency=afterok:$JD2TE_UNTAR \
        "$EK/extract_features.slurm" D2 --splits test)
echo "D2 test extract    : $JD2TE"

JD2TE_CLEAN=$(sbatch --parsable --dependency=afterok:$JD2TE \
              "$EK/cleanup_p01_frames.sh")
echo "P01 test cleanup   : $JD2TE_CLEAN"

echo ""
echo "All 11 jobs submitted. Final job: $JD2TE_CLEAN"
echo "Monitor with: squeue -u \$USER"
