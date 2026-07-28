#!/bin/bash
# continue_3clip.sh — detect current state and submit only the remaining jobs.
# Safe to re-run. Checks completed .npz files and staged frames, then chains
# only what is still missing.
#
# Usage:
#   cd ~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens
#   bash continue_3clip.sh

set -euo pipefail

EK="$HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens"
OUTDIR="$HOME/scratch/epic_slowfast_features"
FRAMES="$HOME/scratch/EPICKITCHENS_frames"

P08_ALL="P08_01 P08_02 P08_03 P08_04 P08_05 P08_06 P08_07 P08_08 \
         P08_09 P08_10 P08_11 P08_12 P08_13 P08_14 P08_15 P08_16 P08_17 \
         P08_18 P08_19 P08_20 P08_21 P08_22 P08_23 P08_24 P08_25 P08_26 P08_27 P08_28"
P01_TRAIN="P01_01 P01_02 P01_03 P01_04 P01_05 P01_06 P01_07 \
           P01_08 P01_09 P01_10 P01_16 P01_17 P01_18 P01_19"
P01_TEST="P01_11 P01_12 P01_13 P01_14 P01_15"
P22_TRAIN="P22_05 P22_06 P22_07 P22_08 P22_09 P22_10 P22_11 \
           P22_12 P22_13 P22_14 P22_15 P22_16 P22_17"

# ── Detect completed outputs ──────────────────────────────────────────────────
D3TR_DONE=false; D1TR_DONE=false; D1TE_DONE=false; D2TR_DONE=false; D2TE_DONE=false
[[ -f "$OUTDIR/feat_D3_train_3clip.npz" ]] && D3TR_DONE=true
[[ -f "$OUTDIR/feat_D1_train_3clip.npz" ]] && D1TR_DONE=true
[[ -f "$OUTDIR/feat_D1_test_3clip.npz"  ]] && D1TE_DONE=true
[[ -f "$OUTDIR/feat_D2_train_3clip.npz" ]] && D2TR_DONE=true
[[ -f "$OUTDIR/feat_D2_test_3clip.npz"  ]] && D2TE_DONE=true

P22_STAGED=false; P08_STAGED=false; P01TR_STAGED=false; P01TE_STAGED=false
[[ -d "$FRAMES/P22_05" ]] && P22_STAGED=true
[[ -d "$FRAMES/P08_01" ]] && P08_STAGED=true
[[ -d "$FRAMES/P01_01" ]] && P01TR_STAGED=true
[[ -d "$FRAMES/P01_11" ]] && P01TE_STAGED=true

echo "=== Current state ==="
$D3TR_DONE && echo "  [done] D3 train" || echo "  [todo] D3 train"
$D1TR_DONE && echo "  [done] D1 train" || echo "  [todo] D1 train"
$D1TE_DONE && echo "  [done] D1 test"  || echo "  [todo] D1 test"
$D2TR_DONE && echo "  [done] D2 train" || echo "  [todo] D2 train"
$D2TE_DONE && echo "  [done] D2 test"  || echo "  [todo] D2 test"
echo ""

if $D3TR_DONE && $D1TR_DONE && $D1TE_DONE && $D2TR_DONE && $D2TE_DONE; then
    echo "All 5 outputs present. Nothing to submit."
    exit 0
fi

# PREV_JOB is the last submitted job ID; subsequent jobs depend on it.
# DEP() builds the --dependency flag or nothing if PREV_JOB is empty.
PREV_JOB=""
DEP() { [[ -n "$PREV_JOB" ]] && echo "--dependency=afterok:$PREV_JOB" || true; }

# ── D3 train ─────────────────────────────────────────────────────────────────
if ! $D3TR_DONE; then
    if ! $P22_STAGED; then
        J=$(sbatch --parsable $(DEP) --time=02:00:00 \
            "$EK/untar_split.slurm" P22 $P22_TRAIN)
        echo "Untar P22 train    : $J"; PREV_JOB="$J"
    fi
    J=$(sbatch --parsable $(DEP) --time=06:00:00 \
        "$EK/extract_features.slurm" D3 --splits train)
    echo "D3 train extract   : $J (6h walltime)"; PREV_JOB="$J"
    J=$(sbatch --parsable --dependency=afterok:$PREV_JOB "$EK/cleanup_p22_frames.sh")
    echo "P22 cleanup        : $J"; PREV_JOB="$J"
elif $P22_STAGED; then
    J=$(sbatch --parsable $(DEP) "$EK/cleanup_p22_frames.sh")
    echo "P22 cleanup (late) : $J"; PREV_JOB="$J"
fi

# ── D1 train + D1 test ───────────────────────────────────────────────────────
J_D1TR=""; J_D1TE=""
if ! $D1TR_DONE || ! $D1TE_DONE; then
    if ! $P08_STAGED; then
        J=$(sbatch --parsable $(DEP) --time=02:00:00 \
            "$EK/untar_split.slurm" P08 $P08_ALL)
        echo "Untar P08          : $J"; PREV_JOB="$J"
    fi
    if ! $D1TR_DONE; then
        J_D1TR=$(sbatch --parsable $(DEP) --time=03:00:00 \
                 "$EK/extract_features.slurm" D1 --splits train)
        echo "D1 train extract   : $J_D1TR (3h walltime)"
    fi
    if ! $D1TE_DONE; then
        J_D1TE=$(sbatch --parsable $(DEP) --time=01:30:00 \
                 "$EK/extract_features.slurm" D1 --splits test)
        echo "D1 test extract    : $J_D1TE (1.5h walltime)"
    fi
    # Cleanup after whichever jobs we submitted (or both)
    if [[ -n "$J_D1TR" && -n "$J_D1TE" ]]; then
        DEP_D1="afterok:$J_D1TR:$J_D1TE"
    elif [[ -n "$J_D1TR" ]]; then
        DEP_D1="afterok:$J_D1TR"
    else
        DEP_D1="afterok:$J_D1TE"
    fi
    J=$(sbatch --parsable --dependency=$DEP_D1 "$EK/cleanup_p08_frames.sh")
    echo "P08 cleanup        : $J"; PREV_JOB="$J"
elif $P08_STAGED; then
    J=$(sbatch --parsable $(DEP) "$EK/cleanup_p08_frames.sh")
    echo "P08 cleanup (late) : $J"; PREV_JOB="$J"
fi

# ── D2 train ─────────────────────────────────────────────────────────────────
if ! $D2TR_DONE; then
    if ! $P01TR_STAGED; then
        J=$(sbatch --parsable $(DEP) --time=03:00:00 \
            "$EK/untar_split.slurm" P01 $P01_TRAIN)
        echo "Untar P01 train    : $J"; PREV_JOB="$J"
    fi
    J=$(sbatch --parsable $(DEP) --time=06:00:00 \
        "$EK/extract_features.slurm" D2 --splits train)
    echo "D2 train extract   : $J (6h walltime)"; PREV_JOB="$J"
    J=$(sbatch --parsable --dependency=afterok:$PREV_JOB "$EK/cleanup_p01_frames.sh")
    echo "P01 train cleanup  : $J"; PREV_JOB="$J"
elif $P01TR_STAGED; then
    J=$(sbatch --parsable $(DEP) "$EK/cleanup_p01_frames.sh")
    echo "P01 cleanup (late) : $J"; PREV_JOB="$J"
fi

# ── D2 test ───────────────────────────────────────────────────────────────────
if ! $D2TE_DONE; then
    if ! $P01TE_STAGED; then
        J=$(sbatch --parsable $(DEP) --time=02:00:00 \
            "$EK/untar_split.slurm" P01 $P01_TEST)
        echo "Untar P01 test     : $J"; PREV_JOB="$J"
    fi
    J=$(sbatch --parsable $(DEP) --time=02:00:00 \
        "$EK/extract_features.slurm" D2 --splits test)
    echo "D2 test extract    : $J (2h walltime)"; PREV_JOB="$J"
    J=$(sbatch --parsable --dependency=afterok:$PREV_JOB "$EK/cleanup_p01_frames.sh")
    echo "P01 test cleanup   : $J"
fi

echo ""
echo "All jobs submitted. Monitor: squeue -u \$USER"
