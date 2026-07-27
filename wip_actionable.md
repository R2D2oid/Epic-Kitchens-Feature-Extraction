# Epic Kitchens 3-clip Feature Extraction — Resumption Guide

## One command to continue

```bash
cd ~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens
bash continue_3clip.sh
```

The script detects what is already done (completed `.npz` files, staged frames)
and submits only the remaining SLURM jobs with correct dependencies. Safe to
re-run at any time.

---

## Pre-flight checks (run before continuing)

```bash
# 1. See which outputs already exist
ls -lh ~/scratch/epic_slowfast_features/feat_*3clip*

# 2. See what frames are currently staged
ls ~/scratch/EPICKITCHENS_frames/

# 3. Check inode quota (hard limit 1,000,000)
lfs quota -u zahrav /lustre07

# 4. Check for any leftover queued jobs from a prior run
squeue -u $USER
#    Cancel stale jobs before re-running: scancel <JOBID>

# 5. Tail the log of a running extract job
tail -f ~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/epic_slowfast-<JOBID>.out
```

---

## Resource allocation

| Job type | GPU | RAM | CPUs | Walltime | Notes |
|---|---|---|---|---|---|
| `extract D3 train` | a100_2g.10gb | 16G | 4 | **6:00:00** | 244 batches × ~60s ≈ 245 min; 4h timed out |
| `extract D1 train` | a100_2g.10gb | 16G | 4 | 3:00:00 | 97 batches ≈ 97 min |
| `extract D1 test`  | a100_2g.10gb | 16G | 4 | 1:30:00 | 27 batches ≈ 27 min |
| `extract D2 train` | a100_2g.10gb | 16G | 4 | **6:00:00** | 156 batches ≈ 156 min |
| `extract D2 test`  | a100_2g.10gb | 16G | 4 | 2:00:00 | 47 batches ≈ 47 min |
| `untar_split`      | —            | 4G  | 4 | 2:00:00 | parallel tar xf |
| `cleanup`          | —            | 1G  | 1 | 0:30:00 | rm -rf |

**batch_size = 16** (default in extract_features.py).
**Do not increase**: GPU is at 82% memory (8228 / 9984 MiB), RAM peaks at ~9.7 GB RSS.
Previous OOM was caused by `--mem=8G` — fixed to `--mem=16G` in extract_features.slurm.

---

## Job dependency chain

The sequence is fixed by the inode quota (1,000,000 hard limit on /lustre07).
D2 train and D2 test cannot be staged simultaneously — they must be sequential.

```
[P22 untar if needed]
    → D3 train extract  (5h)
        → cleanup P22
            → untar all P08 (28 vids, no extras)
                → D1 train extract (3h) ─┐
                → D1 test extract (1.5h) ─┴→ cleanup P08
                                                → untar P01 train (14 vids)
                                                    → D2 train extract (4h)
                                                        → cleanup P01 train
                                                            → untar P01 test (5 vids)
                                                                → D2 test extract (2h)
                                                                    → cleanup P01 test
```

D1 train and D1 test run **concurrently** (both depend on P08 untar, same dep anchor).

### Inode peaks at each stage (quota: 1,000,000; baseline: ~112,319)

| Stage | Inodes staged | Peak total | Headroom |
|---|---|---|---|
| D3 train: P22_05–17 staged | 711,816 | 824,135 | 175,865 |
| D1: all P08 staged (after P22 clean) | 697,993 | 810,312 | 189,688 |
| D2 train: P01 train vids only | 816,784 | 929,103 | 70,897 |
| D2 test: P01 test vids only | 186,433 | 298,752 | 701,248 |

**CRITICAL**: P01 and P22 have extra `_1xx` tarballs not in any split.
`continue_3clip.sh` and `untar_split.slurm` only stage the exact video IDs listed
below. Never stage P01_101-109 or P22_101-117.

---

## Domain → video ID mapping

| Domain | Part | Train videos (22/14/13) | Test videos (6/5/4) |
|---|---|---|---|
| D1 | P08 | P08_01–08, P08_11–13, P08_18–28 | P08_09–10, P08_14–17 |
| D2 | P01 | P01_01–10, P01_16–19 | P01_11–15 |
| D3 | P22 | P22_05–17 | P22_01–04 (**already done**) |

Train and test video sets are fully disjoint within each domain.

---

## Expected outputs

All written to `~/scratch/epic_slowfast_features/`:

| File | Shape | Status |
|---|---|---|
| `feat_D3_test_3clip.npz`  | (974, 3, 2304) | **DONE** |
| `feat_D3_train_3clip.npz` | (~3897 segs, 3, 2304) | todo |
| `feat_D1_train_3clip.npz` | (~1543 segs, 3, 2304) | todo |
| `feat_D1_test_3clip.npz`  | (~435 segs, 3, 2304)  | todo |
| `feat_D2_train_3clip.npz` | (~2495 segs, 3, 2304) | todo |
| `feat_D2_test_3clip.npz`  | (~750 segs, 3, 2304)  | todo |

Verify output shape after each job:
```bash
python -c "import numpy as np; d=np.load('feat_D3_train_3clip.npz'); print(d['feats'].shape, d['feats'].dtype)"
# expect: (N, 3, 2304) float32
```

---

## Key paths

| What | Path |
|---|---|
| Scripts | `~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/` |
| Output features | `~/scratch/epic_slowfast_features/` |
| Staged frames | `~/scratch/EPICKITCHENS_frames/` |
| Source tarballs | `~/scratch/EPICKITCHENS/{P08,P01,P22}/rgb_frames/*.tar` |
| Splits CSV dir | `~/scratch/MM-SADA_Domain_Adaptation_Splits/` |
| Python env | `~/scratch/envs/epic_extract/` |
| SLURM logs | `~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/epic_slowfast-<ID>.out` |

---

## Failure recovery

### D3 train timed out (most likely failure)

`continue_3clip.sh` automatically uses `--time=05:00:00` for D3 train and will
re-stage P22 frames if they were cleaned up. Just run the one-liner above.

### Any other job failed

Check the SLURM log, then re-run `continue_3clip.sh`. The script skips any
`.npz` that already exists, so it will pick up from the right point.

### Inode quota hit

```bash
lfs quota -u zahrav /lustre07
# If near limit, manually clean staged frames:
rm -rf ~/scratch/EPICKITCHENS_frames/P22_*   # or P08_* / P01_*
# Then re-run continue_3clip.sh
```

### Check RSS of a running job

```bash
sstat -j <JOBID>.batch --format="JobID,MaxRSS,AveCPU" --noheader
```
