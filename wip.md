# WIP: Epic Kitchens 3-clip SlowFast Feature Extraction

## Goal

Extract SlowFast-R101 features with 3 linspace clips per segment for all MM-SADA
domains D1, D2, D3 (train + test splits). Output shape: `(N, 3, 2304)` float32.

Output directory: `$HOME/scratch/epic_slowfast_features/`

---

## Current state (as of 2026-07-27 ~09:50)

### Completed outputs

| File | Size | Status |
|------|------|--------|
| `feat_D1_test_1clip.npz` | 3.9M | done (1-clip only) |
| `feat_D1_train_1clip.npz` | 14M | done (1-clip only) |
| `feat_D2_test_1clip.npz` | 6.7M | done (1-clip only) |
| `feat_D2_train_1clip.npz` | 23M | done (1-clip only) |
| `feat_D3_test_1clip.npz` | 8.6M | done (1-clip only) |
| `feat_D3_train_1clip.npz` | 35M | done (1-clip only) |
| `feat_D3_test_3clip.npz` | 26M | **done** (974, 3, 2304) |

### 3-clip files still needed

- `feat_D3_train_3clip.npz` — **in progress** (job 66491355 running, batch 26/244 at time of writing)
- `feat_D1_train_3clip.npz` — pending (job 66491358)
- `feat_D1_test_3clip.npz` — pending (job 66491359)
- `feat_D2_train_3clip.npz` — pending (job 66491362)
- `feat_D2_test_3clip.npz` — pending (job 66491366)

---

## Active job chain (submitted 2026-07-27)

Jobs submitted via `submit_3clip.sh`. All 11 jobs are in the queue with dependencies.

| Job ID | Step | Depends on | State |
|--------|------|-----------|-------|
| 66491355 | D3 train extract | — | RUNNING (ng20304, started 09:07, dies 13:07) |
| 66491356 | P22 cleanup | 66491355 | Dependency |
| 66491357 | Untar P08 (all 28 vids) | 66491356 | Dependency |
| 66491358 | D1 train extract | 66491357 | Dependency |
| 66491359 | D1 test extract | 66491357 | Dependency |
| 66491360 | P08 cleanup | 66491358 + 66491359 | Dependency |
| 66491361 | Untar P01 train vids | 66491360 | Dependency |
| 66491362 | D2 train extract | 66491361 | Dependency |
| 66491363 | P01 train cleanup | 66491362 | Dependency |
| 66491365 | Untar P01 test vids | 66491363 | Dependency |
| 66491366 | D2 test extract | 66491365 | Dependency |
| 66491367 | P01 test cleanup | 66491366 | Dependency |

### Walltime risk on D3 train

D3 train has 244 batches. At ~60s/batch observed so far, estimated total ~245 min.
Job walltime is 4h (dies at 13:07). **May time out by ~10-15 min.**

If it times out: resubmit D3 train with `--time=05:00:00` and resubmit the full
downstream chain (see "How to resubmit" below).

---

## Key facts

### Domain → participant mapping

| Domain | Participant | Train videos | Test videos |
|--------|-------------|-------------|------------|
| D1 | P08 | P08_01-08, P08_11-13, P08_18-28 (22 vids) | P08_09-10, P08_14-17 (6 vids) |
| D2 | P01 | P01_01-10, P01_16-19 (14 vids) | P01_11-15 (5 vids) |
| D3 | P22 | P22_05-17 (13 vids) | P22_01-04 (4 vids, already done) |

Train and test use **completely disjoint video sets** for all domains.

### Inode constraints (quota: 1,000,000 on /lustre07)

Baseline (no frames staged): ~112,319 inodes used.

| Split staged | Inodes needed | Peak total | Safe? |
|-------------|--------------|------------|-------|
| D3 train (P22_05-17) | 711,816 | 824,135 | OK |
| D1 train+test (all P08) | 697,993 | 810,312 | OK |
| D2 train (P01 train vids only) | 816,784 | 929,103 | OK (70k headroom) |
| D2 test (P01 test vids only) | 186,433 | 298,752 | OK |

**CRITICAL**: P01 and P22 have extra `_1xx` tarballs (P01_101-109, P22_101-117)
NOT in any split. Never stage those. P08 has no extras — all 28 P08 tarballs are
in splits and safe to stage all at once.

D2 train + D2 test **cannot** be staged simultaneously (combined 1,003,217 >
887,681 available). They must be sequential chains.

### Resource allocation per extract job

| Resource | Value | Actual usage |
|----------|-------|-------------|
| GPU | a100_2g.10gb (9984 MiB) | 8228 MiB (82%) |
| RAM (--mem) | 16G | ~9.7 GB RSS peak |
| CPUs | 4 | ~6% avg (I/O bound) |
| batch_size | 16 | 48 effective clips/fwd pass |
| n_clips | 3 | linspace per segment |
| Walltime | 4h | D3 train may need 5h |

The 8G RAM allocation failed with OOM (MaxRSS 8.17 GB). 16G is required.
GPU memory is tight at 82% — do not increase batch_size.
SM utilization was 28% — bottleneck is Lustre I/O, not GPU compute.

---

## Scripts (all in $HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/)

| Script | Purpose |
|--------|---------|
| `extract_features.py` | Main extraction script |
| `extract_features.slurm` | SLURM job: GPU=a100_2g.10gb, mem=16G, time=4h |
| `untar_split.slurm` | SLURM job: stage specific video tarballs |
| `cleanup_p08_frames.sh` | SLURM job: rm P08 frames after extraction |
| `cleanup_p01_frames.sh` | SLURM job: rm P01 frames after extraction |
| `cleanup_p22_frames.sh` | SLURM job: rm P22 frames after extraction |
| `submit_3clip.sh` | Master script: submits all 11 jobs with dependencies |

---

## How to check status

```bash
squeue -u $USER --format="%.10i %.15j %.8T %.10M %.12l %R"
tail -f $HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/epic_slowfast-<JOBID>.out
ls -lh $HOME/scratch/epic_slowfast_features/
```

Check actual RSS of a running job:
```bash
sstat -j <JOBID>.batch --format="JobID,MaxRSS" --noheader
```

Check staged frames:
```bash
ls $HOME/scratch/EPICKITCHENS_frames/
lfs quota -u zahrav /lustre07
```

---

## How to resubmit from scratch (if chain fails)

### Step 1 — check what is staged and what outputs exist

```bash
ls $HOME/scratch/EPICKITCHENS_frames/
ls $HOME/scratch/epic_slowfast_features/feat_*3clip*
```

### Step 2 — if P22 frames are staged but D3 train not done

D3 train (P22_05-17) may still be staged. Submit directly:

```bash
cd $HOME/projects/def-jjclark/zahrav/datasets/Epic-Kitchens
# If D3 train timed out, increase walltime first:
# edit extract_features.slurm: --time=05:00:00
bash submit_3clip.sh
```

`submit_3clip.sh` always starts from D3 train and chains the full pipeline.
It is safe to re-run — it submits fresh jobs regardless of prior state.

### Step 3 — if P22 frames were cleaned up but D3 train not done

Re-stage P22 train frames first (login node, no SLURM needed):

```bash
bash untar_frames.sh "" "" P22
# Wait for it to finish, then:
bash submit_3clip.sh
```

**Warning**: `untar_frames.sh` stages ALL P22 tarballs including P22_101-117
extras. Check inode quota first — only safe if baseline is ~112k (no other frames staged).
Better to use the selective approach:

```bash
sbatch untar_split.slurm P22 P22_05 P22_06 P22_07 P22_08 P22_09 P22_10 P22_11 P22_12 P22_13 P22_14 P22_15 P22_16 P22_17
# then after that job completes:
bash submit_3clip.sh
```

### Step 4 — if D3 train is done but chain failed partway

Check which 3clip files exist:
```bash
ls $HOME/scratch/epic_slowfast_features/feat_*3clip*
```

Edit `submit_3clip.sh` to comment out completed stages, then re-run.
Or submit individual extract jobs manually:

```bash
# D1 train + test (after P08 staged):
JTR=$(sbatch --parsable extract_features.slurm D1 --splits train)
JTE=$(sbatch --parsable extract_features.slurm D1 --splits test)
sbatch --dependency=afterok:$JTR:$JTE cleanup_p08_frames.sh
```

---

## Segment counts and estimated runtimes

| Split | Segments | Batches (bs=16) | Est. runtime (@60s/batch) |
|-------|----------|----------------|--------------------------|
| D3 train | 3897 | 244 | ~245 min (4h 5m) — needs 5h walltime |
| D1 train | 1543 | 97 | ~97 min |
| D1 test | 435 | 27 | ~27 min |
| D2 train | 2495 | 156 | ~156 min |
| D2 test | 750 | 47 | ~47 min |

D3 train needs `--time=05:00:00`. All others fit within 4h.

---

## Known issues / history

- **First attempt (job 66490580)**: OOM after 21 min. Cause: `--mem=8G` too small.
  Actual peak RSS = 8.17 GB. Fix: bumped to `--mem=16G`.
- **GPU was a100_1g.5gb originally**: upgraded to `a100_2g.10gb` for OOM safety
  (previous jobs had anomalous GPU contention on the 1g slice).
- **batch_size=16 default**: earlier successful jobs used `--batch_size 8` explicitly.
  With 16G RAM and a100_2g.10gb, batch_size=16 is safe but GPU is at 82% memory.
  Do not increase batch_size further.
- **D3 train walltime**: at 60s/batch × 244 batches = ~245 min. The 4h limit
  (240 min) is tight. If it times out, set `--time=05:00:00` in extract_features.slurm
  before resubmitting.
