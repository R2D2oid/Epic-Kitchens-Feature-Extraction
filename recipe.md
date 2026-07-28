# Feature Extraction Recipe — EPIC-Kitchens MM-SADA SlowFast 3-clip

Re-run this from scratch at any time. All paths are on the Narval cluster
(`narval.computecanada.ca`, user `zahrav`).

---

## Paths

| Role | Path |
|------|------|
| Raw frame tarballs | `~/scratch/EPICKITCHENS/{P01,P08,P22}/rgb_frames/*.tar` |
| MM-SADA split pickles | `~/scratch/MM-SADA_Domain_Adaptation_Splits/D{1,2,3}_{train,test}.pkl` |
| Staged frames (temp) | `~/scratch/EPICKITCHENS_frames/{video_id}/frame_*.jpg` |
| Python venv | `~/scratch/envs/epic_extract/` (torch + pytorchvideo) |
| Scripts | `~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/` |
| **Output** | `~/scratch/epic_slowfast_features/feat_{Dx}_{split}_3clip.npz` |

---

## Domain → Participant mapping

| Domain | Participant | Train videos | Test videos |
|--------|-------------|-------------|------------|
| D1 | P08 | P08_01–08, P08_11–13, P08_18–28 | P08_09, P08_10, P08_14–17 |
| D2 | P01 | P01_01–10, P01_16–19 | P01_11–15 |
| D3 | P22 | P22_05–17 | P22_01–04 |

---

## Lustre inode constraint

`~/scratch` hard quota: **1,000,000 inodes**.
D2 train (14 videos, ~560k frames) + D2 test (5 videos, ~220k frames) together
exceed the quota. **Stage and extract each split separately; clean up before
staging the next.**

---

## Quick resume (recommended)

`continue_3clip.sh` detects which `.npz` files already exist and submits only
the missing jobs with correct dependencies:

```bash
cd ~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens
bash continue_3clip.sh
```

Check progress with `squeue -u $USER`.

---

## Manual step-by-step (if re-running from scratch)

### D3 train + test (P22)

```bash
EK=~/projects/def-jjclark/zahrav/datasets/Epic-Kitchens
J1=$(sbatch --parsable --time=02:00:00 $EK/untar_split.slurm P22 \
      P22_01 P22_02 P22_03 P22_04 \
      P22_05 P22_06 P22_07 P22_08 P22_09 P22_10 P22_11 P22_12 P22_13 P22_14 P22_15 P22_16 P22_17)
J2=$(sbatch --parsable --dependency=afterok:$J1 --time=06:00:00 \
      $EK/extract_features.slurm D3 --splits train test)
J3=$(sbatch --parsable --dependency=afterok:$J2 $EK/cleanup_p22_frames.sh)
```

### D1 train + test (P08)

```bash
J4=$(sbatch --parsable --dependency=afterok:$J3 --time=02:00:00 $EK/untar_split.slurm P08 \
      P08_01 P08_02 P08_03 P08_04 P08_05 P08_06 P08_07 P08_08 \
      P08_09 P08_10 P08_11 P08_12 P08_13 P08_14 P08_15 P08_16 P08_17 \
      P08_18 P08_19 P08_20 P08_21 P08_22 P08_23 P08_24 P08_25 P08_26 P08_27 P08_28)
J5=$(sbatch --parsable --dependency=afterok:$J4 --time=03:00:00 \
      $EK/extract_features.slurm D1 --splits train)
J6=$(sbatch --parsable --dependency=afterok:$J4 --time=01:30:00 \
      $EK/extract_features.slurm D1 --splits test)
J7=$(sbatch --parsable --dependency=afterok:$J5:$J6 $EK/cleanup_p08_frames.sh)
```

### D2 train (P01 train) — stage, extract, clean before D2 test

```bash
J8=$(sbatch --parsable --dependency=afterok:$J7 --time=03:00:00 $EK/untar_split.slurm P01 \
      P01_01 P01_02 P01_03 P01_04 P01_05 P01_06 P01_07 \
      P01_08 P01_09 P01_10 P01_16 P01_17 P01_18 P01_19)
J9=$(sbatch --parsable --dependency=afterok:$J8 --time=06:00:00 \
      $EK/extract_features.slurm D2 --splits train)
J10=$(sbatch --parsable --dependency=afterok:$J9 $EK/cleanup_p01_frames.sh)
```

### D2 test (P01 test)

```bash
J11=$(sbatch --parsable --dependency=afterok:$J10 --time=02:00:00 $EK/untar_split.slurm P01 \
       P01_11 P01_12 P01_13 P01_14 P01_15)
J12=$(sbatch --parsable --dependency=afterok:$J11 --time=02:00:00 \
       $EK/extract_features.slurm D2 --splits test)
J13=$(sbatch --parsable --dependency=afterok:$J12 $EK/cleanup_p01_frames.sh)
```

---

## GPU / resource requirements

| Resource | Value | Notes |
|----------|-------|-------|
| GPU | `a100_2g.10gb` (MIG slice) | ~8.2 GB used at batch_size=16 |
| CPU RAM | 16 GB | 8 GB causes OOM in DataLoader |
| CPU cores | 4 | For parallel JPEG decode (num_workers=4) |
| batch_size | 16 | Do not increase — GPU at 82% memory |
| n_clips | 3 | Clips per segment |

---

## Verify outputs

```bash
/home/zahrav/VIDRAM/bin/python3 -c "
import numpy as np
base = '/home/zahrav/scratch/epic_slowfast_features'
for f in ['feat_D3_train_3clip','feat_D3_test_3clip',
          'feat_D1_train_3clip','feat_D1_test_3clip',
          'feat_D2_train_3clip','feat_D2_test_3clip']:
    d = np.load(f'{base}/{f}.npz')
    arr = d['feat']
    ok = arr.ndim==3 and arr.shape[1]==3 and arr.shape[2]==2304 and arr.dtype=='float32'
    print(f'[{\"OK\" if ok else \"FAIL\"}] {f}: {arr.shape}  {arr.dtype}')
"
```

Expected shapes:

| File | Shape |
|------|-------|
| feat_D3_train_3clip.npz | (3897, 3, 2304) |
| feat_D3_test_3clip.npz | (974, 3, 2304) |
| feat_D1_train_3clip.npz | (1543, 3, 2304) |
| feat_D1_test_3clip.npz | (435, 3, 2304) |
| feat_D2_train_3clip.npz | (2495, 3, 2304) |
| feat_D2_test_3clip.npz | (750, 3, 2304) |

---

## Known pitfalls

- **P01_18** has 221,566 frames — the largest single video. Untar alone takes
  ~100 min; give the P01 train untar job at least `--time=03:00:00`.
- **cleanup_p01_frames.sh** needs `--time=02:00:00`; 10 min is not enough to
  delete 221k small JPEG files on Lustre.
- If any job in the dependency chain fails, all downstream jobs are
  auto-cancelled. Check with `sacct -j <jobid>` and resubmit the broken link
  plus everything after it (or just re-run `continue_3clip.sh`).
