# EPIC-Kitchens — MM-SADA DG feature prep

SlowFast RGB feature extraction for the **MM-SADA** domain-generalization
benchmark (the standard EPIC DG setup used by SimMMDG, MOOSA, etc.). Produces
FFCV betons for the accuracy-on-the-line / leave-one-domain-out `classify.py`
pipeline.

## Setup

| Domain | Kitchen | train | test |
|--------|---------|------:|-----:|
| D1     | P08     | 1543  | 435  |
| D2     | P01     | 2495  | 750  |
| D3     | P22     | 3897  | 974  |

- **8 verb classes** (`verb_class` 0–7): take, put, open, close, wash, cut, mix, pour.
- **RGB only** (audio/flow left out so they aren't a hidden confound).

## Feature extraction

**SlowFast-R50, Kinetics-400 pretrained** (`pytorchvideo` checkpoint). Per action
segment:

1. Deterministic **32-frame clip**, interval 2, centered on the segment.
2. Resize short-side **256** → center-crop **224**; K400 norm (mean .45, std .225).
3. Pack slow/fast pathways (ALPHA=4: slow=8 frames, fast=32).
4. Forward pass; grab the **2304-d pooled embedding** (2048 slow + 256 fast) that
   feeds the classifier head, via a hook on `blocks[-1].proj`.

One 2304-d vector per segment. Sampling is val-style (deterministic, no aug) for
**all** splits, so frozen features carry no train-time randomness.

> **Comparability:** same feature *family* as SimMMDG/MOOSA (K400 SlowFast RGB,
> MM-SADA splits, 8 verbs) but not bit-identical — they use a patched `mmaction2`
> R101 (needs `mmcv`, won't build vs torch 2.12); we use the clean `pytorchvideo`
> R50. Fine for a third OOD-predictor testbed; swap the checkpoint if exact
> SimMMDG accuracy reproduction is ever needed.

## Pipeline — run order

Untar (CPU/IO), extract (GPU), pack (CPU) are kept **separate** so the GPU never
sits idle unpacking tarballs (that burns fairshare / tanks cluster priority).
Run **one domain at a time** to stay under scratch's 1M-file inode cap.

### Step 0 — build the GPU venv (once, login node)
```bash
bash setup_env.sh        # fresh venv from the wheelhouse: torch, pytorchvideo, pandas, ...
```

### Step 1 — per domain (repeat for D1/P08, then D3/P22, then D2/P01)
`(D1,P08)` `(D2,P01)` `(D3,P22)`. Do **P01 alone** — ~1M frames, near the inode cap.
```bash
bash untar_frames.sh "" "" P08      # login node : tarballs -> ~/scratch/EPICKITCHENS_frames/<video_id>/
sbatch extract_features.slurm D1    # GPU job    : frames   -> ~/scratch/epic_slowfast_features/feat_D1_{train,test}.npz
rm -rf ~/scratch/EPICKITCHENS_frames/P08_*   # login node : free inodes once D1's .npz exist
```

### Step 2 — pack all domains into betons (once at the end, ffcv env)
```bash
python make_epic_betons.py          # .npz -> ./ffcv/{D1,D2,D3}_{train,val,test}.beton
```

The `.npz` dumps are the durable hand-off (tiny — vectors, not images), so frames
can be deleted after each domain and betons are built once at the end.

`val` = 15% carved deterministically from each MM-SADA train split; `test` = the
MM-SADA test split.

## Outputs / scripts

| File | Where it runs | Does |
|------|---------------|------|
| `untar_frames.sh`     | login node | untar P##_##.tar → per-video frame dirs |
| `extract_features.py` / `.slurm` | GPU job | frames → `feat_{Dx}_{split}.npz` |
| `make_epic_betons.py` | login node, ffcv env | `.npz` → `./ffcv/*.beton` |

Beton fields (read by `load_features` in `classify.py`):
`feat` NDArray(2304,) float32, `label` NDArray(2,) int32 = `[domain_idx, verb_class]`,
`uid` NDArray(1,) int32. → `DATASETS['epic']`: `domain_col=0`, `class_col=1`.

```bash
python classify.py --dataset epic --classifier svm --holdout D1
```

## Data sources

- **RGB frames**: `~/scratch/EPICKITCHENS/P##/rgb_frames/P##_##.tar` (`frame_{:010}.jpg`), via Globus.
- **MM-SADA splits**: vendored in `./mm_sada_splits/` (per-segment labels + frame
  ranges; see its README). Upstream: https://github.com/jonmun/MM-SADA_Domain_Adaptation_Splits
- **SlowFast K400 checkpoint**: `pytorchvideo` `slowfast_r50(pretrained=True)`.
- **EPIC-100 annotations**: `./epic-kitchens-100-annotations/` — https://github.com/epic-kitchens/epic-kitchens-100-annotations

## Citations

- **EPIC-Kitchens-100** — Damen et al., IJCV 2022.
- **MM-SADA** — Munro & Damen, CVPR 2020 (defines D1/D2/D3).
- **SlowFast** — Feichtenhofer et al., ICCV 2019.
- **PyTorchVideo** — Fan et al., ACM MM 2021.
- **SimMMDG** — Dong et al., NeurIPS 2023 (setup we mirror).
