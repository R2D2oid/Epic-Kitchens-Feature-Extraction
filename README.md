# EPIC-Kitchens — MM-SADA SlowFast Feature Pipeline

SlowFast-R101 RGB feature extraction for the MM-SADA domain-generalization
benchmark (D1/D2/D3). Produces `.npz` feature dumps and FFCV `.beton` files
for downstream classification.

---

## Domain layout

| Domain | Participant | Train | Test |
|--------|-------------|------:|-----:|
| D1     | P08         | 1,543 | 435  |
| D2     | P01         | 2,495 | 750  |
| D3     | P22         | 3,897 | 974  |

8 verb classes (take, put, open, close, wash, cut, mix, pour). RGB only.

---

## Pipeline

```
~/scratch/EPICKITCHENS/P##/rgb_frames/P##_##.tar   (raw tarballs, via Globus)
        │
        │  untar_split.slurm
        ▼
~/scratch/EPICKITCHENS_frames/{video_id}/frame_*.jpg   (staged frames, temp)
        │
        │  extract_features.slurm  →  extract_features.py
        ▼
~/scratch/epic_slowfast_features/feat_{Dx}_{split}_3clip.npz   (durable)
        │
        │  make_epic_betons.slurm  →  make_epic_betons.py
        ▼
./ffcv/{Dx}_{split}_3clip.beton        (3-clip, current)
./ffcv_1clip/{Dx}_{split}_1clip.beton  (1-clip, legacy)
```

**Inode constraint:** `~/scratch` hard limit is 1M inodes. P01 alone is ~780k
frames. Stage and extract each split, then clean up before staging the next.

---

## Scripts

| Script | Where | Input → Output |
|--------|-------|----------------|
| `setup_env.sh` | login node, once | — builds `~/scratch/envs/epic_extract/` |
| `untar_split.slurm` | SLURM CPU | `P##_##.tar` → `EPICKITCHENS_frames/{video_id}/` |
| `extract_features.slurm` / `.py` | SLURM GPU | staged frames + MM-SADA split `.pkl` → `feat_{Dx}_{split}_3clip.npz` |
| `cleanup_p{01,08,22}_frames.sh` | SLURM | removes staged frames to free inodes |
| `make_epic_betons.slurm` / `.py` | SLURM CPU | `.npz` → `./ffcv/*.beton` |
| `continue_3clip.sh` | login node | detects what's done, submits only missing jobs with correct dependencies |

**To run or resume everything:**
```bash
bash continue_3clip.sh
```

---

## Feature details

- **Backbone:** SlowFast-R101 8×8, Kinetics-400 pretrained (`pytorchvideo`)
- **Feature dim:** 2304-d (2048 slow + 256 fast), hooked before the classifier head
- **Clips per segment:** 3, sampled at `linspace(start_frame, stop_frame, 3)` centers
- **Clip:** 32 frames, stride 2 (spans 64 raw frames); resize short-side 256 → center-crop 224; K400 norm
- **No augmentation** — val-style deterministic sampling for all splits

Matches ARGO1M's `n_action_subsample=3` / `SLOWFAST_8x8_R101.pyth` convention.

---

## Output format

| Variant | `.npz` feat shape | `.beton` location | `.beton` feat shape |
|---------|-------------------|-------------------|---------------------|
| 3-clip (current) | `(N, 3, 2304) float32` | `./ffcv/` | `(3, 2304)` |
| 1-clip (legacy)  | `(N, 2304) float32`    | `./ffcv_1clip/` | `(2304,)` |

Both `.npz` files live at `~/scratch/epic_slowfast_features/`.

### Beton field schema

Each `.beton` file has three fields per sample:

| Field | Type | Shape | Description |
|-------|------|-------|-------------|
| `feat` | float32 | `(3, 2304)` / `(2304,)` | SlowFast pooled embedding — 3 clips × 2304-d for 3-clip; flat 2304-d for 1-clip |
| `label` | int32 | `(2,)` | `[domain_idx, verb_class]` — see mappings below |
| `uid` | int32 | `(1,)` | EPIC-Kitchens segment UID, unique across all splits |

### Label mappings

**domain_idx** (label\[:, 0\]):

| Index | Domain | Participant |
|-------|--------|-------------|
| 0 | D1 | P08 |
| 1 | D2 | P01 |
| 2 | D3 | P22 |

**verb_class** (label\[:, 1\]), range 0–7. Multiple narration verbs map to each class:

| Index | Class | Example narration verbs |
|-------|-------|------------------------|
| 0 | get/take | get, take, get-in |
| 1 | put/place | put, place, put-back, put-away, replace |
| 2 | open | open |
| 3 | close | close, close-off |
| 4 | wash/clean | wash, wipe, clean, rinse, sponge |
| 5 | cut/chop | cut, chop, halve, stem, chop-off |
| 6 | mix/stir | mix, stir, mix-in, stir-in |
| 7 | pour | pour, pour-in |

### Usage

```python
from ffcv.loader import Loader, OrderOption
from ffcv.transforms import ToTensor
from ffcv.fields.decoders import NDArrayDecoder

loader = Loader(
    'ffcv/D1_train_3clip.beton',
    batch_size=64,
    num_workers=4,
    order=OrderOption.SEQUENTIAL,
    pipelines={
        'feat':  [NDArrayDecoder(), ToTensor()],
        'label': [NDArrayDecoder(), ToTensor()],
        'uid':   [NDArrayDecoder(), ToTensor()],
    }
)

for feat, label, uid in loader:
    # feat:  (B, 3, 2304) float32
    # label: (B, 2)       int32  — label[:, 0] = domain_idx, label[:, 1] = verb_class
    # uid:   (B, 1)       int32
    pass
```

---

## Data sources

- **RGB frames:** `~/scratch/EPICKITCHENS/P##/rgb_frames/*.tar` (Globus)
- **MM-SADA splits:** `~/scratch/MM-SADA_Domain_Adaptation_Splits/` — [jonmun/MM-SADA_Domain_Adaptation_Splits](https://github.com/jonmun/MM-SADA_Domain_Adaptation_Splits)
- **EPIC-100 annotations:** `./epic-kitchens-100-annotations/`

See `recipe.md` for full re-extraction instructions and known pitfalls.
