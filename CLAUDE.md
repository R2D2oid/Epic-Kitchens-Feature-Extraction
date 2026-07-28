# EPIC-Kitchens Feature Extraction — Claude Context

## Key paths
- Raw tarballs: `~/scratch/EPICKITCHENS/{P01,P08,P22}/rgb_frames/*.tar`
- Staged frames (temp): `~/scratch/EPICKITCHENS_frames/{video_id}/`
- MM-SADA split pickles: `~/scratch/MM-SADA_Domain_Adaptation_Splits/D{1,2,3}_{train,test}.pkl`
- Feature outputs: `~/scratch/epic_slowfast_features/feat_{Dx}_{split}_{N}clip.npz`
- Beton outputs (3-clip): `./ffcv/`  |  (1-clip legacy): `./ffcv_1clip/`
- Python venv: `~/scratch/envs/epic_extract/` (torch + pytorchvideo)
- numpy available via: `/home/zahrav/VIDRAM/bin/python3`

## Domain → participant mapping
- D1 = P08, D2 = P01, D3 = P22

## Constraints
- `~/scratch` hard inode limit: **1,000,000**. P01 alone is ~780k frames. Never stage D2 train + test simultaneously.
- GPU: `a100_2g.10gb` MIG slice (9984 MiB). Do not exceed `batch_size=16`.
- CPU RAM: `--mem=16G` required — 8G causes OOM in DataLoader.
- `cleanup_p01_frames.sh` needs `--time=02:00:00` — P01_18 has 221k frames, slow to delete on Lustre.

## Resume extraction
```bash
bash continue_3clip.sh   # detects completed .npz, submits only missing jobs
```

## Output spec
- Shape: `(N, 3, 2304) float32` — 3 linspace clips × (2048 slow + 256 fast)
- NPZ keys: `feat`, `verb`, `uid`, `video_id`
- Beton fields: `feat`, `label [domain_idx, verb_class]`, `uid`
