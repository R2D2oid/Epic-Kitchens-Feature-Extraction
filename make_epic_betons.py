#!/usr/bin/env python
"""
make_epic_betons.py — pack SlowFast feature dumps into FFCV .beton files for the
EPIC-Kitchens MM-SADA DG benchmark, in the same shape classify.py expects.

Runs in the ffcv/classify environment (no GPU, no video deps). Reads the
feat_{Dx}_{split}.npz dumps from extract_features.py and writes, per domain:

    {D1,D2,D3}_train.beton   (85% of MM-SADA train, deterministic split)
    {D1,D2,D3}_val.beton     (15% of MM-SADA train — in-domain validation)
    {D1,D2,D3}_test.beton    (the MM-SADA test split)

Fields (read by load_features in classify.py):
    feat  : NDArrayField (2304,) float32   — flat SlowFast RGB embedding
            NB: a single vector per segment, NOT a (25,1024) sequence like
            ARGO1M. load_features flattens anyway, so this is fine.
    label : NDArrayField (2,) int32        — [domain_idx, verb_class]
    uid   : NDArrayField (1,) int32        — EPIC segment uid (bookkeeping)

label layout -> classify.py DATASETS['epic']: domain_col=0, class_col=1.
"""
import argparse
import os

import numpy as np
from ffcv.fields import NDArrayField
from ffcv.writer import DatasetWriter

DOMAIN_IDX = {"D1": 0, "D2": 1, "D3": 2}
FEAT_DIM = 2304
VAL_FRACTION = 0.15
SEED = 0


class _Source:
    """Minimal indexable dataset for ffcv DatasetWriter.from_indexed_dataset."""
    def __init__(self, feat, label, uid):
        self.feat, self.label, self.uid = feat, label, uid

    def __len__(self):
        return len(self.feat)

    def __getitem__(self, i):
        return (self.feat[i], self.label[i], self.uid[i])


def _write(out_path, feat, verb, uid, domain_idx):
    n = len(feat)
    label = np.stack([np.full(n, domain_idx, np.int32),
                      verb.astype(np.int32)], axis=1)            # (N,2)
    uid_col = uid.astype(np.int32).reshape(n, 1)                 # (N,1)
    src = _Source(np.ascontiguousarray(feat, np.float32), label, uid_col)
    writer = DatasetWriter(out_path, {
        "feat":  NDArrayField(shape=(FEAT_DIM,), dtype=np.dtype("float32")),
        "label": NDArrayField(shape=(2,),        dtype=np.dtype("int32")),
        "uid":   NDArrayField(shape=(1,),        dtype=np.dtype("int32")),
    }, num_workers=4)
    writer.from_indexed_dataset(src)
    print(f"[saved] {out_path}  N={n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir",
                    default="/home/zahrav/scratch/epic_slowfast_features")
    ap.add_argument("--out_dir",
                    default="/home/zahrav/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/ffcv")
    ap.add_argument("--domains", nargs="+", default=["D1", "D2", "D3"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    for d in args.domains:
        didx = DOMAIN_IDX[d]

        # ---- train -> train/val split (deterministic, stratified-ish by shuffle) ----
        tr = np.load(os.path.join(args.feat_dir, f"feat_{d}_train.npz"))
        feat, verb, uid = tr["feat"], tr["verb"], tr["uid"]
        n = len(feat)
        perm = rng.permutation(n)
        n_val = int(round(n * VAL_FRACTION))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        _write(os.path.join(args.out_dir, f"{d}_train.beton"),
               feat[train_idx], verb[train_idx], uid[train_idx], didx)
        _write(os.path.join(args.out_dir, f"{d}_val.beton"),
               feat[val_idx], verb[val_idx], uid[val_idx], didx)

        # ---- test (MM-SADA test split, untouched) ----
        te = np.load(os.path.join(args.feat_dir, f"feat_{d}_test.npz"))
        _write(os.path.join(args.out_dir, f"{d}_test.beton"),
               te["feat"], te["verb"], te["uid"], didx)


if __name__ == "__main__":
    main()
