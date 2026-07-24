#!/usr/bin/env python
"""
make_epic_betons.py — pack SlowFast feature dumps into FFCV .beton files for
the EPIC-Kitchens MM-SADA DG benchmark.

Reads feat_{Dx}_{split}_{variant}.npz files from extract_features.py and writes
one .beton per file, named to match the NPZ suffix:

    feat_D1_train_3clip.npz  ->  D1_train_3clip.beton   feat shape (3, 2304)
    feat_D1_train_1clip.npz  ->  D1_train_1clip.beton   feat shape (2304,)

The beton feat field shape is auto-detected from the NPZ:
    (N, 2304)       -> NDArrayField(shape=(2304,))        flat/1clip
    (N, K, 2304)    -> NDArrayField(shape=(K, 2304))      multi-clip (K=3 for 3clip)

Fields written per beton:
    feat  : NDArrayField float32   — SlowFast embedding, shape as above
    label : NDArrayField (2,) int32 — [domain_idx, verb_class]
    uid   : NDArrayField (1,) int32 — EPIC segment uid

label layout -> classify.py DATASETS['epic']: domain_col=0, class_col=1.
"""
import argparse
import os
import glob

import numpy as np
from ffcv.fields import NDArrayField
from ffcv.writer import DatasetWriter

DOMAIN_IDX = {"D1": 0, "D2": 1, "D3": 2}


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
                      verb.astype(np.int32)], axis=1)   # (N, 2)
    uid_col = uid.astype(np.int32).reshape(n, 1)        # (N, 1)
    src = _Source(np.ascontiguousarray(feat, np.float32), label, uid_col)

    # auto-detect feat field shape from NPZ array dimensions
    feat_shape = feat.shape[1:]   # drop N: (2304,) or (K, 2304)
    writer = DatasetWriter(out_path, {
        "feat":  NDArrayField(shape=feat_shape,  dtype=np.dtype("float32")),
        "label": NDArrayField(shape=(2,),        dtype=np.dtype("int32")),
        "uid":   NDArrayField(shape=(1,),        dtype=np.dtype("int32")),
    }, num_workers=4)
    writer.from_indexed_dataset(src)
    print(f"[saved] {out_path}  N={n}  feat_shape={feat_shape}", flush=True)


def _npz_to_beton_name(npz_path):
    """feat_D1_train_3clip.npz -> D1_train_3clip.beton"""
    base = os.path.basename(npz_path)           # feat_D1_train_3clip.npz
    stem = base[len("feat_"):]                  # D1_train_3clip.npz
    return stem.replace(".npz", ".beton")       # D1_train_3clip.beton


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir",
                    default="/home/zahrav/scratch/epic_slowfast_features")
    ap.add_argument("--out_dir",
                    default="/home/zahrav/projects/def-jjclark/zahrav/datasets/Epic-Kitchens/ffcv")
    ap.add_argument("--variants", nargs="+", default=["3clip"],
                    help="suffixes to process, e.g. '3clip' or '1clip 3clip'")
    ap.add_argument("--domains", nargs="+", default=["D1", "D2", "D3"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for d in args.domains:
        didx = DOMAIN_IDX[d]
        for split in ("train", "test"):
            for variant in args.variants:
                npz_path = os.path.join(args.feat_dir,
                                        f"feat_{d}_{split}_{variant}.npz")
                if not os.path.exists(npz_path):
                    print(f"[skip] not found: {npz_path}", flush=True)
                    continue
                data = np.load(npz_path)
                beton_name = _npz_to_beton_name(npz_path)
                _write(os.path.join(args.out_dir, beton_name),
                       data["feat"], data["verb"], data["uid"], didx)


if __name__ == "__main__":
    main()
