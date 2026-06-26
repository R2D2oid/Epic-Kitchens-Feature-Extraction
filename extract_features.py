#!/usr/bin/env python
"""
extract_features.py — SlowFast (Kinetics-400) RGB feature extraction for the
EPIC-Kitchens MM-SADA domain-generalization benchmark (D1/D2/D3).

This is a STANDALONE GPU step. It deliberately does NOT share the ffcv/classify
environment: it only needs torch + pytorchvideo + pillow. It writes plain .npz
feature dumps that `make_epic_betons.py` (ffcv env, no GPU) turns into betons.

What it does
------------
For every action segment in the MM-SADA splits (D{1,2,3}_{train,test}.pkl):
  1. locate the RGB frames for that segment's video,
  2. deterministically sample a 32-frame clip (interval 2, centered),
  3. run SlowFast-R50 (K400 pretrained) and grab the 2304-d pooled feature
     (2048 slow + 256 fast) — the standard SlowFast RGB embedding, the same
     feature family SimMMDG/MOOSA use (equivalent, not bit-identical: we use the
     pytorchvideo torchhub checkpoint instead of SimMMDG's patched mmaction2).

Sampling is val-style (deterministic, center crop, no flip, num_clips=1) for ALL
splits, so frozen features carry no train-time augmentation randomness.

Output: one feat_{Dx}_{split}.npz per (domain, split) with arrays
  feat (N, 2304) float32, verb (N,) int64, uid (N,) int64, video_id (N,) <U16.

Frames must be UNTARRED FIRST by the separate CPU-only `untar_frames.slurm`
job into <frames_dir>/<video_id>/frame_*.jpg. This GPU job does NO untarring —
that keeps the (expensive, fairshare-billed) GPU off the slow I/O path, so it is
not held idle while tarballs unpack. Untar = CPU job; extract = GPU job.
"""
import argparse
import os
import glob

import numpy as np
import pandas as pd
import torch
from PIL import Image

# ----------------------------------------------------------------------------- #
# Config — matches SimMMDG's MM-SADA setup
# ----------------------------------------------------------------------------- #
DOMAIN2PART = {"D1": "P08", "D2": "P01", "D3": "P22"}   # MM-SADA kitchens
NUM_FRAMES  = 32      # SlowFast clip_len
FRAME_STEP  = 2       # frame_interval (so a clip spans 64 raw frames)
ALPHA       = 4       # slow/fast speed ratio (fast keeps all 32, slow keeps 8)
SIDE_SIZE   = 256     # resize short side
CROP_SIZE   = 224     # center crop (SimMMDG val pipeline uses 224)
# pytorchvideo K400 normalization (matches the torchhub slowfast_r50 checkpoint;
# NOT mmaction's [123.675,...] — we must match whatever checkpoint we load).
MEAN = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
STD  = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)
FEAT_DIM = 2304


def sample_indices(start_frame, stop_frame):
    """Deterministic 32-frame indices for a segment, val-style (centered).

    A clip nominally spans NUM_FRAMES*FRAME_STEP = 64 raw frames. If the segment
    is at least that long we center a strided 64-frame window inside it; if it is
    shorter we evenly sample 32 indices across the whole segment (with clamping).
    Frame indices are 1-based to match frame_{:010}.jpg naming.
    """
    start_frame = int(start_frame)
    stop_frame  = int(stop_frame)
    span = NUM_FRAMES * FRAME_STEP            # 64
    seg_len = stop_frame - start_frame + 1
    if seg_len >= span:
        s = start_frame + (seg_len - span) // 2
        idx = [s + i * FRAME_STEP for i in range(NUM_FRAMES)]
    else:
        idx = np.linspace(start_frame, stop_frame, NUM_FRAMES)
        idx = np.round(idx).astype(int).tolist()
    # clamp into the valid [start, stop] range just in case
    return [min(max(i, start_frame), stop_frame) for i in idx]


def load_clip(frame_dir, indices):
    """Load frames -> tensor (C, T, H, W) float in [0,1], resized + center-cropped."""
    imgs = []
    for i in indices:
        p = os.path.join(frame_dir, f"frame_{i:010d}.jpg")
        if not os.path.exists(p):
            # tolerate a missing edge frame by reusing the previous one
            if imgs:
                imgs.append(imgs[-1])
                continue
            raise FileNotFoundError(p)
        im = Image.open(p).convert("RGB")
        # resize short side to SIDE_SIZE
        w, h = im.size
        if w < h:
            nw, nh = SIDE_SIZE, int(round(h * SIDE_SIZE / w))
        else:
            nw, nh = int(round(w * SIDE_SIZE / h)), SIDE_SIZE
        im = im.resize((nw, nh), Image.BILINEAR)
        # center crop CROP_SIZE
        left = (nw - CROP_SIZE) // 2
        top  = (nh - CROP_SIZE) // 2
        im = im.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
        imgs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0))
    # list[T] of (H,W,C) -> (C,T,H,W)
    clip = torch.stack(imgs, dim=0).permute(3, 0, 1, 2)
    clip = (clip - MEAN) / STD
    return clip


def pack_pathways(clip):
    """SlowFast input: [slow (T/ALPHA frames), fast (T frames)]. clip:(C,T,H,W)."""
    fast = clip
    slow_idx = torch.linspace(0, clip.shape[1] - 1, clip.shape[1] // ALPHA).long()
    slow = torch.index_select(clip, 1, slow_idx)
    return [slow, fast]


def build_model(device):
    """SlowFast-R50 K400; hook the 2304-d pooled feature that feeds the head.

    Load via the installed `pytorchvideo` package (NOT torch.hub.load) so it works
    on offline compute nodes — torch.hub would try to fetch the repo from GitHub.
    The pretrained weights are fetched from a URL the first time; pre-warm the
    torch cache on the login node so the compute node finds them locally (see
    extract_features.slurm). Set TORCH_HOME to point at that cache.
    """
    from pytorchvideo.models.hub import slowfast_r50
    model = slowfast_r50(pretrained=True)
    model = model.eval().to(device)

    captured = {}
    # head.proj is the final Linear(2304 -> 400); its INPUT is the pooled feature.
    head = model.blocks[-1]
    def hook(_module, inp, _out):
        captured["feat"] = inp[0].detach()
    head.proj.register_forward_hook(hook)
    return model, captured


@torch.no_grad()
def extract_segment(model, captured, clip, device):
    inputs = [p.unsqueeze(0).to(device) for p in pack_pathways(clip)]
    model(inputs)
    # ResNetBasicHead feeds proj a tensor shaped (B,1,1,1,2304); flatten to (2304,)
    feat = captured["feat"].reshape(1, -1)
    assert feat.shape[1] == FEAT_DIM, f"unexpected feat dim {feat.shape}"
    return feat[0].float().cpu().numpy()


def process_domain_split(domain, split, splits_dir, frames_dir, out_dir,
                         model, captured, device):
    pkl = os.path.join(splits_dir, f"{domain}_{split}.pkl")
    df = pd.read_pickle(pkl)
    feats, verbs, uids, vids = [], [], [], []

    for video_id, g in df.groupby("video_id"):
        # frames pre-staged by untar_frames.slurm at <frames_dir>/<video_id>/
        frame_dir = os.path.join(frames_dir, video_id)
        if not _has_frames(frame_dir):
            print(f"  [skip] no staged frames at {frame_dir} "
                  f"({len(g)} segments lost) — run untar_frames.slurm first", flush=True)
            continue
        for _, row in g.iterrows():
            idx = sample_indices(row["start_frame"], row["stop_frame"])
            clip = load_clip(frame_dir, idx)
            feats.append(extract_segment(model, captured, clip, device))
            verbs.append(int(row["verb_class"]))
            uids.append(int(row["uid"]))
            vids.append(video_id)
        print(f"  {video_id}: {len(g)} segments done (running total {len(feats)})",
              flush=True)

    out = os.path.join(out_dir, f"feat_{domain}_{split}.npz")
    np.savez(out,
             feat=np.asarray(feats, dtype=np.float32),
             verb=np.asarray(verbs, dtype=np.int64),
             uid=np.asarray(uids, dtype=np.int64),
             video_id=np.asarray(vids))
    print(f"[saved] {out}  feat={np.asarray(feats).shape}", flush=True)


def _has_frames(frame_dir):
    return os.path.isdir(frame_dir) and bool(
        glob.glob(os.path.join(frame_dir, "frame_*.jpg")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir",
                    default="/home/zahrav/scratch/MM-SADA_Domain_Adaptation_Splits")
    ap.add_argument("--frames_dir",
                    default="/home/zahrav/scratch/EPICKITCHENS_frames",
                    help="staged frames: <frames_dir>/<video_id>/frame_*.jpg "
                         "(produced by untar_frames.sh)")
    ap.add_argument("--out_dir",
                    default="/home/zahrav/scratch/epic_slowfast_features")
    ap.add_argument("--domains", nargs="+", default=["D1", "D2", "D3"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}", flush=True)
    model, captured = build_model(device)

    for domain in args.domains:
        for split in args.splits:
            print(f"=== {domain} {split} ===", flush=True)
            process_domain_split(domain, split, args.splits_dir, args.frames_dir,
                                 args.out_dir, model, captured, device)


if __name__ == "__main__":
    main()
