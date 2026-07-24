#!/usr/bin/env python
"""
extract_features.py — SlowFast (Kinetics-400) RGB feature extraction for the
EPIC-Kitchens MM-SADA domain-generalization benchmark (D1/D2/D3).

Backbone: SlowFast-R101 8x8 K400, matching the Ego4D pre-extracted features
used by ARGO1M (SLOWFAST_8x8_R101.pyth).

For each action segment, n_clips (default 3) clips are extracted at
linspace(start_frame, stop_frame, n_clips) centers, mirroring the ARGO1M
feature_dataset's n_action_subsample=3 index selection. Each clip is an
independent 32-frame window (stride 2, spans 64 raw frames) run through
SlowFast; the 2304-d pooled output (2048 slow + 256 fast) is captured before
the classification head.

Output: feat_{Dx}_{split}_{n_clips}clip.npz with arrays
  feat     (N, n_clips, 2304) float32
  verb     (N,) int64
  uid      (N,) int64
  video_id (N,) <U16
"""
import argparse
import os
import glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

DOMAIN2PART = {"D1": "P08", "D2": "P01", "D3": "P22"}
NUM_FRAMES  = 32
FRAME_STEP  = 2
ALPHA       = 4
SIDE_SIZE   = 256
CROP_SIZE   = 224
MEAN = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
STD  = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)
FEAT_DIM = 2304


def sample_clip_indices(start_frame, stop_frame, n_clips):
    """Return n_clips lists of 32 frame indices, centered at linspace positions.

    Mirrors ARGO1M feature_dataset's linspace(start_idx, end_idx, n_action_subsample)
    but operates on raw frame numbers instead of pre-computed feature indices.
    Each clip spans NUM_FRAMES * FRAME_STEP = 64 raw frames; frames are clamped
    to [start_frame, stop_frame] at the edges of short segments.
    """
    start_frame = int(start_frame)
    stop_frame  = int(stop_frame)
    span = NUM_FRAMES * FRAME_STEP
    centers = np.round(np.linspace(start_frame, stop_frame, n_clips)).astype(int)
    clips = []
    for c in centers:
        s = c - span // 2
        idx = [s + i * FRAME_STEP for i in range(NUM_FRAMES)]
        idx = [min(max(i, start_frame), stop_frame) for i in idx]
        clips.append(idx)
    return clips


def load_clip(frame_dir, indices):
    """Load frames -> tensor (C, T, H, W) float, resized + center-cropped."""
    imgs = []
    for i in indices:
        p = os.path.join(frame_dir, f"frame_{i:010d}.jpg")
        if not os.path.exists(p):
            if imgs:
                imgs.append(imgs[-1])
                continue
            raise FileNotFoundError(p)
        im = Image.open(p).convert("RGB")
        w, h = im.size
        if w < h:
            nw, nh = SIDE_SIZE, int(round(h * SIDE_SIZE / w))
        else:
            nw, nh = int(round(w * SIDE_SIZE / h)), SIDE_SIZE
        im = im.resize((nw, nh), Image.BILINEAR)
        left = (nw - CROP_SIZE) // 2
        top  = (nh - CROP_SIZE) // 2
        im = im.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
        imgs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0))
    clip = torch.stack(imgs, dim=0).permute(3, 0, 1, 2)
    clip = (clip - MEAN) / STD
    return clip


def pack_pathways(clip):
    """SlowFast input: [slow (T/ALPHA frames), fast (T frames)].

    Accepts (C,T,H,W) for a single clip or (B,C,T,H,W) for a batch; the time
    axis is dim -3 in both cases.
    """
    fast = clip
    t = clip.shape[-3]
    slow_idx = torch.linspace(0, t - 1, t // ALPHA).long()
    slow = torch.index_select(clip, -3, slow_idx)
    return [slow, fast]


def build_model(device):
    """SlowFast-R101 K400 8x8; hook the 2304-d pooled feature before the head.

    Matches the Ego4D SLOWFAST_8x8_R101.pyth checkpoint used by ARGO1M.
    Weights are fetched from dl.fbaipublicfiles.com on first run and cached in
    TORCH_HOME; pre-warm the cache on a login node so compute nodes work offline.
    """
    from pytorchvideo.models.hub import slowfast_r101
    model = slowfast_r101(pretrained=True)
    model = model.eval().to(device)

    captured = {}
    head = model.blocks[-1]
    def hook(_module, inp, _out):
        captured["feat"] = inp[0].detach()
    head.proj.register_forward_hook(hook)
    return model, captured


@torch.no_grad()
def extract_batch(model, captured, clips, device):
    """clips: (B, n_clips, C, T, H, W) -> (B, n_clips, FEAT_DIM) float32.

    Reshapes to (B*n_clips, C, T, H, W) for a single batched forward pass, then
    reshapes the captured pooled features back to (B, n_clips, FEAT_DIM).
    BatchNorm is in eval mode so each sample's output is batch-size-independent.
    """
    B, n_clips = clips.shape[0], clips.shape[1]
    clips_flat = clips.reshape(B * n_clips, *clips.shape[2:])
    inputs = [p.to(device, non_blocking=True) for p in pack_pathways(clips_flat)]
    model(inputs)
    feat = captured["feat"].reshape(B * n_clips, -1)
    assert feat.shape[1] == FEAT_DIM, f"unexpected feat dim {feat.shape}"
    feat = feat.reshape(B, n_clips, FEAT_DIM)
    return feat.float().cpu().numpy()


class SegmentClips(Dataset):
    """n_clips preprocessed clips per MM-SADA segment, for a (domain, split).

    Each __getitem__ returns a (n_clips, C, T, H, W) tensor of clips sampled at
    linspace positions within the segment — the same strategy as ARGO1M's
    n_action_subsample over pre-computed dense features. DataLoader workers
    parallelize the JPEG decode so the GPU forward pass is never I/O bound.
    """
    def __init__(self, df, frames_dir, n_clips):
        self.frames_dir = frames_dir
        self.n_clips = n_clips
        self.items = []
        for video_id, g in df.groupby("video_id"):
            if not _has_frames(os.path.join(frames_dir, video_id)):
                print(f"  [skip] no staged frames for {video_id} "
                      f"({len(g)} segments lost) — run untar_frames.sh first",
                      flush=True)
                continue
            for _, row in g.iterrows():
                self.items.append((video_id, int(row["start_frame"]),
                                   int(row["stop_frame"]), int(row["verb_class"]),
                                   int(row["uid"])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        video_id, start_frame, stop_frame, verb, uid = self.items[i]
        all_indices = sample_clip_indices(start_frame, stop_frame, self.n_clips)
        frame_dir = os.path.join(self.frames_dir, video_id)
        clips = torch.stack(
            [load_clip(frame_dir, idx) for idx in all_indices], dim=0
        )  # (n_clips, C, T, H, W)
        return clips, verb, uid, video_id


def process_domain_split(domain, split, splits_dir, frames_dir, out_dir,
                         model, captured, device, batch_size, num_workers,
                         n_clips):
    pkl = os.path.join(splits_dir, f"{domain}_{split}.pkl")
    df = pd.read_pickle(pkl)
    ds = SegmentClips(df, frames_dir, n_clips)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device == "cuda"),
                        drop_last=False)

    feats, verbs, uids, vids = [], [], [], []
    n_batches = len(loader)
    for b, (clips, verb_b, uid_b, vid_b) in enumerate(loader):
        feats.append(extract_batch(model, captured, clips, device))
        verbs.extend(verb_b.tolist())
        uids.extend(uid_b.tolist())
        vids.extend(list(vid_b))
        if b % 25 == 0 or b == n_batches - 1:
            total = sum(f.shape[0] for f in feats)
            print(f"  batch {b + 1}/{n_batches}  (running total {total} segments)",
                  flush=True)

    feat = (np.concatenate(feats, axis=0) if feats
            else np.zeros((0, n_clips, FEAT_DIM), dtype=np.float32))
    suffix = f"{n_clips}clip"
    out = os.path.join(out_dir, f"feat_{domain}_{split}_{suffix}.npz")
    np.savez(out,
             feat=feat.astype(np.float32, copy=False),
             verb=np.asarray(verbs, dtype=np.int64),
             uid=np.asarray(uids, dtype=np.int64),
             video_id=np.asarray(vids))
    print(f"[saved] {out}  feat={feat.shape}", flush=True)


def _has_frames(frame_dir):
    return os.path.isdir(frame_dir) and bool(
        glob.glob(os.path.join(frame_dir, "frame_*.jpg")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir",
                    default="/home/zahrav/scratch/MM-SADA_Domain_Adaptation_Splits")
    ap.add_argument("--frames_dir",
                    default="/home/zahrav/scratch/EPICKITCHENS_frames")
    ap.add_argument("--out_dir",
                    default="/home/zahrav/scratch/epic_slowfast_features")
    ap.add_argument("--domains", nargs="+", default=["D1", "D2", "D3"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--n_clips", type=int, default=3,
                    help="clips per segment (linspace centers); 3 matches ARGO1M n_action_subsample=3")
    ap.add_argument("--batch_size", type=int, default=16,
                    help="segments per GPU forward; each segment runs n_clips clips so "
                         "effective forward batch = batch_size * n_clips")
    ap.add_argument("--num_workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  batch_size={args.batch_size}  n_clips={args.n_clips}  "
          f"num_workers={args.num_workers}", flush=True)
    model, captured = build_model(device)

    for domain in args.domains:
        for split in args.splits:
            print(f"=== {domain} {split} ===", flush=True)
            process_domain_split(domain, split, args.splits_dir, args.frames_dir,
                                 args.out_dir, model, captured, device,
                                 args.batch_size, args.num_workers, args.n_clips)


if __name__ == "__main__":
    main()
