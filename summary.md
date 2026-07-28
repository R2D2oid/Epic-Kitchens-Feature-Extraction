# SlowFast Feature Extraction — Paper/Thesis Notes

## Backbone

We use a **SlowFast-R101 8×8** network pretrained on Kinetics-400, matching
the checkpoint (`SLOWFAST_8x8_R101.pyth`) used by ARGO1M for Ego4D features.
The backbone is run in inference mode (BatchNorm frozen) with no finetuning.

## Feature representation

For each action segment we extract a **2304-dimensional** pooled feature vector
by registering a forward hook on the linear projection layer of the
classification head, capturing the pooled representation before the final
class scores. The 2304 dimensions correspond to the concatenation of the slow
pathway output (2048-d) and the fast pathway output (256-d).

## Temporal sampling

Each action segment is represented by **3 clips** sampled at uniformly spaced
(linspace) temporal positions within the segment boundaries. This mirrors the
`n_action_subsample=3` strategy used in the ARGO1M feature dataset. Each clip
consists of 32 frames sampled at stride 2 (spanning 64 raw frames), centered
at the sampled position, with frame indices clamped to the segment boundary for
short segments.

## Spatial preprocessing

Frames are resized so the short side is 256 pixels (bilinear interpolation),
then center-cropped to 224×224. Pixel values are normalised with mean
(0.45, 0.45, 0.45) and standard deviation (0.225, 0.225, 0.225) per channel,
matching the Kinetics-400 statistics used during pretraining.

## SlowFast pathway split

The fast pathway receives all 32 frames (T=32). The slow pathway subsamples
every α=4 frames, receiving 8 frames (T/α=8), consistent with the 8×8
designation of the checkpoint.

## Dataset and domain split

Features are extracted for the **EPIC-Kitchens MM-SADA** benchmark under the
three standard domain splits:

| Domain | Participant | Train segments | Test segments |
|--------|-------------|---------------:|-------------:|
| D1     | P08         | 1,543          | 435          |
| D2     | P01         | 2,495          | 750          |
| D3     | P22         | 3,897          | 974          |

Segment annotations are taken from the MM-SADA domain-adaptation splits
(`.pkl` files), which provide `start_frame`, `stop_frame`, `verb_class`, and
`uid` per segment.

## Output format

Each split is saved as a compressed NumPy archive
`feat_{Dx}_{split}_3clip.npz` containing:

| Key        | Shape             | Dtype   | Description                         |
|------------|-------------------|---------|-------------------------------------|
| `feat`     | (N, 3, 2304)      | float32 | Per-segment per-clip feature vectors |
| `verb`     | (N,)              | int64   | Verb class label                    |
| `uid`      | (N,)              | int64   | Unique segment identifier           |
| `video_id` | (N,)              | str     | Source video identifier             |
