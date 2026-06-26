# MM-SADA splits (vendored copy)

Vendored from https://github.com/jonmun/MM-SADA_Domain_Adaptation_Splits — kept
here so feature extraction stays reproducible even if upstream disappears.

`D{1,2,3}_{train,test}.pkl` are pandas DataFrames of **action-segment
annotations**, one row per segment:

| column | meaning |
|--------|---------|
| `video_id`    | source video |
| `start_frame`, `stop_frame` | segment frame range (drives the 32-frame windowing) |
| `verb_class`  | label, 0–7 (take/put/open/close/wash/cut/mix/pour) |
| `uid`         | segment id |

`D{x}_train` vs `D{x}_test` is the only "split" part — *which segments* go where.
Already filtered to the 8 verbs and the D1/D2/D3 kitchens (P08/P01/P22).

`extract_features.py` reads these via `--splits_dir`. `UPSTREAM_README.md` and
`download_script.sh` are the original repo's files, kept for provenance.
