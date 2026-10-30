# Step 1 notes: robust row assembly (30 Oct 2026)

All numbers come from files in `cache/` (committed) produced by the scripts named here. Photos were not used to set or choose anything.

## What was found
- W4P1 (diagnosis only): rows break at the wide gatra gaps; the right half of a line sits 9 to 39 px off the left half, above the old tolerance of 0.55 digit heights. The skew estimate was fine (-3.0 deg, then 0.0). See `scripts/dump_w4p1_skew.py`, `cache/detections/W4P1_R7.json`.
- `assemble.assemble_column` kept rows only while the next note was within 0.55 x digit height of the last note; handwritten lines drift more than that over a gatra gap.

## What was changed (`pipeline/assemble.py`, all switchable)
- A, `K_TOL = 0.35` (on): tolerance = 0.35 x line pitch, never below the old rule, never above 0.45 x pitch. Chosen on val by a rule fixed beforehand (`pipeline/grid_assemble_hw.py` header). Val SER %, baseline / A / A+B: s=0.25 4.39 / 4.33 / 4.97; s=0.75 16.38 / 9.72 / 9.84; s=1.0 26.57 / 15.88 / 15.08.
- B, `FIT_N` (off): rejected on val (0.58 points worse than baseline at s=0.25, limit 0.3). `HDIG_MID` (off): no gain (threshold 1.0 point).
- C, `C_TOL` (off): tested against A through the full `assemble()` in both column modes (`pipeline/grid_c_hw.py`, rule frozen first, `cache/bench/gridC_train.txt`). No cell passed the 1.0-point adoption threshold (best kept cell 0.35 / gap 12: GAP score 14.64% vs 14.60% for A alone in `single` mode), so C stays off; the code stays as a switch.
- `COLUMN_MODE` ('auto' default, 'single' available). On the wide-gap single-column test pages (GAP) `single` roughly halves the SER compared with `auto` (A rules: 14.60% vs 28.77%, mean of s=0.75 and s=1.0 over three offsets), because `auto` splits 718 of 1800 of them into two columns. Cost on Level-1 pages that contain the 2 real two-column pages of the subset: L1 SER at s=0 1.04% -> 2.09%.

## Known limitation: the one/two-column decision (`_assemble_cols`)
Column bench (`pipeline/test_assemble_cols_hw.py`, train, seed 1; frozen before running; results in `cache/bench/cols_train_*.txt`):

| | baseline rules | A |
|---|---|---|
| lost 2-col (two real columns, of 900) | 325 | 246 |
| false 2-col (one column with a wide gap in every line, of 1800) | 673 | 718 |

Aligned rows cannot tell two columns from one column with a wide gap by geometry alone: the best single threshold on the existing cue gains +0.36 (split positives minus split negatives) against +0.33 now, and for large offsets the cue is no better than chance (AUC 0.36 to 0.57). A real fix needs a cue outside the boxes (printed vertical rule, section labels). All 21 handwritten sheets are single-column (their source PDFs are), so for the photos the risk is false splits; `COLUMN_MODE = 'single'` removes it. A known effect: on the 4 train pages KembangMayang, KembangWijaya-Kusuma, Kombangmara, Sekarteja (two real columns taken as one) A joins 9 left-column lines to right-column lines; no score change today.

## Reproduce
```
.venv/bin/python pipeline/snapshot_assemble.py GT.json out.json --compare cache/snapshots/baseline.json   # print pages, 310/377 exact
.venv/bin/python pipeline/grid_assemble_hw.py GT.json --split val --stride 1 --cells 0:0:0,0.35:4:0,0.35:0:0 --out val.csv
.venv/bin/python pipeline/test_assemble_cols_hw.py GT.json --split train --pairs 60 --out cols.csv
```
GT = `~/Downloads/kepatihan_finetune_files/ground_truth.json`.
