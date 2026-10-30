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

## Final evaluation on the 21 photos (protocol committed first: `scripts/final_eval_assembly.py`, `scripts/cache_final_detections.py`)
One detection run (R7, CPU), cached in `cache/detections/photos_R7/` and `print_R7/`; all variants scored on the same boxes; results in `cache/final_eval/`. Final evaluation of this round: later assembly changes go to new writers.

| Handwriting, SER % mean / median | all 21 | writers 5+7 (6) |
|---|---|---|
| base_auto (original rules) | 27.92 / 26.83 | 14.45 / 16.03 |
| A_auto | 24.01 / 22.48 | 4.07 / 3.37 |
| AB_auto (ablation, not adopted) | 23.48 / 17.46 | 4.34 / 4.17 |
| base_single | 25.40 / 22.50 | 14.45 / 16.03 |
| A_single | 18.22 / 10.71 | 4.07 / 3.37 |

- PRIMARY, A_auto vs base_auto: gain +3.91 points (95% CI +1.04 to +7.26), 9 better / 3 worse / 9 equal, sign p = 0.146 -> NOT significant under the pre-registered rule (p < 0.05 and CI excluding 0). Writers 5+7: +10.38 (CI +3.19 to +17.83), 4 / 0 / 2, p = 0.125 -> not significant (with 4 non-tied photos the sign test cannot go below 0.125).
- SECONDARY (single mode, justified by the source PDFs): A_single vs base_single +7.18 (CI +2.75 to +12.18), 11 / 2 / 8, p = 0.022 -> significant under the rule. Labelled secondary; the primary was not significant.
- ABLATION: A+B vs A +0.54 (CI -0.49 to +1.62), p = 1.0: B adds nothing.
- `single` differs from `auto` on 4 photos only (W4P1, W4P3, W6P1, W6P3), the sheets where `auto` takes the page as two columns. W6P1 is worse under A than under the baseline in single mode (17.4 vs 5.8); under A in auto mode 3 photos are worse (W1P2 -3.1, W4P1 -1.3, W6P3 -6.8).
- Print (43 test pages): A_auto is identical to the baseline on all 43 pages, clean and degraded (1.42% / 2.01%); `single` costs print about 1.2 points (2.64% / 3.23%) because of the real two-column pages; A+B is slightly worse on 2 degraded pages.

## Reproduce
```
.venv/bin/python pipeline/snapshot_assemble.py GT.json out.json --compare cache/snapshots/baseline.json   # print pages, 310/377 exact
.venv/bin/python pipeline/grid_assemble_hw.py GT.json --split val --stride 1 --cells 0:0:0,0.35:4:0,0.35:0:0 --out val.csv
.venv/bin/python pipeline/test_assemble_cols_hw.py GT.json --split train --pairs 60 --out cols.csv
```
GT = `~/Downloads/kepatihan_finetune_files/ground_truth.json`.
