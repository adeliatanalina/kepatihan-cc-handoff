# Amendment CV-A1 to PREREG_cv.md (20 Nov 2026): S2 augmentation values, S3 copy counts

Status: committed BEFORE any S2 or S3 training and before any S2 / S3 result exists. It fixes the details that `PREREG_cv.md` left to this amendment ("Fixed in Amendment CV-A1"). It changes nothing else in `PREREG_cv.md`.

Code: `cv/synth_s2.py` (the values below are the dict `A1` in that file). It imports `pipeline/synth_handwriting.py` and `pipeline/generate_dataset.py` and changes nothing under `pipeline/`; S1 stays frozen at `76230cb` (`check_frozen` passes). Preview: `cv/preview_cv_a1.jpg` (12 augmented synthetic pages and 3 upside-down pages, shown to and approved by Della before this commit).

## What was checked before this commit (no training)
- `cv/synth_s2.py selftest`: 7 of 7 pass.
  - With every addition switched off, the output (122 files on `--limit 2`) is byte-identical to `pipeline/synth_handwriting.py`, so S2's base synthetic data is the data S1 was trained on.
  - With the additions on, the tiles and label files are identical to the additions-off run: the additions add no labels.
  - No scribble ink box intersects a label box (24 scribbles on 6 pages).
  - Upside-down data is train-only and every label file is empty.
  - The child random streams are reproducible and independent.
- Full local count run (about 2 minutes, `caffeinate -i`): printed data from `pipeline/generate_dataset.py --variants 1` (seed 0), then the S2 synthetic and upside-down data. Counts below.

## 1. Show-through (unlabelled)
- **Where:** synthetic handwriting pages, train **and** val, on 30% of pages (the decision is drawn once per page).
- **Source page:** another page of the **same split** (train songs for train pages, val songs for val pages; never a test song). 50% a printed render, 50% a synthetic handwriting page, at a random dpi of 130–230.
- **Processing:** the source is resized to the target page, **mirrored horizontally**, Gaussian-blurred with sigma uniform in **1–3 px**, and multiplied into the clean page with opacity uniform in **0.08–0.25**. It is applied **before** `geometric` / `photometric`, so it is degraded together with the page.
- **Labels:** none are added and none change.

## 2. Scribbles (unlabelled)
- **Where:** synthetic handwriting pages, train and val, on 30% of pages (decided per page).
- **Count:** 1–4 per page, each of one kind: **50% free stroke, 30% cross-out, 20% eraser smudge.** Ink darkness and pen width follow the same ranges as a synthetic writer.
- **Free stroke:** a long, flat, wavy pen line, 2.5–5 digit heights wide and at most 1.0 (0.2–1.0) digit height high, 4–7 control points, never vertical.
- **Cross-out:** a pen digit 2–7 (never 1) struck out by 2–3 strike lines (50%) or a zigzag (50%).
- **Eraser smudge:** a wide blurred stroke (blur sigma 2–5 px), opacity 0.15–0.4.
- **Placement:** inside the notation area padded by 2 digit heights. The **ink box** of a scribble plus a margin of **0.25 x the page's median digit height** must not intersect any labelled box, which is stricter than IoU 0 on the tight boxes. Up to 50 tries per scribble; a scribble that finds no free spot is skipped (counted; 0 were skipped in the count run).

### Scribble-shape fix, found on the preview before this commit, and its reason
The first version of the scribbles was visibly wrong. Short vertical strokes looked like a handwritten 1 or a `garis`, single hump-shaped strokes looked like a kenong or kempul arc, and a struck-through 1 looked like a `+`, which is how a kethuk is drawn. Because scribbles are unlabelled, a look-alike would teach the model to treat a real symbol as background. Two changes were made, and nothing else (the probabilities, counts, kind shares, margin and opacity values are the ones proposed and approved):
1. Free strokes became long and flat (2.5–5 digit heights wide, at most 1 high, 4–7 control points, never vertical). The first version was 1–4 wide, 0.3–1.5 high, 3–6 control points, and rotated to vertical on 30% of strokes.
2. Cross-outs use digits 2–7 only (never 1) and use 2–3 strike lines or a zigzag. The first version used 1–3 strike lines on any digit 1–7.

The counts in this amendment were produced with the final code. The first count run (old scribbles) gave the same tile counts, because the scribbles change pixels and not labels or tile positions.

## 3. Upside-down pages (empty labels)
- **Number:** 5% of all base training pages (printed + synthetic) = 5% of 891 (297 printed + 594 synthetic) = **45 pages**: **15 printed, 30 synthetic** (the 1:2 ratio of the base pages). **Train only; none in val.**
- **Pages:** notation pages of **train songs**. Printed ones are clean renders (like the Kaggle printed train data, strength 0); synthetic ones are synthetic-handwriting pages with the usual geometric and photometric degradation. Both are rotated by 180 degrees.
- **Labels:** every label file is **empty**, so upside-down notation is background.
- **Tiling:** **every** 640 px tile is kept (stride 512). `write_tiles` would keep only 10% of label-less tiles and shrink 5% of pages to about 0.5% of tiles.
- **Result:** 617 tiles, which is 6.4% of S2's training tiles (5% of pages, but the other pages lose 90% of their empty tiles).

## 4. Seeds
- Base data keeps the seeds of the last Kaggle run: printed data seed 0 (the `generate_dataset.py` default), synthetic handwriting seed 1 (consumed in exactly the order of `synth_handwriting.main`). This keeps S2's base data equal to S1's, so S2 vs S1 isolates the additions.
- New randomness uses **seed 1**, as **independent child streams** from `numpy.random.SeedSequence(1).spawn(5)`: show-through, scribbles, upside-down, real-photo copies (S3), preview. Separate `default_rng(1)` generators would draw the same numbers and make show-through and scribbles land on the same pages.

## 5. Validation for S2 and S3
Printed val tiles + synthetic-handwriting val tiles (val songs), as in `PREREG_cv.md`. The synthetic **val tiles of S2 and S3 contain show-through and scribbles** (show-through on 17 of 37 val pages, scribbles on 11 of 37), so **their val set differs from the val set of S1's Kaggle run, and val numbers of S1 and S2 / S3 are not comparable.** Systems are compared **only on the 39 real photos**, never on val. Val is used only to pick each run's `best.pt`.

## 6. S3: real-photo oversampling
- **Target:** real tiles about **15%** of S3's training tiles. Number of copies = round(0.15 / 0.85 x S2 train tiles / tiles per copy of the fold's training photos).
- **S2 train tiles (printed 2,971 + synthetic 6,074 + upside-down 617):** 9,662.
- **Fold A (S3-A trains on W1–W7, 21 photos): 12 augmented copies per pseudo-labelled photo.** Expected real tiles 1,722 (143.5 tiles per copy of all 21 photos), expected real share 15.1%.
- **Fold B (S3-B trains on W8–W13, 18 photos): 18 augmented copies per pseudo-labelled photo.** Expected real tiles 1,730 (96.1 tiles per copy of all 18 photos), expected real share 15.2%.
- **Augmentation of every copy:** the photo is converted to grayscale and rescaled so the median digit height is 20 px (`TARGET_DIGIT_PX`, the scale the reader detects at); then scale 0.8–1.2, rotation -2 to +2 degrees, brightness -0.10 to +0.10, contrast x0.8 to x1.2, drawn from the real-photo stream (seed 1). Tiled with `write_tiles` (640 px, as all data).
- **The tile count per copy is an estimate:** pseudo-labels do not exist yet, so a tile counts as kept if it holds at least 60% of a box of the S1 detections (`cache/detections/cv_S1/`), and the other tiles count 0.1 each. **The copy counts above (12 and 18) are fixed now and are not re-tuned.** The real share actually obtained is reported after the pseudo-labels exist, from the printed tile counts.

## 7. Counts of the local run (tiles per data type)
| data type | tiles |
|---|---|
| printed train | 2,971 |
| printed val | 772 |
| synthetic handwriting train (S2) | 6,074 |
| synthetic handwriting val (S2) | 350 |
| upside-down train | 617 |
| **S2 train total** | **9,662** |

Augmented synthetic pages: train, 170 of 594 with show-through, 152 with scribbles (401 scribbles placed, 0 skipped); val, 17 of 37 with show-through, 11 with scribbles (27 placed, 0 skipped).

## 8. Kaggle notebook
The Kaggle notebook regenerates the data with this code and these seeds. **Small differences from the local counts above are expected and acceptable** (library versions, PDF rendering). **The copy counts (12 for S3-A, 18 for S3-B) stay fixed.** The notebook **must print the tile counts per data type** (printed train / val, synthetic train / val, upside-down train, and for S3 the real tiles), so that the real share can be reported.

## 9. Known risks (stated before any result; no code change)
1. **Garis look-alike.** Some free strokes and eraser smudges are short, flat, horizontal lines near rows and may resemble the `garis` mark. Unlabelled, they could teach the model to miss a real garis. **Garis is watched in the print check** (per-class counts and F1 of garis for S1, S2, S3), and a garis loss is reported next to the SER comparisons.
2. **"Faint ink = background."** Mirrored, blurred show-through of symbols such as 1, dots and circles teaches that faint ink is background. This could hurt photos with faint ink or low resolution. **W10 and W12 are reported separately** (their four low-resolution photos, W10P3, W12P1, W12P2 and W12P3, and the per-writer results of W10 and W12) next to the pooled and per-fold results, for S2 vs S1 and S3 vs S1. This report is descriptive and not part of the significance rule.
