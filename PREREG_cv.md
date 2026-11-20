# Writer cross-validation on the 39 handwritten photos: pre-registration (written 20 Nov 2026)

Status: FINAL, committed before any S2 or S3 code, synthetic data, pseudo-label or trained model exists. Only the stage-1 S1 result (below) existed when this was written. Nothing here is changed after any S2 or S3 result exists. Open details are listed under "Fixed in Amendment CV-A1". That amendment is committed before S2 is trained and may not change anything stated here.

**Why.** New writers cannot be collected. The 39 photos (W1–W7: 21, W8–W13: 18) are reused in a 2-fold cross-validation **by writer**. This does not replace the new-writers result (dbaee39), which stands as reported.

**Names.** S2 and S3 below are new names for this study only. They have nothing to do with the earlier learned-assembler "S2" (NOTES_row_assembly.md, not adopted, amendment A3).

## Folds
| fold | trains on (real photos used by S3 only) | tests on |
|---|---|---|
| A | W1–W7 (21 photos) | W8–W13 (18 photos) |
| B | W8–W13 (18 photos) | W1–W7 (21 photos) |

A writer's photos are never in training and test of the same fold. Every photo is a test photo exactly once, read by the model of the fold that did not train on it.

## Systems
Shared by all systems:
- the same reader as S1 (`pipeline/reader_r7.R7Reader` steps): page orientation chosen by the printed-only model (md5 a07065a5448976291b77d40f4d91a6a7), then detection, then deskew and a second detection when the tilt is above 1.5°;
- CPU, conf 0.25, torch threads pinned to 8;
- assembly with the S1 rules (`K_TOL 0.35, FIT_N 0, HDIG_MID off, C off, COLUMN_MODE 'single'`, pipeline/ as of 76230cb);
- the same scorer.

**Only the detector weights differ between systems.**

- **S1 (baseline).** The frozen fine-tuned detector (md5 2e3fc8e34bf27964af1976cb08fc3c69). No training. The same model in both folds. Result: `results/s1_all39.csv` (stage 1, below).
- **S2 = S1's training recipe plus three synthetic additions.** No real photo is used, so one S2 model serves both folds.
  1. *Show-through:* a faint, mirrored notation page (printed or synthetic handwriting, from train/val songs) blended under a training page, as ink seen through the paper. It adds no labels.
  2. *Scribbles:* unlabelled pen strokes, loops and cross-outs drawn on training pages, as background.
  3. *Upside-down notation pages:* notation pages, printed and synthetic handwriting, from train/val songs, rotated 180° and given **empty label files**, so the model learns that upside-down notation is background.
- **S3 = S2 plus pseudo-labelled real photos of the training fold.** Two models: S3-A is trained with W1–W7 photos and S3-B with W8–W13 photos.
  - *Detections:* the S2 model reads each training-fold photo with the shared reader. Pseudo-labels are made on the oriented and deskewed image. The detections are assembled with the S1 rules.
  - *Alignment:* the assembled note sequence (rows in reading order) is aligned to the PDF note sequence with `eval_sequence.align` on note+octave tokens. The PDF sequence is `eval_sequence.reference()` of page 1 of the source PDF, truncated to `notes_copied` for W8–W13.
  - *Row-keep rule:* an assembled row is **kept** if, after alignment, both of these hold:
    - **No deletions.** Every reference note in the row's span is paired with a detection of that row. The span runs from the reference note paired with the row's first paired detection to the one paired with its last. Unpaired reference notes between two rows disqualify both neighbouring rows.
    - **Every reference mark of those notes is detected.** For each reference mark, the paired detected note carries an attached mark detection that is not already used for another reference mark.
  - *Labels in a kept row:*
    - Substitutions (wrong note, octave or mark class) are allowed and relabelled with the PDF class.
    - Insertions (detections paired with no reference note, and mark detections beyond the reference marks) are allowed and **left unlabelled**, so they act as negatives.
    - Rows that are not kept give no labels.
  - *Masking:* everything outside the **band** of the kept rows is painted with the page's background colour (the median colour of the oriented, deskewed photo). A row's band is the row's full width (leftmost to rightmost box of the row) by the row's height extended to include its marks above and below (topmost to bottommost note or mark box of the row), padded by 0.1 × the photo's median note-box height on every side.
  - *Reporting:* rows kept and rows total are reported per photo and per writer before S3 is trained.
  - *Oversampling:* every masked, pseudo-labelled photo enters S3's training data as a fixed number of augmented copies, tiled like the synthetic pages. That number is fixed in Amendment CV-A1.
  - *Validation:* real photos are never used for validation (next section).

## Fixed training settings (the same as the last Kaggle run, `scripts/make_nb.py`)
- **Start and data:** start from `best_printed.pt` (md5 a07065a5…), not from S1 and not from COCO. Printed data from `generate_dataset.py --variants 1`. Synthetic handwriting from `synth_handwriting.py --variants 2` (val variants 1, seed 1, tile 640) on **train and val songs only**. Test songs are never rendered for training.
- **`model.train` arguments:** `imgsz=640, epochs=25, patience=8, batch=32 (GPU), workers=4, optimizer='AdamW', lr0=0.0005, warmup_epochs=1, cos_lr=True, fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.3, mosaic=1.0, close_mosaic=5`. Ultralytics defaults otherwise.
- **Selected weights:** the run's `best.pt`.
- **Training runs:** each of S2, S3-A and S3-B is trained **once**. A run that crashes is re-run with identical settings and the crash is recorded. No run is repeated or changed after any test-fold result is seen.
- **Recording:** the md5 of each trained model is recorded in the repository before it reads any test-fold photo.

## Validation
For every system and fold, validation is printed val tiles plus synthetic-handwriting val tiles (val songs), the same as the last Kaggle run. **No real photo is used for validation or model selection, and never a test-fold photo.**

## Test procedure
1. **Detections.** Every photo is read once. Caches are written once and never overwritten:
   - S2 reads all 39 photos (it saw no real photo): `cache/detections/cv_S2/`.
   - S3-A reads W8–W13 only: `cache/detections/cv_S3_A/`.
   - S3-B reads W1–W7 only: `cache/detections/cv_S3_B/`.
   - S1: `cache/detections/cv_S1/` (stage 1).
2. **Scoring.** All systems are scored in one run into a new directory. The run is refused if that directory exists.

## Metrics
- **Primary metric:** per-photo SER %, the note+octave edit distance against the source PDF divided by the reference length. Scored with the S1 path of `scripts/new_writers_eval.py score` (`vlm_eval.parse`, `eval_sequence.score`, reference built under `baseline_rules()`). The reference is the full first page of the source PDF for W1–W7 and truncated to `notes_copied` for W8–W13 (`assignment_new_writers.csv`).
- **Descriptive only, not tested:** octave error, gong / kenong / kempul F1 (pooled counts), exact-gatra share.

## Comparisons and significance rule
- **PRIMARY (the single decisive test): S3 vs S1 on all 39 photos pooled.** Each photo contributes its own fold's S3 (S3-A for W8–W13, S3-B for W1–W7).
- **Secondary (ablation), same rule, labelled:** S2 vs S1 and S3 vs S2, on all 39 photos pooled.
- **Secondary, same rule, labelled:** all three comparisons per fold (fold A test: n = 18; fold B test: n = 21).
- **Rule:**
  - Gain = SER(reference system) − SER(tested system), in points, per photo; positive means the tested system is better.
  - Count better / worse / equal photos (ties: |gain| ≤ 1e-9).
  - Exact two-sided sign test on the non-tied photos.
  - 95% bootstrap interval of the mean gain: 10,000 resamples of photos, seed 1, percentile method.
  - A comparison is **significant only if p < 0.05 AND the interval excludes 0**. Otherwise it is reported as not significant, whichever way the numbers go.
  - Implementation: `scripts/stats_hw.compare`.
  - All photos are reported, ties included. There is no correction for multiple comparisons. The primary comparison is the only one that decides; the rest are labelled as secondary.
- **Sensitivity check, not part of the rule:** the same interval with writers as the resampling unit, and the mean gain per writer (`scripts/stats_hw.cluster_compare`).

## Print check (descriptive, not part of the rule)
- **Pages:** the 43 printed test songs, clean and degraded renders, made exactly as in `scripts/cache_final_detections.py` (dpi 200, rng seed 123, one degraded render per page in ground-truth order, the stream advanced for every page).
- **Readers:** S1 uses the existing caches `cache/detections/print_R7/`. S2, S3-A and S3-B read the same renders with the shared reader into new caches.
- **Scoring:** the A rules in `'auto'` mode (as `new_writers_eval.print_report`).
- **Reported per system and condition:**
  - mean / median SER;
  - pages better / worse / equal against S1, and the mean change.
- **S3 caveat:** the songs that S3-A (the 21 W1–W7 songs) or S3-B (the 18 W8–W13 songs) saw through pseudo-labels are reported separately from the songs that model did not see.

## Fixed in Amendment CV-A1 (committed before S2 is trained; may not change anything above)
The following are fixed in that amendment, together with a preview image of each:
- **Show-through:** probability and opacity range.
- **Scribbles:** probability, number and width of strokes.
- **Upside-down pages:** number of pages.
- **Seed:** the random seed of the additions.
- **Oversampling:** the number of augmented copies per pseudo-labelled photo, and the augmentation used for those copies.

None of these is chosen by looking at a real photo's score.

## Limitations (stated before any result)
- **W1–W7 were development data.** The S1 assembly rules (A, `single`) were developed on them. All systems share those rules, so the comparisons stay fair, but absolute fold-B numbers are optimistic.
- **Fold A is not fully blind either.** The show-through and scribble additions were motivated by the error analysis of W10/W11 (set 2).
- **Retraining noise.** S2 vs S1 combines the effect of the additions with retraining noise: S1's detector came from one Kaggle run of the same recipe without the additions, and S2 is one run. GPU training is not bit-reproducible.
- **Small samples.** n = 39 pooled, 18 and 21 per fold, 13 writers. Photos of one writer are not independent (hence the writer-level sensitivity check).
- **Low-resolution photos.** Four photos have a shorter side under 1200 px (W10P3, W12P1, W12P2, W12P3). They are kept. No photo is excluded after results exist.

## Stage 1 result: S1 on all 39 photos (`scripts/cv_s1_all39.py`, `results/s1_all39.csv`)
Run on 20 Nov 2026, before anything above was written. The run used pipeline/ equal to 76230cb (checked by `check_frozen`), `R7Reader` with 8 torch threads (recorded in every cache), and the S1 rules. Detections are in `cache/detections/cv_S1/` and the log is `cache/cv_s1_detect.log`.

- **Gate, W8–W13 against the stored scored run (dbaee39): 18 of 18 photos identical.** n_ref, n_pred, SER, octave accuracy, exact gatra, assembled text, and detections all equal `cache/detections/new_writers/S1/`.
- **W1–W7, information only: 21 of 21 identical.** Detections equal `cache/detections/photos_R7/`, and SER equals the `A_single` rows of `cache/final_eval`.

SER % (mean / median); octave error; exact gatra; F1 gong / kenong / kempul (pooled):

| set | n | SER mean | SER median | octave wrong | exact gatra | F1 gong / kenong / kempul |
|---|---|---|---|---|---|---|
| **pooled** | 39 | 21.19 | 11.25 | 4.3% | 62.9% | 0.79 / 0.88 / 0.85 |
| fold A test (W8–W13) | 18 | 24.65 | 11.44 | 6.0% | 68.6% | 0.78 / 0.83 / 0.87 |
| fold B test (W1–W7) | 21 | 18.22 | 10.71 | 2.9% | 58.0% | 0.80 / 0.91 / 0.84 |

Mean SER per writer (3 photos each): W1 41.51, W2 19.33, W3 31.00, W4 9.26, W5 0.00, W6 18.29, W7 8.13 | W8 11.74, W9 11.43, W10 69.92, W11 45.11, W12 3.89, W13 5.80. Per-photo values are in `results/s1_all39.csv`.
