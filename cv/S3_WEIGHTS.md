# S3-A and S3-B weights: the full Kaggle runs (record made 23 Nov 2026, before any S3 model reads a photo)

Sources (git-ignored, in `incoming/`): `results-3.zip` = **S3-A** (sha256 `e7ccd399e134c8ae08da8666ea8c3dd7498d100842ce3905b075e4e559166fc8`) and `results-2.zip` = **S3-B** (sha256 `5b2a80dad3f0b19a420d55ae55f0dc2bbfcc93c93dab907b67a59de8538dc36c`). The fold of each run is the `fold:` line of its `settings.txt` (A in `results-3`, B in `results-2`). Both are the full runs of `cv/kepatihan_s3A.ipynb` / `cv/kepatihan_s3B.ipynb` with `QUICK_TEST = False`.

## Weights (md5 checked here against the zips' own `md5.txt` and against Della's check)
| file | md5 |
|---|---|
| S3-A `best.pt` (**the S3-A detector**) | `6dfcb77af19bb92eae9e9033b2efd031` |
| S3-A `last.pt` (not used) | `0a0133ccebf053ad5dbb4072b2e498a3` |
| S3-B `best.pt` (**the S3-B detector**) | `98f11203fd5275188d97a621b1419461` |
| S3-B `last.pt` (not used) | `32af3113f059feeb52d5f18c3454a846` |
| `best_printed.pt` (start weights of both) | `a07065a5448976291b77d40f4d91a6a7` |

Both `best.pt` were extracted from the zips to `~/Downloads/kepatihan_s3_weights/S3A_best.pt` and `S3B_best.pt` (outside git) and their md5 was checked again on the extracted files. Every reader of S3 checks these md5s before loading. S3-A is read on W8-W13 only and S3-B on W1-W7 only.

## Runs
- **Kit commit:** `bf871d920a5293b0a426d063874154fab33c2e83` for both (`cv/make_nb_s3.py`, `cv/kepatihan_s3A.ipynb`, `cv/kepatihan_s3B.ipynb`), the `KIT_COMMIT.txt` of both zips.
- **Settings:** quick_test False; ultralytics pin 8.4.189; no args differences against the October run (`args_diff_vs_october_run.txt`).
- **Data:** the six S2 tile counts are equal to the S2 run (printed train 2,971, printed val 772, synthetic train 6,074, synthetic val 350, upside-down 617, S2 train total 9,662). S3-A adds 990 real tiles (15 photos x 12 copies; train total 10,652; real share 9.3%); S3-B adds 1,362 (15 photos x 18; train total 11,024; real share 12.4%). The real-tile set hashes equal the kits' (A `c8ace1972ffdb24c...`, B `888d771177618993...`).
- **Environment:** `versions_diff_vs_S2.txt` of both runs: no differences from the S2 run (torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, Tesla T4, Python 3.13.16, numpy 2.1.3, pandas 2.3.3, opencv 4.14.0, pypdfium2 5.15.2, pyyaml 6.0.3, ultralytics 8.4.189). Run times (UTC): S3-B 2026-11-22 19:01, S3-A 2026-11-22 20:50.

## Epochs run and best epoch (inferred from `results.csv`; the checkpoints store `epoch: -1` and `best_fitness: None`)
Fitness = 0.1 x mAP50 + 0.9 x mAP50-95 (the ultralytics default), on the printed + synthetic **val tiles** of the S2 data, not on any photo, and not comparable with S1's Kaggle val (AMENDMENT_CV-A1, section 5).

| run | epochs run | best epoch | fitness at the best epoch |
|---|---|---|---|
| S2 | 25 of 25 | 20 | 0.76706 |
| S3-A | **14 of 25 (early stop, patience 8)** | **epoch 6 or 11** (tied within CSV rounding; the early stop at epoch 14 = 6 + patience 8 suggests 6) | 0.754974 (epoch 6) and 0.754985 (epoch 11) |
| S3-B | **20 of 25 (early stop, patience 8)** | 12 | 0.770756 |

The checkpoint used is the md5-identified `best.pt` either way.

**Limitation, recorded before any result:** early stopping ended S3-A at epoch 14 and S3-B at epoch 20, while S2 ran all 25 epochs. The three models were therefore trained for different numbers of epochs, and their selected epochs differ (S2 20, S3-A 6 or 11, S3-B 12). S3 vs S2 mixes the effect of the real tiles with this difference in training length. The runs are not repeated.

## State at the time of this record
No S3 model has read any photo or print page; no S3 score exists. S2 has read all 39 photos (committed cache `cache/detections/cv_S2/`) but has not been scored. `PREREG_cv.md` and `AMENDMENT_CV-A1` to `A3` are unchanged.
