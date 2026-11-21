# S2 weights: the full Kaggle run (record made 21 Nov 2026, before S2 reads any photo)

Source: `incoming/results_s2.zip` (git-ignored; sha256 `23893d3857b926a5b2da975c589c6982cbd15d3276bf8fb6386389fec48ad258`), the output of the full run of `cv/kepatihan_s2.ipynb` with `QUICK_TEST = False`. The files sit under `results_s2/` inside the zip.

## Weights (md5 checked here against the zip's own `md5.txt` and against Della's check)
| file | md5 |
|---|---|
| `best.pt` (**the S2 detector**) | `a909fc4c8226aa906633b39c1400089c` |
| `last.pt` (not used) | `8929f4c54d5bfa7a25e7ce6527519514` |
| `best_printed.pt` (start weights) | `a07065a5448976291b77d40f4d91a6a7` |
| `digits_mnist.npz` | `37502edc69b7a123569afd51eed2b912` |

`best.pt` was extracted from the zip to `~/Downloads/kepatihan_s2_weights/best.pt` (outside git) and its md5 was checked again on the extracted file. Every reader of S2 checks this md5 before loading.

## Run
- **Kit commit:** `b0c526ad94e611af1189631d8f6c18d7c2e8a958` (`cv/make_nb_s2.py`, `cv/kepatihan_s2.ipynb`), which is the `KIT_COMMIT.txt` in the zip.
- **Settings (`settings.txt`):** quick_test False; ultralytics pin 8.4.189.
- **args.yaml against the October run:** no differences apart from model / data / project / name / save_dir (`args_diff_vs_october_run.txt`).
- **Tile counts equal the amendment exactly** (`tile_counts.json` against AMENDMENT_CV-A1.md section 7): printed train 2,971, printed val 772, synthetic train 6,074, synthetic val 350, upside-down train 617, S2 train total 9,662. Augmented pages: train 170 of 594 with show-through, 152 with scribbles (401 placed); val 17 of 37 and 11 (27 placed); upside-down pages 45.
- **Training:** 25 epochs ran (patience 8 did not stop it early). The date stamps of the checkpoints are 2026-11-20 18:29 (`best.pt`) and 18:33 (`last.pt`) UTC.

## Versions on Kaggle (`versions.txt`)
| | |
|---|---|
| ultralytics | 8.4.189 (the pin; the version recorded inside the October S1 checkpoint) |
| torch | **2.11.0+cu130**, CUDA 13.0, cuDNN 92700 |
| device | Tesla T4 |
| python | 3.13.16 |
| numpy / pandas / opencv / pypdfium2 / pyyaml | 2.1.3 / 2.3.3 / 4.14.0 / 5.15.2 / 6.0.3 |
| time (UTC) | 2026-11-20 18:34:24 |

S3-A and S3-B are trained days later with the same ultralytics pin; torch, CUDA and the other libraries are not pinned, so their `versions.txt` must be compared with this table. The local readers run torch 2.8.0 and ultralytics 8.4.193, as for S1.

## Best epoch
**Epoch 20 of 25**, inferred from `results.csv` with the ultralytics fitness 0.1 x mAP50 + 0.9 x mAP50-95 (the checkpoints store `epoch: -1` after stripping, so the epoch cannot be read from them): fitness 0.76706, mAP50 0.9561, mAP50-95 0.7461. Epochs 21 to 25 are at fitness 0.7668, 0.7630, 0.7666, 0.7653 and 0.7664.

These are metrics on the printed + synthetic **val tiles** of the S2 data (which contain show-through and scribbles), not on any photo, and they are **not comparable with the val numbers of S1's Kaggle run** (AMENDMENT_CV-A1.md, section 5). S2 is compared with S1 only on the 39 real photos.

## State at the time of this record
No photo has been read by S2 and no S2 or S3 result exists. `PREREG_cv.md` and `AMENDMENT_CV-A1.md` are unchanged.
