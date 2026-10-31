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

## Final evaluation on the 21 photos
Protocol committed first (`scripts/final_eval_assembly.py`, `scripts/cache_final_detections.py`, commit 05d8a53), before any detection was cached and before any variant was scored. One detection run (R7: orientation from the printed-only model, fine-tuned model detects, CPU), cached in `cache/detections/photos_R7/` and `print_R7/`; all variants scored on the same boxes; results in `cache/final_eval/`. This is the final evaluation of this assembly round: later assembly changes are evaluated on new writers, not on these 21 photos again.

### Handwriting, SER % (mean / median)
| Variant | all 21 | writers 5+7 (6 photos) |
|---|---|---|
| base_auto (original rules) | 27.92 / 26.83 | 14.45 / 16.03 |
| A_auto | 24.01 / 22.48 | 4.07 / 3.37 |
| AB_auto (ablation, not adopted) | 23.48 / 17.46 | 4.34 / 4.17 |
| base_single | 25.40 / 22.50 | 14.45 / 16.03 |
| A_single | 18.22 / 10.71 | 4.07 / 3.37 |

### Pre-registered comparisons (gain = reference minus tested, in points; positive = tested is better)
Rule: significant only if the exact two-sided sign test gives p < 0.05 AND the 95% bootstrap interval of the mean gain (10,000 resamples, seed 1) excludes 0.

| Comparison | Subset | Mean gain (95% CI) | better / worse / equal | sign p | Verdict |
|---|---|---|---|---|---|
| PRIMARY: A_auto vs base_auto | all 21 | +3.91 (+1.04 to +7.26) | 9 / 3 / 9 | 0.146 | **not significant** |
| PRIMARY | writers 5+7 | +10.38 (+3.19 to +17.83) | 4 / 0 / 2 | 0.125 | not significant |
| SECONDARY: A_single vs base_single | all 21 | +7.18 (+2.75 to +12.18) | 11 / 2 / 8 | 0.022 | **significant** (secondary, photo-only) |
| SECONDARY | writers 5+7 | +10.38 (+3.19 to +17.83) | 4 / 0 / 2 | 0.125 | not significant |
| ABLATION, not adopted: AB_auto vs A_auto | all 21 | +0.54 (-0.49 to +1.62) | 6 / 5 / 10 | 1.000 | not significant |
| ABLATION: AB_auto vs A_auto | writers 5+7 | -0.27 (-1.37 to +0.80) | 1 / 2 / 3 | 1.000 | not significant |
| ABLATION: AB_auto vs base_auto | all 21 | +4.45 (+1.36 to +7.92) | 13 / 5 / 3 | 0.096 | not significant |
| ABLATION: AB_auto vs base_auto | writers 5+7 | +10.11 (+3.59 to +17.61) | 5 / 0 / 1 | 0.062 | not significant |

With 4 non-tied photos the sign test cannot go below p = 0.125, so the writers 5+7 subset cannot reach significance by construction.

### The 4 photos where `auto` becomes `single` (the only photos where the two modes differ; the sheets where `auto` takes the page as two columns), SER %
| Photo | base_auto | base_single | A_auto | A_single |
|---|---|---|---|---|
| W4P1 | 51.2 | 41.2 | 52.5 | 3.8 |
| W4P3 | 37.5 | 23.4 | 34.4 | 1.6 |
| W6P1 | 34.8 | 5.8 | 34.8 | 17.4 |
| W6P3 | 52.3 | 52.3 | 59.1 | 36.4 |

### Regressions
- **W6P1 in single mode:** A is worse than the original rules (17.4 vs 5.8, 11.6 points). Not investigated (no further assembly changes in this round).
- **A in auto mode, 3 photos worse:** W1P2 (40.0 -> 43.1), W4P1 (51.2 -> 52.5), W6P3 (52.3 -> 59.1; the show-through page).
- Only 12 of 21 photos change at all between base_auto and A_auto; the largest gains are W5P2 (+26.8), W5P1 (+16.3), W7P2 (+10.2), W2P2 (+10.1), W7P1 (+9.0).

### Print (43 test pages, same cached R7 boxes), SER % mean / median
| Variant | clean | degraded |
|---|---|---|
| base_auto | 1.42 / 0.00 | 2.01 / 0.00 |
| A_auto | 1.42 / 0.00 | 2.01 / 0.00 |
| AB_auto | 1.42 / 0.00 | 2.08 / 0.00 |
| base_single | 2.64 / 0.00 | 3.23 / 0.00 |
| A_single | 2.69 / 0.00 | 3.28 / 0.00 |

Pages better / worse / equal: A_auto vs base_auto 0 / 0 / 43 (clean) and 0 / 0 / 43 (degraded); A_single vs base_single 0 / 1 / 42 in both conditions (mean -0.05); AB_auto vs A_auto 0 / 0 / 43 (clean) and 0 / 2 / 41 (degraded, mean -0.07). `single` costs print about 1.2 points because of the real two-column pages, so it is a photo-only setting.

### Conclusion
- The primary comparison (A vs the original rules, `auto`) is **not significant** by the pre-registered rule: the mean gain is +3.91 points and the interval excludes 0, but the sign test gives p = 0.146 (9 better, 3 worse, 9 equal).
- `single` mode is **significant (p = 0.022) but secondary and photo-only**: it rests on the source PDFs being single-column, it costs print about 1.2 points, it changes only 4 photos, and it has a regression on W6P1.
- **B and C were not adopted** (B: no gain on val and ablation; C: no cell reached the 1.0-point threshold on synthetic data). Both remain as off switches in `assemble.py`.
- This is one fixed detection sample; the detector varies between runs. Further evidence for A needs new writers (below).

## New-writers test: pre-registration (written 30 Oct 2026, before any new sheet exists)
Status: FINAL, committed before any sheet goes out. Nothing below is changed after the first sheet is photographed; the only obligation still open is the evaluation script (next paragraph), which is committed before any new photo is read by any system.

**Code frozen.** `pipeline/assemble.py` is not changed until the new-writer photos exist (last changed in commit 9aee3ca; A is the default `K_TOL = 0.35`; `FIT_N = 0`, `HDIG_MID = False`, `C_TOL = 0`). The evaluation script (`scripts/new_writers_eval.py`, to be written from `scripts/final_eval_assembly.py`, with the reference truncated to `notes_copied` for every system) is written and committed before any new photo is read by any system. No model, constant, orientation rule or scorer is changed after seeing any new photo.

**Songs.** Test-split songs that are not among the 21 already used. All 21 used songs are in the test split (manifest), so 22 of the 43 test songs are eligible: `data/new_writers_eligible_songs.csv` (17 pelog, 5 slendro; notes per song min 61, median 241, max 675; all single-page). Two of them are two-column, found by eye from the source PDF on 30 Oct and excluded (Kembangmara-Singa2.pdf, SembawaGendhing-Sembawa-DhandhanggulaMaskentar.pdf), leaving 20 songs. New sheets are copies of single-column test songs.
- **Copy rule (settles the earlier open item):** from the top of the notation, whole lines only, stopping at the last line that keeps the total at 130 notes or fewer; songs with 130 notes or fewer are copied whole (4 songs). The scoring reference for a sheet is the first `notes_copied` notes of `eval_sequence.reference()` of that page, for every system including ChatGPT. Truncation check (all 20 songs pass): the notes of the copied lines, in reading order, equal those first `notes_copied` notes.

**Assignment (committed before any sheet goes out): `assignment_new_writers.csv`.** Writers 8 to 13, 3 sheets each, **18 sheets, 18 different songs** (2 of the 20 songs, Melok.pdf and SN_Ketawang-gendhing_UdanMas_ketawangGendhing.pdf, are unused), random assignment with seed 20261030. Notes copied per sheet: min 61, max 130, total 2,055; 4 whole songs. Kit as made in the cloud session: `README_new_writers.md` (describes how the assignment was made), `Panduan_Penulis_8.pdf` to `Panduan_Penulis_13.pdf`, `plan_sheets.py`, `build_pdfs.py`; their SHA-256 are in `data/new_writers_kit_sha256.txt` (the PDFs and scripts live in `~/Downloads/kepatihan_penulis_baru_W8-W13/`, not in this repository). Checked here independently of the cloud session: all 18 songs are in the eligible list and the test split, none is among the 21 used songs or one of the two two-column songs, and for every sheet `notes_total`, `rows_total`, `notes_copied` (the first `rows_copied` lines) and `whole_song` agree with the ground truth. Writers must be new (not W1 to W7, not Della or Alam) and must not later contribute to the glyph bank. W9P2 (Dhenggung Asmaradana, 32 notes per line) tells the writer they may turn the paper landscape.

**Change from the earlier plan (recorded as made in the cloud session).** The plan was to restrict the songs to those whose ground truth passes `test_assemble.py` exactly. 5 songs (3 ayak-ayakan, 1 sampak, 1 more ayak-ayakan) fail that check only on how marks are attached in `test_assemble`'s own reference, while their truncation check passes. Excluding them would have removed every ayak-ayakan and sampak song, so the direct truncation check was used instead and all 20 eligible songs stay. `gt_exact` is recorded in the plan output of the cloud session for the record only.

**Writers and sheets.** Writers who wrote none of the 21 sheets (W8 to W13, see the assignment above); split by writer, never by page. Photos are taken like the 21 (phone photo, one sheet per photo, jpg, no editing) and the same file goes to every system. Planning note, not a rule: an exact two-sided sign test can only reach p < 0.05 with at least 6 non-tied photos all in one direction (n = 5 gives at best 0.0625); 9 of 21 photos were ties last time, so at least 15 photos (for example 5 writers x 3 sheets) is the sensible minimum. The photo-to-song list is written by whoever collects the sheets and checked before any scoring (the first list had 4 swapped pairs, see CHANGES_2026-10-25.md). No photo is excluded after results exist; the only exclusion is a photo too unreadable for a person, with the reason recorded before any system is run.

**Systems** (all scored on identical cached detections, written once in `cache/detections/new_writers_R7/` and never overwritten):
- **S1, the system under test:** fine-tuned model (md5 2e3fc8e34bf27964af1976cb08fc3c69), page orientation chosen by the printed-only model (R7), CPU, conf 0.25, `assemble.py` as committed (A on) with **`COLUMN_MODE = 'single'`** (new sheets are copies of single-column test songs).
- **S0, the original pipeline:** printed-only model (md5 a07065a5448976291b77d40f4d91a6a7), its own orientation choice, original rules (`K_TOL = 0`, `FIT_N = 0`, `COLUMN_MODE = 'auto'`), i.e. the "Printed-only model" row of README section 3. This is the definition used; the alternative reading (fine-tuned detections with the original rules) is the secondary comparison S1' below.
- **ChatGPT:** the same prompt as for the 21 sheets (`PROMPT` in `pipeline/vlm_eval.py`, print it with `--print_prompt` and save it next to the answers), same model as before (GPT-6 medium; if it is no longer available, record the actual model), one new chat per photo, raw replies kept, only the trailing backslash removed, parsed with `vlm_eval.parse`. The official metric is unchanged (`.^` tokens are not removed; removing them is a labelled sensitivity check only).

**Comparisons.**
- **PRIMARY: S1 vs S0.**
- **Secondary, labelled: S1 vs ChatGPT.**
- Secondary, labelled: S1 vs S1' (fine-tuned + R7 + original rules, `auto`), the assembly-only effect.
- Per photo: SER (note + octave edit distance against the source PDF, `hw_eval.score_folder`, the same as for the 21). Reported descriptively, not tested: octave error, gong / kenong / kempul F1, exact-gatra share.
- Statistics, the same as for the 21: gain = SER(reference) - SER(tested) per photo; better / worse / equal; exact two-sided sign test on the photos with a nonzero gain; 95% bootstrap interval of the mean gain (10,000 resamples of photos, seed 1). Significant only if p < 0.05 AND the interval excludes 0; otherwise reported as not significant, whichever way the numbers go. All photos are reported, ties included.
- Sensitivity check, not part of the rule: the same interval with writers as the resampling unit (photos of one writer are not independent), and the per-writer mean gain.
- Print is re-reported next to handwriting (43 test pages, clean and degraded); with the code unchanged it equals `cache/final_eval` (A_auto 1.42 / 2.01; the `single` setting costs print about 1.2 points and is used for photos only).

### Amendment A1 (30 Oct 2026, after the sheets went out, before any new photo is read by any system): deterministic reader, S1 fixed to a commit
The comparisons, statistics and rules above are unchanged. What is added:
- **S1 = the files under `pipeline/` as of commit `8f0055ed28aa64b8b84b498e6511e8d44a8cd40a`** (`reader: deterministic R7 / S0 page readers`). `assemble.py` is unchanged since 9aee3ca (A on: `K_TOL = 0.35`, `FIT_N = 0`, `HDIG_MID = False`, `C_TOL = 0`; the evaluation script sets `COLUMN_MODE = 'single'` for S1 and the original rules with `'auto'` for S0 and S1'). S0 is `S0Reader` of the same commit (printed-only model, its own orientation, original rules). `scripts/new_writers_eval.py` refuses to run if anything under `pipeline/` differs from that commit.
- **Deterministic reader (`pipeline/reader_r7.py`, test `scripts/test_reader_determinism.py`, result `cache/reader_determinism_test.txt`: PASS).** W4P1 and W7P2, three fresh processes each, for both readers: byte-identical outputs; three reads in one process: identical; R7 detections equal the final-evaluation caches. The new reader reproduces all 21 earlier R7 caches bit for bit. What had to be fixed: `ultralytics` resets the torch thread count to `min(8, cores - 1)` at every predictor setup, and the thread count changes the last bits of the detections (W4P1, 1 vs 8 threads: 23 of 120 boxes differ by at most 7e-5 px, confidences by 1.3e-6, assembled text identical), so the reader pins 8 threads (the value every cache so far used). Limits: determinism is claimed for the same machine type, library versions, weights and photo; not across a GPU, another CPU architecture or other torch / ultralytics versions. The 36% to 57% jump of W7P2 in the cloud runs was not reproduced locally and its cause was not investigated.
- **Procedure for the real run:** (1) `new_writers_eval.py detect` once, S1 and S0 detections written to `cache/detections/new_writers/{S1,S0}/` (existing files never overwritten); (2) ChatGPT replies, one file `<ID>.txt` per photo, raw; (3) `new_writers_eval.py score` once with `--assignment assignment_new_writers.csv`, results in a new directory (refused if it exists). `new_writers_eval.py selftest` passes (7 of 7).
- **Dry run on the 21 old photos (development data from now on; the new photos are the test):** `cache/dev_dryrun/`. S1 = 18.22 / 10.71, S0 = 48.87 / 48.96, S1' = 27.92 / 26.83, ChatGPT 27.89 / 1.59 (SER %, mean / median); print 1.42 / 2.01. S1, S1', ChatGPT and print equal the numbers already known (final evaluation, README), which checks the mechanics. These numbers are not evidence about the new writers. S0 differs from the cloud run in the README (47.4 / 49.0): on the local CPU the text differs on 15 of 21 photos and the SER on 8, by up to 11 points; the new-writers S0 is this local deterministic reader, the cause of the difference is not investigated.

### Amendment A2 (30 Oct 2026, before any new photo is ingested): photo intake
Writers may send `.HEIC`, `.heic`, `.jpeg`, `.JPG` (and `.jpg`, any case). The intake is the `ingest` command of `scripts/new_writers_eval.py`, committed before any photo is ingested as `c8eb8d646657cb94be731288b3464a70b745335e` (`data/new_writers/` did not exist at that point; every manifest row records the commit the intake ran with). HEIC decoding needs `pip install pillow-heif` (version recorded in the manifest). The procedure is fixed:
1. **Names.** Every received file must be named `<ID>.<ext>` with `<ID>` an ID of `assignment_new_writers.csv` (any case) and ext one of `.heic .jpg .jpeg` (any case); dotfiles such as `.DS_Store` are ignored. Anything else (unknown name, other type, subfolder), a second file for one ID, an ID that is already ingested, or a file that cannot be decoded **refuses the whole call and nothing is written**. All 18 IDs must be present exactly once; `--allow-partial` allows gradual intake, but the completing call must pass the completeness check.
2. **Originals.** Copied byte for byte, under the received name, to `data/new_writers/originals/`; the copy is checked by SHA-256. Originals are never modified or deleted.
3. **Conversion.** Every file takes the same path, JPEG or HEIC: decode, apply the EXIF orientation, convert to RGB, **no resize**, save as JPEG with quality 95 (4:4:4 chroma, no optimisation or progressive mode, no EXIF or ICC in the output) to `data/new_writers/photos_jpg/<ID>.jpg`.
4. **Manifest.** `data/new_writers/ingest_manifest.csv` gets one row per photo: original name, SHA-256 and size of the original and of the JPEG, EXIF orientation, width and height, procedure, JPEG parameters, library versions (Pillow, pillow-heif), code commit, UTC time.
5. **What every system gets.** All systems, ChatGPT included, receive `photos_jpg/<ID>.jpg`, never an original. `detect` reads that folder.
Checked on synthetic images only (`new_writers_eval.py selftest`, 20 of 20): orientation applied, no resize, quality 95 tables, byte-identical originals, refusals leave nothing behind.

### Intake record (31 Oct 2026)
All 18 photos are ingested with procedure A2: 17 on 2026-10-31 16:13:52 UTC and W11P3 as a completing call on 16:17:10 UTC (`data/new_writers/ingest_manifest.csv`, code commit `82afbbc`; 11 HEIF and 7 JPEG, all EXIF orientation 1; 6 writers x 3 sheets). The originals and the converted JPGs are not in git (`data/new_writers/originals/` and `photos_jpg/` are git-ignored); their SHA-256 values are in the manifest.
- **Provenance of W11P3:** the first intake had 17 photos; W11P3 was missing and a file `W111P3.heic` lay beside them (refused by name, never ingested). Della then supplied the file as `W11P3.heic` (1,033,149 bytes, SHA-256 `d61d357986388dad92ec40817dd17f0f6d43a97a27403e3f97847b3b837e4586`) and `W111P3.heic` no longer exists, so its identity with the renamed file cannot be checked by hash.
- **Low resolution:** four sheets have a shorter side under 1200 px: W10P3 (796x1040), W12P1 (727x1079), W12P2 (730x957), W12P3 (755x987); the originals are only 27 to 81 KB, so they were most likely sent as compressed WhatsApp photos. They are kept as pre-registered: no photo is excluded after results exist.

### ChatGPT protocol as run (reported by Della; the replies are committed before scoring)
- **Collection:** 18 replies, one per photo, with GPT-6 medium, a new chat for every photo, outside any Project, memory off, on 31 Oct and 1 Nov 2026 (file times of the saved replies, local +0700: 2026-10-31 23:29 to 2026-11-01 00:04). The input was the converted JPG `data/new_writers/photos_jpg/<ID>.jpg` of every sheet (never an original), with the unchanged prompt. The model name, the memory setting, the Project setting and the "unchanged" prompt are Della's report and cannot be verified from the files.
- **Prompt:** the `PROMPT` constant of `pipeline/vlm_eval.py` (unchanged since the 21-photo test; saved as `data/new_writers/chatgpt_prompt.txt`, 833 characters, written exactly as `print(PROMPT)`).
- **Replies:** saved as copied, not cleaned, as `<ID>.txt`; copied byte for byte into `data/new_writers/chatgpt_replies/` with their SHA-256 values in `data/new_writers/chatgpt_replies.sha256` (check with `cd data/new_writers/chatgpt_replies && shasum -a 256 -c ../chatgpt_replies.sha256`). No reply is edited. The scorer removes only a trailing backslash at the end of a line, then parses with `vlm_eval.parse`, exactly as for the 21 photos.
- **Format check before scoring:** all 18 files are present and named by ID; a reply with a format problem (prose or a refusal instead of notation, almost no parsable notes) is flagged and reported next to the results, never edited or excluded; whether it is scored is decided openly.
- Committed together with the S1 / S0 detection caches (`cache/detections/new_writers/`) and the detect log, before `score` is run.

### Timing record of the assignment
- Assignment committed as `cc52a888264d630eab4575c89abc092adec366b8` at 2026-10-30 23:21:48 +0700 (local clock; the repository has no remote, so the time is not independently attested). The kit files were created at 22:42 to 22:44 the same evening (`assignment_new_writers.csv` 22:42:38, the six guides 22:43:41 to 22:43:42).
- **Time the guides were sent to the writers: to be filled in by Della** (not verifiable from the repository). The pre-registration claims the assignment was committed before any sheet went out.

## S2, a candidate system: selection rule (written 31 Oct 2026, committed BEFORE any S2 code exists)
*(Narrowed by amendment S2-A1 below, committed before any S2 result existed: the LARAS and GATRA switches and the V-det dataset are dropped, the gatra information moves into the learned assembler, row ordering is added, and a deadline rule applies. Where this section and S2-A1 differ, S2-A1 holds.)*

S1 (commit 8f0055e) stays the primary system of the new-writers test. S2 is S1 plus three switches, all off by default, developed on development data only and locked as amendment A3 before any new photo is scored. Development data: synthetic pages of TRAIN and VAL songs and the old 21 photos. The new photos and the 22 eligible test songs (`data/new_writers_eligible_songs.csv`) are never used. Every switch defaults to off; with all off the pipeline must equal S1 (`snapshot_assemble.py --compare cache/snapshots/A_ktol035.json`: 0 changes; S1 on the 21 photos 18.22 / 10.71).

**Evidence behind the design (read-only, measured on development data before this rule was written).** Train/val ground truth: all 85 slendro songs use only 1 2 3 5 6; 219 of 245 pelog songs contain a 4 or 7 (26 do not). On the 21 photos, S1 predicts 13 digits 4/7 on slendro sheets (W1P1 10 with confidence up to 0.85, W3P2 2, W7P2 1; 9 substitutions and 4 extras, of 81 slendro substitutions) and 1 to 16 per pelog sheet; count and share do not separate the two (W1P1 12.0% vs W4P2 12.1%), so the upper bound of the laras gain is about 0.6 points. Gatra: 94.7% of ground-truth rows are multiples of 4 notes, gong sits on the 4th note of a gatra 94.0% of the time (kenong 79.7%, kempul 75.5%); S1's rows on the 21 photos are multiples of 4 only 54.4% of the time (reference 83.9%). Ceiling of better ordering for S1 on the 21 photos: mean SER 18.22 against an order-free error of 8.83, so at most 9.4 points (W1P1's 33 points are the writer's rearranged gatra).

**Switches and build order** (S2 is scored on the SAME cached S1 detections, no new detector run):
1. `LARAS` (None / 'auto' / 'given'): 4 and 7 are forbidden on slendro pages. 'auto' infers the laras from the detections (primary); 'given' takes it from the song metadata (secondary, labelled; for the new sheets the laras of the assigned song is known from the manifest).
2. `GATRA` ('off' / 'select' / 'join'): the multiple-of-4 rule chooses between candidate assemblies or accepts a fragment join.
3. `ASSEMBLER` ('rules' / 'learned'): a learned next-note linker replaces the tracking loop of `assemble_column`.

**Development datasets (seeds fixed).**
- **L1 and GAP:** the benches of `grid_c_hw.py` (Level-1 pages and the wide-gap single-column pages), VAL songs (L1 stride 1; GAP from the val pairs), seed 1, 'single' mode unless stated; geometry only.
- **V-det (detector level):** fresh synthetic handwriting pages (`synth_handwriting.synth_page`, new seeds from 20261031, digit bank `~/Downloads/results/digits_mnist.npz`) read with `R7Reader`. VAL set: every val song, 2 renders each. FIT set: every second train song (sorted by file name), 1 render each. Labels: the ground-truth boxes of the render; a detection is a "real 4/7" if it overlaps a ground-truth box of digit 4 or 7 with IoU >= 0.5. Laras from the manifest. Caveat: the detector was fine-tuned on synthetic train-song pages, so its confusions on FIT pages are optimistic; VAL renders (new handwriting) and the 21 photos are the honest checks.
- **PHOTO21:** the 21 old photos on the cached R7 boxes (`cache/detections/photos_R7`), 'single' mode, reference S1 = 18.22 / 10.71. A check, never used to choose a value.
- **PRINT:** the 43 test pages on the cached R7 boxes (`print_R7`), clean and degraded, 'auto' mode, reference 1.42 / 2.01, plus the 377 ground-truth pages of `snapshot_assemble.py`.

**Safety (all must hold, otherwise the switch is rejected).** The reference is S1's current default in the same column mode.
- PRINT: mean SER not higher than the reference in either condition (clean 1.42, degraded 2.01, compared at 0.01); snapshot: exact count not lower than 310 and 0 newly failing pages.
- L1 and GAP (val): mean SER not more than 0.3 points above the reference at any of the five strengths (GAP pooled over the three offsets).
- PHOTO21: mean SER not higher than 18.22, and no photo worse by more than 5 points.

**Adoption (in addition to safety).**
- LARAS (1a, 1b): the mean SER on V-det VAL pages is at least 0.3 points lower than with the switch off, AND at most 1% of the real 4/7 on pelog V-det VAL pages are changed or dropped.
- GATRA, ASSEMBLER: gain = mean over {L1, GAP} of (reference SER - SER with the switch), each dataset averaged over s = 0.75 and 1.0 (GAP over the three offsets), must be at least 1.0 point, AND the mean SER on PHOTO21 must be at least 1.0 point lower than 18.22.

**Frozen candidates and constants (nothing else is tried; implementation details that do not change what is selected may change).**
- LARAS auto: logistic regression on four features per page (number of 4/7 detections, their share of all digit detections, the number with confidence >= 0.8, their mean confidence), fitted on V-det FIT pages; one threshold on P(slendro), chosen on FIT as the smallest value for which no pelog FIT page with at least 3 confident (>= 0.8) 4/7 detections is called slendro. Repairs only above it, otherwise nothing is touched. 'given' uses the manifest laras.
- LARAS replacement (4/7 on a slendro page): a table P(true digit | detected digit 4 or 7, octave) counted on V-det FIT pages; replace by the argmax if its probability is at least 0.5; otherwise drop the detection if its confidence is below 0.5; otherwise keep it. If the replacement accuracy on V-det VAL is below 50%, R1 (re-decoding from the detector's class scores restricted to the allowed classes) is tried as one additional candidate.
- GATRA candidates: 'select' builds three assemblies per page (A as is; A with C_TOL 0.35 and C_MAXGAP 12; A with C_TOL 0.45 and no gap limit) and keeps the one with the highest gatra score = (rows whose length is a positive multiple of 4) / (number of rows), ties to fewer rows, then to the first listed. 'join' = C with C_TOL 0.45, no gap limit, a join accepted only if the union has a multiple of 4 notes. If both pass, the one with the larger gain; a tie goes to 'join'.
- ASSEMBLER learned: `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=0.0, early_stopping=False, random_state=0)`; prediction on one thread. Candidate links: for each note A, the notes B with dx in [0.2, 40] digit heights to its right and |dy| <= 1.0 line pitch, the 10 nearest in dx. Training pages: eligible TRAIN pages (baseline snapshot ok), 3 draws each with strength drawn uniformly from {0.25, 0.5, 0.75, 1.0} and the distortion ranges of `test_assemble_hw.py` (missing notes and extras included), in 30% of the draws also a wide gap of 4 to 8 digit heights in every line with an offset as in the GAP negatives. Decoding: `scipy.optimize.linear_sum_assignment` on -log p with a no-link cost from a threshold tau in {0.3, 0.5, 0.7}, tau chosen on L1 + GAP val by the gain defined above; rows sorted by median y as now.
- Combination: the adopted switches are combined in the build order (LARAS, GATRA, ASSEMBLER) and the combination must pass the safety conditions; if it does not, the last added switch is dropped until it does. S2 = what remains. If nothing is adopted, S2 = S1 and that is reported.

**Lock (amendment A3, before any new photo is scored).** S2's switches and constants, the SHA-256 of every model file, the commit hash, the updated `FROZEN_COMMIT` of `new_writers_eval.py`, and one new labelled secondary comparison S2 vs S1 (sign test, bootstrap, the same significance rule); S2 vs ChatGPT is not added. S1 remains the primary comparison. The 21 photos are development data used as a check only, so they carry no evidential weight for S2; the new writers are the only test.

### Result: the laras constraint (slendro = 1 2 3 5 6 only) was analysed and is NOT implemented
Analysis on development data only (read-only, 31 Oct 2026): all 85 train/val slendro songs use only 1 2 3 5 6, and 219 of 245 pelog songs contain a 4 or 7. On the 21 photos S1 predicts 13 digits 4/7 on slendro sheets (W1P1 10, W3P2 2, W7P2 1); 9 are substitutions and 4 are extras, out of 81 slendro substitutions. **The upper bound of the gain is about 9 of 1,590 notes, 0.6 points**, and only if every replacement were right. The common confusions are inside {1,2,3,5,6} (2<->5, 1<->2, 1<->6, pin<->5), which the constraint cannot touch. Inferring the laras from the detections does not work either: count and share of 4/7 do not separate slendro from pelog sheets (W1P1 12.0% slendro vs W4P2 12.1% pelog; W7P2 1.4% slendro vs W7P1 1.2% pelog). Not worth the code and the risk of changing real 4/7 on pelog pages, so nothing was built.

### Amendment S2-A1 (31 Oct 2026): narrower scope of S2, committed before any S2 result exists
State at the time of this amendment: the selection rule above is commit `ce808ac`. The only measurements that exist are the read-only analyses quoted in that section and in the result above. No S2 code, model, dataset or S2 run exists (a V-det generator script was written, never run, and deleted before it was ever committed). Changes:
1. **Dropped:** the `LARAS` switch (1a, 1b), the V-det dataset, and every rule item that refers to them.
2. **`GATRA` is no longer a separate switch** (the 'select' and 'join' candidates are removed). The gatra information enters the learned assembler as features and as a prior in the decoding (below). The only S2 switch is `ASSEMBLER` ('rules' / 'learned'), default 'rules'; the combination rule becomes trivial.
3. **Row ordering after linking is evaluated:** ORDER in {'median', 'leftmost'}: rows sorted by the median y of their notes (today) or by the y of their leftmost note, because wavy rows can still interleave. As a diagnostic ablation (reported, not an adoption candidate) the same two orderings are also run with the rules assembler.
4. **Deadline rule.** S2 must be locked as amendment A3 (all items of the Lock paragraph above) by **7 Nov 2026 or by the day all 18 new photos are ingested (`data/new_writers/ingest_manifest.csv` has 18 rows), whichever is later**. If it is not locked by then, the new-writers evaluation runs without S2 and S2 is left for a later test set. S2 is never locked after any new photo has been scored.

Frozen additions for `ASSEMBLER = 'learned'` (everything else in the rule above stays: model hyperparameters, candidate links, training pages, safety conditions on PRINT, L1, GAP and PHOTO21, the adoption gain of at least 1.0 point on L1 and GAP (val, s = 0.75 and 1.0, 'single') AND at least 1.0 point on PHOTO21, the lock):
- **Gatra features** *(corrected by amendment S2-A2 below: the feature r_A mod 4 is removed)* added to the pair features: g = dx / the page's median note spacing (median over all notes of the dx to the nearest note on the right in the same line); r_A mod 4, where r_A is the number of notes left of A (centre more than 0.2 digit heights to the left) within |dy| <= 0.6 line pitch; three binary flags for a gong, kenong or kempul detection within 1.2 digit heights horizontally and 1.5 vertically of A (the attachment rule of `assemble_column`).
- **Prior in the decoding:** objective = the sum of the log link probabilities of the chosen links plus the log (1 - p) of the candidate links not chosen for the same note, plus LAMBDA x (number of rows whose length is a positive multiple of 4). Start from the `linear_sum_assignment` solution, then greedy moves (merge two chains end to start, or cut one link), each time the one with the largest objective gain, until no move improves it or 200 moves; LAMBDA in {0, 1.0}.
- **Frozen grid:** tau in {0.3, 0.5, 0.7} x ORDER in {median, leftmost} x LAMBDA in {0, 1.0} = 12 cells, the model trained once. Chosen on L1 + GAP val by the gain defined above among the cells that pass the safety conditions; scores within 0.3 points of the best go to the simpler cell (LAMBDA 0, then ORDER median, then tau 0.5). Reported but not used for selection: the model without the gatra features, and without the slope feature.

### Amendment S2-A2 (31 Oct 2026) to S2-A1 / commit 220da88: pair features must come from the detections alone; made before any S2 result exists
Correction raised by Della. The feature r_A mod 4 ("position of A in its line", estimated by counting notes left of A in a corridor) is **removed**. Any such feature stands in for the line the linker is supposed to find; on synthetic training pages the true line is known, at prediction time it is not, and an implementation could silently take it from the truth. The same hazard applied to "local slope from A's left chain" in the plan, since a chain is already an assembly. From now on:
1. **Every pair feature is computed from the detections alone (class and box), before any assembly, by ONE function `pair_features(dets)` that is used for training and for prediction.** It receives no row id, rank, chain or label. A test removes and shuffles the provenance of the training pages and checks that the features are identical.
2. **Allowed:** distances and sizes of A and B; the local slope from neighbouring detections (least-squares line through up to 3 nearest notes to the left of A, and up to 3 to the right of B, inside a corridor of 0.6 line pitch; never from a chain); the gatra gap g = dx / the page's median note spacing; flags for a gong, kenong or kempul detection near A and near B; candidate ranks and counts, blockers of the corridor between A and B; page pitch and spacing.
3. **The multiple-of-4 information appears only in the decoding prior (LAMBDA)**, which acts after the links are scored.
4. Detection confidences are not used as features (the synthetic training pages carry none).
Everything else in S2-A1 stands: the 12-cell grid, the decoding prior, the ordering evaluation, the safety and adoption rules, the deadline.

### Amendment S2-A3 (31 Oct 2026) to S2-A1 / S2-A2: training pairs are computed on deskewed pages, as at prediction time; made before any grid, print or 21-photo result with the linker exists
What happened, in order. A first model (v0, SHA-256 `b9cf445bf7e4da465da880816c1520e50e33f41136728c54af06c6e59cd8c8df`, the frozen parameters, trained on pairs computed on the raw distorted pages) was trained and its pair diagnostics on the VAL pairs were looked at (AUC 0.9991, average precision 0.9832, the true successor is the top-scoring candidate for 98.52% of notes; kept in `cache/models/discarded_v0_pair_diagnostics.txt`). Then the switch `ASSEMBLER = 'learned'` and the decoding were written, the print snapshot with the switch off was confirmed unchanged (310/377, 0 changes), and a mechanics look at 6 synthetic VAL pages (strength 1.0, default setting tau 0.5, LAMBDA 0) showed more row fragments for the linker than for the rules (rows/true 1.33 to 2.33 against 1.11 to 1.50; SER mixed: better on 2 pages, worse on 3). Checking the decoded links against the true successors found an inconsistency of mine: `assemble()` deskews the boxes (`estimate_skew` + `_rotate`) before `assemble_column`, so the linker sees deskewed pages at prediction time but saw raw pages in training. Decoded link recall on raw vs deskewed boxes: BabarLayar 127 vs 125 of 127, Candrasari-Blabak 228 vs 220 of 245, the other four pages within 1 to 2 links.
Change: the pair-data builder applies the same `estimate_skew` and `_rotate` before `pair_features` (labels still come from the provenance). v0 is discarded; a new model (v1) is trained with the same frozen parameters on the rebuilt TRAIN pairs. Nothing else in the rule changes: features, hyperparameters, the 12-cell grid, the decoding prior, the ordering, the safety and adoption conditions, the deadline. Seen before this amendment: the v0 VAL pair diagnostics and the 6-page look above; no grid, print or 21-photo result with the linker existed. The 6 pages are the only place where rules and linker were compared, and nothing was tuned on them.

### Result of the S2 grid (31 Oct 2026): the learned assembler is NOT adopted
Run once under the frozen rule (`scripts/grid_s2_hw.py`, commit `76230cb`, output `cache/bench/gridS2.txt` and `.json`); model `linker_v1`, SHA-256 `595b396ff9f6d2f848e702ddaa1070707f837060f43e7706baccc6eb7e14737e`, trained once on the TRAIN pairs with the frozen parameters. Reference = S1 (rules, A on, median ordering).
- **All 12 cells fail the safety conditions** (so there is no selection and no adoption test): print SER up (best cells 1.46 / 2.04 to 2.06 against 1.42 / 2.01), snapshot (best cells 299 of 377 exact with 11 newly failing pages, against 310 and 0), L1 above the reference by more than 0.3 points at the strengths 0.25 to 1.0, GAP above it by more than 0.3 points at s = 0.75 for every cell and at s = 1.0 for all but one cell, the 21 photos' mean SER up, and photos worse by more than 5 points.
- **Synthetic benches (val), SER %, reference vs the least-bad cell (tau 0.3, median, LAMBDA 0):** L1 0.75: 12.25 vs 14.84; L1 1.0: 17.79 vs 18.94; GAP 0: 1.94 vs 0.99 and GAP 0.25: 6.80 vs 4.20 (better), GAP 0.75: 10.86 vs 12.29 and GAP 1.0: 15.29 vs 15.18. Bench gain (s = 0.75 and 1.0, mean of L1 and GAP) between -1.2 and -5.3 points for all cells. The linker fails the in-family benches too, although its pair-level top-1 on the VAL pairs is 98.59% (AUC 0.9988).
- **21 photos (development), mean SER:** 18.22 for the reference; 22.91 for the cell (0.3, leftmost, 0), 24.89 for (0.3, median, 0), up to 32.4 for tau 0.7. For (0.3, median, 0): better on 6 photos (W2P3 -16.2, W3P1 -14.3, W6P1 -11.6, W2P1 -8.0, W1P2 -3.1, W1P1 -2.1), worse on 13 (W4P1 3.8 -> 43.8, W5P1 0.0 -> 36.7, W6P3 +27.3, W5P2 0.0 -> 26.8, W4P3 +12.5, W7P1 +11.2, W3P2 +10.5), equal on 2.
- **Row ordering:** 'leftmost' against 'median' with the rules assembler (diagnostic): bench gain -0.02 points, 21 photos 17.53 vs 18.22, worst photo +10.5; with the linker it changes single photos a lot (W4P1 43.8 -> 15.0) but never makes a cell pass.
- **Observation, not acted on:** the errors of the rules and of the linker are largely complementary (the linker fixes W2P3, W3P1, W6P1, W2P1, which the rules get wrong; the rules are right where the linker breaks W4P1, W5P1, W5P2). Combining them would need new rules and new data; it is left for a later test set, as decided: no data are added and no rule is changed after this result.
- **Not done:** the two feature ablations (without the gatra features, without the slope feature) were to be reported for a selected cell; no cell was selected, so they were not run.
- **Caveat for the write-up:** the linker was trained and the cells chosen inside the same synthetic distortion family, so strong bench results would have proved little; the 21-photo gain condition was the real test, and it failed.

### Amendment A3 (31 Oct 2026): S2 is not adopted; S1 stays the only system under test; the S1 frozen commit moves
1. **S2 = S1.** No S2 switch passed the frozen rule (LARAS and GATRA were dropped by S2-A1; ASSEMBLER failed the grid above). The planned secondary comparison "S2 vs S1" is NOT part of the new-writers test; the comparison family is unchanged (primary S1 vs S0; secondary S1 vs ChatGPT and S1 vs S1'). The deadline rule (7 Nov 2026 or all 18 photos ingested, whichever is later) is not needed.
2. **The code stays as default-off switches** like B and C: `ASSEMBLER`, `LINK_TAU`, `LINK_LAMBDA`, `ROW_ORDER` in `assemble.py`, `pipeline/pair_data.py`, `pipeline/linker.py`, the model `cache/models/linker_v1.joblib`.
3. **S1 is now `pipeline/` as of commit `76230cbab2778794c285d834860b59ffa8b18706`** (before: `8f0055e`), because `pipeline/` gained files and switches, which made the guard of `new_writers_eval.py` refuse to run. `FROZEN_COMMIT` in that script is updated to it. Evidence that S1 is unchanged: (a) between `8f0055e` and `76230cb` the reader, detector-side and class files are byte-identical (`reader_r7.py`, `predict_page.py`, `classes.py`, `extract.py`); (b) with every switch off the print snapshot of the 377 ground-truth pages equals the A snapshot (310 exact, 0 changes); (c) `new_writers_eval.py selftest` passes (20 of 20) and the dry run on the cached development detections (`cache/dev_dryrun/results_a3`) reproduces all 84 photo x system values of the earlier dry run exactly (S1 18.22 / 10.71, S0 48.87 / 48.96, S1' 27.92 / 26.83, ChatGPT 27.89 / 1.59) and print 1.42 / 2.01. The determinism test of the reader (`cache/reader_determinism_test.txt`) concerns files that did not change.
4. Everything in A1 and A2 (the reader, determinism, procedure, photo intake) is unchanged.

## TODO (not part of this round; do not fix now)
- **Printed-only reader (S0) differs between machines.** Cloud run (`results/txt_printed_model`) vs the local CPU reader: the text differs on 15 of 21 photos and the SER on 8, by up to 11 points (local minus cloud: W5P3 +11.1, W1P2 +9.2, W6P1 -7.2). For the paper, every headline number is regenerated on this machine with the deterministic reader (`pipeline/reader_r7.py`); the README's 47.4% for the printed-only model is not reproducible locally (local 48.87%).
- **Find which step flips under tiny numeric changes.** Candidates in `read_page` / `_scaled_detect`: the orientation choice (arg-max of summed confidences over 4 rotations), the deskew decision (`|angle| > 1.5 deg` and the second detection), the rescale decision (`|s - 1| > 0.15`, digit height median), detections near the confidence threshold 0.25, NMS at IoU 0.5. Plan: run S0 on the 21 development photos with torch pinned to 1 vs 8 threads (which changes only the last bits), record per photo the orientation scores and chosen k, the skew angle and whether it was re-detected, the scale factors and the detection count, and report which photos and which step differ; then compare with the cloud text. The S0 reader is also the likeliest place for the same fragility in S1, which uses the same steps.

## Reproduce
```
.venv/bin/python pipeline/snapshot_assemble.py GT.json out.json --compare cache/snapshots/baseline.json   # print pages, 310/377 exact
.venv/bin/python pipeline/grid_assemble_hw.py GT.json --split val --stride 1 --cells 0:0:0,0.35:4:0,0.35:0:0 --out val.csv
.venv/bin/python pipeline/test_assemble_cols_hw.py GT.json --split train --pairs 60 --out cols.csv
```
GT = `~/Downloads/kepatihan_finetune_files/ground_truth.json`.
