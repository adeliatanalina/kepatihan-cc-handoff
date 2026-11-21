# Amendment CV-A3 to PREREG_cv.md and AMENDMENT_CV-A2.md (21 Nov 2026): unpaired detections and photos with glyphs the reference cannot represent

Status: committed **before** the pseudo-labels are regenerated. It changes two things in the S3 pseudo-labelling of `AMENDMENT_CV-A2.md` and nothing else. Code: `cv/make_pseudo_labels.py` (committed with this file; `selftest` 29 of 29 pass, see below). Nothing under `pipeline/` is changed (S1 frozen at `76230cb`, `check_frozen` passes).

## Disclosures (stated before any result of the new run)
- **This amendment was decided after looking at the pseudo-label previews of the CV-A2 run** (`cv/preview_pseudo/`, commit `03b68bc`): fold A W4P1, W5P1, W5P3, W6P1 and fold B W10P1, W11P2, W11P3, W12P2. **W10P1 is among them and is also a test photo of S3-A (fold A tests on W8-W13).** The assistant also looked at W5P1 at native resolution (crop of the labelled band with all S2 detections) and at the PDF text layer of its source sheet. The decision was Della's, taken after the report that follows.
- What was seen: in W10P1, legible digits detected by S2 but left unpaired by the alignment carried "unlabelled insertion" boxes, i.e. they would have been negatives; counted over all kept bands of the CV-A2 run, unlabelled detected notes were 4.8% (fold A) and 5.2% (fold B) of the note boxes in the bands, 36% in W3 and 22% in W10 (W3P1, W3P2 and W10P1 at 25% or more). In W5P1, a lone arc beside each note had no box at all.
- **No S3 model and no S3 result exist.** S2 has read all 39 photos (the CV-A2 run cached its detections; the cache is committed in a separate commit right after this one), but **S2 has not been scored on any photo** and no S2 or S3 score of any kind has been computed.
- Both changes are **general label-quality rules**: one about unpaired detections, one about what the PDF text layer says. **Neither was tuned on any score**, and no threshold below was chosen by looking at a score. (Where a threshold was looked at, it is said so.)

## 1. Unpaired detections inside kept bands are masked, unless they overlap a labelled box
In CV-A2 an unpaired detection inside a kept band (a detected note or mark with no partner in the reference, whose centre lies in the band) was left unlabelled, so it acted as a negative. Often it was a real symbol. New rule, for notes and marks alike:
- **An unpaired detection that does not overlap a labelled box is masked**: painted with the median gray of the oriented, deskewed photo (the same colour as outside the bands). It is then neither a positive nor a negative. "Does not overlap" = its box **centre is outside every labelled box of the page and its IoU with every labelled box is below 0.3**.
- **An unpaired detection that does overlap a labelled box (a duplicate of it) is left as it is.**
- The painted area is the detection box padded by 0.1 x the median note-box height (the band padding of CV-A2). The labelled boxes are restored from the photo after painting, so a masked box never cuts into a label.
- The rows kept, the labels and the bands are unchanged by this rule (the analysis is the same; only the image changes). The run checks that every photo's rows kept / total equal the CV-A2 run.

## 2. Photos whose source PDF has glyphs the reference sequence cannot represent get no copies
### Correction of the earlier claim about the arcs
The CV-A2 report said the standalone arc beside each note in W5P1 was "extra ink that the PDF does not encode". **That was wrong.** The PDF encodes it, as a class-mapped glyph. The source sheet of W5P1 (`SM_Sampak_Sampak.pdf`) has 49 notes, 90 `)` glyphs (kenong in the class map), 42 `^` glyphs (kempul) and 7 gong, i.e. **two kenong glyphs and one kempul glyph per note**. In the first row the text layer gives a `)` at x 61.3-69.8 pt, the digit `2` at 74.4-79.5, a second `)` at 72.8-81.3 and the `^` at 72.8-81.3 (the last two above the digit). The first `)` is the lone arc; 48 of the 90 kenong glyphs sit above no digit. `extract_pdf` labels every `)` as kenong, so **in all printed training data the lone arc is a labelled kenong box**: it is not background there. The hypothesis that it was a glyph outside the class map (so unlabelled in the printed data too) is refuted.
`reference()` stores marks as a set of classes per note, so the second kenong of a note collapses into the first: the reference sequence cannot represent it, and S2 did not detect the lone arcs in W5P1. In the pseudo-labels the symbol would stay visible and unlabelled, i.e. a negative for a class that is positive in the printed data.

### The rule
**A photo whose source PDF has at least one kenong glyph above no digit gets no pseudo-label copies** (it is read, analysed and reported, but gives no tiles). A kenong glyph is *above no digit* if, in the text layer of the PDF page, no note glyph overlaps it horizontally by more than 0.3 of the digit width and lies within 2.0 digit heights vertically (`lone_kenong` in the script). The rule is evaluated on the whole source page, also for W8-W13 where only the first `notes_copied` notes are copied.
- Lone kenong glyphs (notes / kenong / kempul on the page): W1P2 64 (65 / 119 / 55), W3P2 56 (57 / 105 / 49), W5P1 48 (49 / 90 / 42), W5P2 40 (41 / 74 / 34), **fold A: four photos**; W8P2 43 (198 / 146 / 55), W10P3 60 (61 / 113 / 53), **fold B: two photos**. No other of the 39 source sheets has one.
- **Dropped: W1P2, W3P2, W5P1, W5P2 (fold A) and W8P2, W10P3 (fold B).** The 17 remaining photos of fold A (of 21) and the 16 remaining photos of fold B (of 18) keep **12 / 18 copies** each; the copy counts are not changed.
- How the vertical limit was chosen, as it was looked at: the first try, 1.0 digit height, flagged 13 photos including ordinary songs whose marks sit a little farther from their digit; it was relaxed to 2.0 digit heights, which gives the same six photos as horizontal overlap alone. Both were judged on PDF geometry only, never on a score.
- Reported with the run: the rows that were kept in these photos under the CV-A2 rule set and are now lost to this rule, per writer.

## What stays as in CV-A2
Everything else of `AMENDMENT_CV-A2.md`: detections from S2 (cache `cache/detections/cv_S2/`, not read again), alignment (pairs only, no score), the row-keep rule (no deletion incl. the edge rule, every reference mark detected, no ambiguous pairing, mark owner identified), labels (PDF class, substitutions relabelled), bands and median-gray mask outside them, augmentation values and the seed-1 stream `real` per fold (the stream is consumed only by photos that give tiles, so the draws of the remaining photos differ from the CV-A2 run), tiling with `write_tiles`, 12 / 18 copies, preview selection (the same stream and candidates as before).

## Run and outputs
- New folders `~/Downloads/kepatihan_s3_data/foldA_cva3` and `foldB_cva3`, outside git. The CV-A2 folders `foldA`, `foldB` and the CV-A2 previews (`cv/preview_pseudo/`, `03b68bc`) stay as the record of that run.
- Previews: the **same photos as the CV-A2 previews** (fold A W4P1, W5P1, W5P3, W6P1; fold B W10P1, W11P2, W11P3, W12P2), drawn from the same stream and candidates. **W5P1 is now dropped by rule 2: it gets no preview and no replacement**, so fold A has 3 previews and fold B 4. They go to `cv/preview_pseudo_cva3/` and are committed separately. Colours: green label, orange relabelled, red dashed unpaired duplicate left as it is, purple dashed unpaired detection masked, blue band. They contain pieces of the photos (the kept-row bands); the photos stay out of git.
- The S2 detection cache `cache/detections/cv_S2/` (39 files) is committed in its own commit, so that S2 scoring later uses exactly these detections.
- Reported after the run: kept rows per writer before and after (and the rows lost to rule 2), the share of masked unpaired detections per writer, tiles per fold, the real-tile share (real / (real + 9,662)). The real share is expected to fall further below the 15% target; the copy counts are not re-tuned.
- If the run exposes a bug, an amendment CV-A4 precedes any re-run.

## Checks made before this commit (no photo read by the detector, no pseudo-label made)
`python cv/make_pseudo_labels.py selftest`: 29 of 29 pass. Besides the 22 checks of CV-A2 (two of them now state that the unpaired `7` and the extra kempul are masked, not left as negatives):
- an unpaired detection that overlaps no labelled box is masked (row kept, not a label, not a negative);
- a duplicate whose centre is inside a labelled note (IoU 0.65) is left as it is; a partly overlapping duplicate whose centre is outside (IoU 0.4) is left as it is; a neighbour that only touches the label (IoU 0.17) is masked;
- `overlaps_labelled`: centre inside is True, IoU 0.300 with the centre outside is True, IoU 0.18 is False, a far box is False;
- the mask paints a hole with the median gray inside a band and restores a labelled box that the hole overlaps, the rest of the band stays the photo;
- rule 2: a kenong above its digit is attached, a kenong left of a digit is lone, a kenong 3 digit heights away is lone and 1.5 digit heights away is attached; on the 39 source PDFs the rule drops exactly W1P2, W3P2, W5P1, W5P2, W8P2 and W10P3, with 48 lone kenong glyphs in W5P1;
- `check_frozen` passes.
