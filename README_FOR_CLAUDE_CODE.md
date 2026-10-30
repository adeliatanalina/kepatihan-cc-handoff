# Handoff for Claude Code: Kepatihan OMR, improving handwriting (30 Oct 2026)

You are helping **Della (Adelia Tanalina Yumna)**, Informatics, ITS Surabaya. She continued this research from her
partner Alam. The project reads **kepatihan** (Javanese gamelan number notation) from photos and outputs text, CSV and MIDI.

How to work with her:
- Step by step, one stage at a time; check in after each stage.
- Code changes: **minimal, incremental, with annotated diffs**. Explain what changed and why.
- She may write in English or Indonesian; explain in simple language.
- Be honest; never inflate results. Every number must come from a file or a script you ran.

Read `CHANGES_2026-10-25.md` too: it records a data fix and every result so far.

---

## 1. Where the files are (this kit is small; the big files are on her computer)

In this kit:
- `pipeline/`: all code (Alam's, plus `synth_handwriting.py` and `hw_eval.py` added on 26 Oct)
- `data/daftar_tulisan_CORRECTED.csv`: photo code -> song PDF. **Use this one.** The original list had 4 pairs swapped
  (W2P1/P2, W4P1/P3, W5P1/P2, W7P1/P2); kept as `daftar_tulisan_ORIGINAL_before_fix.csv` for the record only.
- `data/chatgpt_answers_clean/`: ChatGPT (GPT-6 medium) replies per photo (trailing backslashes removed).
- `results/`: all scores (see section 3).
- `scripts/`: evaluation scripts used so far and the Kaggle notebook. **They contain absolute paths from the cloud
  session (/home/claude/...); adapt paths before running.**
- `deck/build_v3.js`: the current slide build script (29 slides).

Big files she already has (ask her where they are on disk):
| What | Where it came from |
|---|---|
| 373 source PDFs + `manifest.csv` (train/val/test split by song) | `kepatihan_hw_kit_part1_code_data.zip` (or Alam's `kepatihan_kit.zip`) |
| 21 handwritten photos `W1P1.jpg` ... `W7P3.jpg` | `kepatihan_hw_kit_part2/part3` zips (or `kepatihan_handoff.zip` / `photos_jpg`) |
| Printed-only model `best.pt` (md5 a07065a5448976291b77d40f4d91a6a7) | Alam's `kepatihan_finetune_files` / `part4_model.zip` |
| Fine-tuned model `best.pt` (md5 2e3fc8e34bf27964af1976cb08fc3c69) | Kaggle output `results.zip` -> `results_hw/best.pt` |
| Original handoff with deck, fonts, images | `kepatihan_handoff.zip` |

Python deps: `ultralytics pypdfium2 opencv-python numpy pandas matplotlib`.

## 2. The system in brief
- YOLO11s detector, 28 classes (21 pitches = 7 digits x 3 octaves, pin, gong, kenong, kempul, gong_suwuk, kethuk, garis).
- Labels come free from the PDF text layer (`extract.py`); 95,610 symbols, 373 songs, split by song 293/37/43.
- Reading a photo (`predict_page.read_page`): try 4 orientations, rescale digits to ~20 px, 640 px tiles with 25%
  overlap + NMS, deskew if > 1.5 deg, then **rule-based assembly** of rows, gatra and marks (`assemble.py`).
- Scoring: `eval_sequence.score` (SER = edit distance on note+octave vs the source PDF); `hw_eval.score_folder` for
  the 21 photos; the same parser (`vlm_eval.parse`) is used for ChatGPT, so all numbers are comparable.

## 3. Results so far (handwriting = 21 photos, 7 writers, 1,590 notes; none used in training)
| System | SER mean | SER median | Print SER clean / degraded |
|---|---|---|---|
| Printed-only model | 47.4% | 49.0% | 1.6% / 1.5% |
| Fine-tuned on synthetic handwriting, own orientation | 48.6% | 34.8% | 8.4% / 11.7% (Kaggle) |
| Fine-tuned, **orientation chosen by printed-only model** | **27.3%** | **26.8%** | 1.4% / 2.5% |
| ChatGPT (GPT-6 medium) | 27.9% | 1.6% | 5.8% (30 printed photos) |

- Fine-tuned + old-model orientation is better than the printed-only model on 17 of 21 photos (sign p = 0.007,
  95% bootstrap CI of the gain 11.5 to 28.0 points). **Preliminary**: that orientation rule was chosen after
  seeing these 21 photos.
- Reason: the fine-tuned model reads upside-down pages almost as confidently as upright ones.
- Run-to-run variation: the same model gives slightly different outputs between runs (mean +-0.5 points, but one
  photo, W7P2, moved 36% -> 57%). Compare systems only within one run until this is fixed.

## 4. Error analysis of the fine-tuned model (30 Oct) -> what to fix
| | Printed-only | Fine-tuned (+old orientation) |
|---|---|---|
| Order-free recall (notes found) | 68.5% | **97.4%** |
| Order-free precision | 85.1% | **92.2%** |
| Substitutions / missed / extra (of 1,590) | 25.0% / 21.6% / 2.1% | 11.6% / 5.0% / 10.6% |

Recognition is now mostly fine; **most remaining SER comes from reading order and extra detections.**
- **Row assembly breaks on handwriting.** Example W4P1: one handwritten row comes out as 3 to 4 short rows in the
  wrong order. `assemble.py` thresholds assume flat, evenly spaced printed rows.
- **Show-through.** W6P3: notation on the back of the sheet shows through faintly at the bottom; the fine-tuned
  model reads it as notes (the old model did not).
- Remaining confusions: 3->2, 1->2, 5->2; pin dots (`.`) under-read; `2` over-read.

## 5. Plan (agreed with Della; do it in this order)
1. **Robust row assembly** (code only, no training). Read `assemble.py`, find where rows split on handwriting,
   make row grouping adaptive (scale by the page's digit height, follow wavy or tilted baselines, use gatra spacing
   as a check). **Tune and test it on synthetic handwritten pages** (`synth_handwriting.synth_page` gives pages with
   wavy rows AND exact labels), then report once on the 21 real photos. Printed SER must not get worse.
2. **Remove false detections:** add show-through (faint mirrored page, unlabelled) to `synth_handwriting.py`;
   optionally drop detections much lighter than the page's typical ink.
3. **Proper orientation fix:** add upside-down pages with empty labels to training (or a small orientation classifier),
   so the post-hoc "orientation from the old model" rule is no longer needed.
4. **More realistic glyphs:** a local glyph bank (10 to 20 people fill a sheet of 1 to 7, dots, arcs, circles), more
   pen-width and dot-size variation.
5. **Real handwriting fine-tune:** correct boxes for writers 1 to 4 (Label Studio / Roboflow), train, test on writers 5 to 7 only.
6. **Trustworthy evaluation:** collect 3 to 5 NEW writers as a clean test set; make the reader deterministic;
   re-check print after every change.

Steps 2 and 3 can share one Kaggle run (notebook in `scripts/kepatihan_hw_finetune.ipynb`; ~1.5 h on T4;
keep `fliplr=0`, keep printed data in the mix, keep `QUICK_TEST` for a smoke run first).

## 6. Rules
- **Never tune on the 21 test photos** (thresholds, rules, model selection). Use synthetic pages or writers 1 to 4.
- Split handwriting **by writer**, never by page.
- Always report print (43 test songs, clean + degraded) next to handwriting.
- Report results whichever way they go, with the sign test and bootstrap interval; call nothing significant if
  p >= 0.05 or the interval contains 0.
