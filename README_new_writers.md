# New-writer collection kit (W8 to W13), made 30 Oct 2026

Give `assignment_new_writers.csv` to Claude Code to commit into the pre-registration **before any sheet is sent out**.

## Contents
- `Panduan_Penulis_8.pdf` ... `Panduan_Penulis_13.pdf`: one guide per writer (instructions, symbol guide, 3 sheets, all required).
- `assignment_new_writers.csv`: photo code -> song PDF, plus how many lines/notes are copied (the scoring reference must be truncated to the same number of notes: `notes_copied`).
- `plan_sheets.py`, `build_pdfs.py`: the scripts that made the assignment and the PDFs (paths are from the cloud session; adapt before rerunning).

## How the assignment was made
- Eligible: test-split songs not among the 21 already used (22), minus the two two-column songs found by eye on 30 Oct
  (Kembangmara-Singa2.pdf, SembawaGendhing-Sembawa-DhandhanggulaMaskentar.pdf) = 20 songs.
- Copy rule: from the top of the notation, whole lines only, stopping at the last line that keeps the total <= 130 notes;
  songs with <= 130 notes are copied whole (4 songs). The sheet image shows exactly those lines.
- Truncation check (all 20 pass): the notes in the copied lines, in reading order, equal the first `notes_copied` notes
  of `eval_sequence.reference()` for that page. This is the property scoring needs.
- Change from the earlier plan: the plan said "restrict to songs whose GT passes test_assemble exactly". 5 songs
  (3 ayak-ayakan, 1 sampak, 1 more ayak-ayakan) fail that check only on how marks are attached in test_assemble's own
  reference, while their truncation check passes. Excluding them would have removed every ayak-ayakan and sampak song,
  so the direct truncation check was used instead. `gt_exact` is recorded in the plan output for the record.
- Random assignment: seed 20261030, each of 18 sheets gets a different song (2 of the 20 songs are unused).
- The writers must be new (not W1 to W7, not Della or Alam) and must not later contribute to the glyph bank.
- W9P2 (Dhenggung Asmaradana, 32 notes per line) tells the writer they may turn the paper landscape.
