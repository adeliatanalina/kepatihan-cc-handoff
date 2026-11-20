"""Writer cross-validation, stage 1 (PREREG_cv.md): the frozen S1 reader on all 39 handwritten photos.

S1 = pipeline/ at new_writers_eval.FROZEN_COMMIT (check_frozen), the detect path of `new_writers_eval.py detect`
(R7Reader, CPU, conf 0.25, torch threads pinned to 8) and the scoring path of `new_writers_eval.py score` (S1 rules:
K_TOL 0.35, FIT_N 0, HDIG_MID off, C off, COLUMN_MODE 'single'; vlm_eval.parse; eval_sequence.score against the
reference built under baseline_rules()).
Photos and references:
  W1-W7   data/daftar_tulisan_CORRECTED.csv, ~/Downloads/kepatihan_handoff/photos_jpg, full reference of the source PDF
  W8-W13  assignment_new_writers.csv, data/new_writers/photos_jpg, reference truncated to notes_copied
  PDFs    ~/Downloads/kepatihan_finetune_files/kepatihan_kit/data/pdfs (the 21 W1-W7 PDFs there are md5-identical to
          ~/Downloads/kepatihan_handoff/data/pdfs)
Outputs:
  cache/detections/cv_S1/<ID>.json   detections, written once, never overwritten (an interrupted run resumes)
  results/s1_all39.csv                per-photo results (refused if it exists)
  results/txt_s1_all39/<ID>.txt       assembled S1 text
Checks:
  GATE   W8-W13: n_ref, n_pred, SER, octave_acc, exact_gatra equal cache/new_writers_results/per_photo.csv (S1 rows,
         commit dbaee39), text equals cache/new_writers_results/txt_S1/<ID>.txt, dets equal
         cache/detections/new_writers/S1/<ID>.json. Exit code 2 if anything differs.
  INFO   W1-W7: dets equal cache/detections/photos_R7/<ID>.json, SER equals cache/final_eval A_single (same rules).

Usage: .venv/bin/python scripts/cv_s1_all39.py
"""
import csv, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline')); sys.path.insert(0, HERE)
from new_writers_eval import check_frozen, RULES, truncated_reference, dets_of, save_once, read_assignment
import assemble as A
from assemble import assemble, to_text
from eval_sequence import reference, score, prf
from extract import extract_pdf
from vlm_eval import parse
from test_assemble_hw import baseline_rules

DL = os.path.expanduser('~/Downloads')
PDFS = f'{DL}/kepatihan_finetune_files/kepatihan_kit/data/pdfs'
SOURCES = [(f'{ROOT}/data/daftar_tulisan_CORRECTED.csv', f'{DL}/kepatihan_handoff/photos_jpg', 'B', False),
           (f'{ROOT}/assignment_new_writers.csv', f'{ROOT}/data/new_writers/photos_jpg', 'A', True)]
CACHE = f'{ROOT}/cache/detections/cv_S1'
OUT_CSV = f'{ROOT}/results/s1_all39.csv'; OUT_TXT = f'{ROOT}/results/txt_s1_all39'
STORED = f'{ROOT}/cache/new_writers_results'
THREADS = 8
MARKS = ('gong', 'kenong', 'kempul')
COLS = ['n_ref', 'n_pred', 'SER', 'octave_acc', 'exact_gatra']


def photos():
    rows = []
    for lst, pdir, fold, trunc in SOURCES:
        for r in read_assignment(lst):
            rows.append({'ID': r['ID'], 'writer': int(r['writer']), 'fold_test': fold, 'file': r['file'],
                         'k': int(r['notes_copied']) if trunc else None, 'photo': os.path.join(pdir, r['ID'] + '.jpg')})
    assert len(rows) == 39 and len({r['ID'] for r in rows}) == 39
    return rows


def ref_of(file, k):
    if k is not None: return truncated_reference(PDFS, file, k)
    with baseline_rules(): return reference(extract_pdf(os.path.join(PDFS, file))[0][0]['symbols'])


def detect(rows):
    todo = [r for r in rows if not os.path.exists(f'{CACHE}/{r["ID"]}.json')]
    if not todo: print(f'detect: all {len(rows)} cached'); return
    import cv2
    from reader_r7 import R7Reader
    reader = R7Reader(threads=THREADS)
    if reader.meta['threads'] != THREADS: sys.exit(f'torch threads {reader.meta["threads"]}, expected {THREADS}')
    for n, r in enumerate(todo):
        img = cv2.imread(r['photo'])
        if img is None: sys.exit(f'cannot read photo {r["photo"]}')
        save_once(f'{CACHE}/{r["ID"]}.json', {'photo': r['ID'], **reader.read(img)}); print(f'S1 {r["ID"]} done ({n + 1}/{len(todo)})', flush=True)


def main():
    check_frozen()
    if os.path.exists(OUT_CSV): sys.exit(f'{OUT_CSV} exists: not overwriting.')
    rows = photos(); detect(rows)
    os.makedirs(OUT_TXT, exist_ok=True); recs = []
    for r in rows:
        meta = json.load(open(f'{CACHE}/{r["ID"]}.json'))
        if meta.get('threads') != THREADS: sys.exit(f'{r["ID"]}: cache written with {meta.get("threads")} threads')
        ref = ref_of(r['file'], r['k'])
        for k, v in RULES['S1'].items(): setattr(A, k, v)
        text = to_text(assemble(dets_of(f'{CACHE}/{r["ID"]}.json'))) + '\n'
        open(f'{OUT_TXT}/{r["ID"]}.txt', 'w').write(text)
        sc = score(parse(text), ref)
        recs.append({'ID': r['ID'], 'writer': r['writer'], 'fold_test': r['fold_test'], 'file': r['file'], 'ref_truncated': r['k'] is not None,
                     'n_ref': sc['n_ref'], 'n_pred': sc['n_pred'], 'SER': 100 * sc['SER'], 'octave_acc': sc['octave_acc'], 'exact_gatra': sc['exact_gatra'],
                     **{f'{m}_{x}': sc['marks'][m][i] for m in MARKS for i, x in enumerate(('tp', 'fp', 'fn'))}})
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True); pd.DataFrame(recs).to_csv(OUT_CSV, index=False)
    d = pd.read_csv(OUT_CSV).set_index('ID')  # compare what was written, read back the same way as the stored CSVs

    # ------------------------------------------------------------------ GATE: W8-W13 against the stored scored run
    st = pd.read_csv(f'{STORED}/per_photo.csv'); st = st[st.system == 'S1'].set_index('ID')
    new_ids = [r['ID'] for r in rows if r['fold_test'] == 'A']; diffs = []
    for i in new_ids:
        for c in COLS:
            if not (d.at[i, c] == st.at[i, c]): diffs.append(f'{i} {c}: now {d.at[i, c]!r}, stored {st.at[i, c]!r}')
        if open(f'{OUT_TXT}/{i}.txt').read() != open(f'{STORED}/txt_S1/{i}.txt').read(): diffs.append(f'{i}: text differs from txt_S1')
        if json.load(open(f'{CACHE}/{i}.json'))['dets'] != json.load(open(f'{ROOT}/cache/detections/new_writers/S1/{i}.json'))['dets']: diffs.append(f'{i}: dets differ from cache/detections/new_writers/S1')
    same = len({x.split()[0].rstrip(':') for x in diffs})
    print(f'\nGATE W8-W13 vs stored run (dbaee39): {len(new_ids) - same}/{len(new_ids)} photos identical (numbers, text, detections)')
    for x in diffs: print('   DIFF', x)

    # ------------------------------------------------------------------ INFO: W1-W7 against earlier caches / final_eval
    fe = pd.read_csv(f'{ROOT}/cache/final_eval/per_photo.csv'); fe = fe[fe.variant == 'A_single'].set_index('ID')
    old_ids = [r['ID'] for r in rows if r['fold_test'] == 'B']; info = []
    for i in old_ids:
        if json.load(open(f'{CACHE}/{i}.json'))['dets'] != json.load(open(f'{ROOT}/cache/detections/photos_R7/{i}.json'))['dets']: info.append(f'{i}: dets differ from photos_R7')
        if not np.isclose(d.at[i, 'SER'], fe.at[i, 'SER'], rtol=0, atol=1e-9): info.append(f'{i}: SER now {d.at[i, "SER"]:.4f}, final_eval A_single {fe.at[i, "SER"]:.4f}')
    print(f'INFO  W1-W7 vs photos_R7 dets and final_eval A_single SER: {len(old_ids) - len({x.split(":")[0] for x in info})}/{len(old_ids)} identical')
    for x in info: print('   INFO', x)

    # ------------------------------------------------------------------ summary
    def line(name, sub):
        T = {m: [sub[f'{m}_{x}'].sum() for x in ('tp', 'fp', 'fn')] for m in MARKS}
        return (f'   {name:<22} n={len(sub):2d}  SER mean {sub.SER.mean():6.2f}  median {sub.SER.median():6.2f} | octave wrong {100 - 100 * sub.octave_acc.mean():5.1f}% | '
                f'exact gatra {100 * sub.exact_gatra.mean():5.1f}% | F1 gong/kenong/kempul ' + '/'.join(f'{prf(T[m])[2]:.2f}' for m in MARKS))
    print('\n================ S1 on all 39 photos, SER % ================')
    print(line('pooled (39)', d))
    print(line('fold A test: W8-W13', d[d.fold_test == 'A'])); print(line('fold B test: W1-W7', d[d.fold_test == 'B']))
    for w in sorted(d.writer.unique()): print(line(f'W{w}', d[d.writer == w]))
    sys.exit(2 if diffs else 0)


if __name__ == '__main__':
    main()
