"""Read the handwritten photos with a model and score text outputs against the source PDFs.
Same parser and metrics as tools/score_chatgpt_hw.py, so numbers are comparable with the ChatGPT test."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import extract_pdf
from eval_sequence import reference, score, EVAL_MARKS, prf
from vlm_eval import parse


def read_photos(weights, photo_dir, ids, out_dir, conf=0.25):
    """Run the full page reader on each photo and write <ID>.txt (same as predict_page.py)."""
    import cv2
    from ultralytics import YOLO
    from predict_page import read_page
    from assemble import assemble, to_text
    model = YOLO(weights); os.makedirs(out_dir, exist_ok=True)
    for i in ids:
        img = cv2.imread(os.path.join(photo_dir, i + '.jpg'))
        open(os.path.join(out_dir, i + '.txt'), 'w').write(to_text(assemble(read_page(model, img, conf))) + '\n')


def score_folder(txt_dir, list_csv, pdf_dir, ids=None):
    """Per-photo scores and a pooled summary. ids: optional subset of photo codes (e.g. writers 5 to 7)."""
    L = pd.read_csv(list_csv)
    if ids is not None: L = L[L.ID.isin(ids)]
    rows, marks = [], []
    for _, r in L.iterrows():
        p = os.path.join(txt_dir, r['ID'] + '.txt')
        if not os.path.exists(p): continue
        ref = reference(extract_pdf(os.path.join(pdf_dir, r['file']))[0][0]['symbols'])
        s = score(parse(open(p, encoding='utf-8', errors='replace').read()), ref); marks.append(s['marks'])
        rows.append({'ID': r['ID'], 'writer': r['writer'], 'n_ref': s['n_ref'], 'n_pred': s['n_pred'], 'SER': s['SER'],
                     'octave_acc': s['octave_acc'], 'exact_gatra': s['exact_gatra']})
    d = pd.DataFrame(rows)
    if d.empty: return d, {'photos': 0}
    T = {m: np.sum([x[m] for x in marks], axis=0) for m in EVAL_MARKS}
    summ = {'photos': len(d), 'SER_mean_%': d.SER.mean() * 100, 'SER_median_%': d.SER.median() * 100,
            'octave_wrong_%': 100 - d.octave_acc.mean() * 100, 'gatra_wrong_%': 100 - d.exact_gatra.mean() * 100,
            **{f'{m}_F1': prf(T[m])[2] for m in ['gong', 'kenong', 'kempul']}}
    return d, summ
