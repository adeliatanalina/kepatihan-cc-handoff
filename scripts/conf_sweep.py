"""Read the 21 handwritten photos at several confidence thresholds and score each run (corrected photo-song list)."""
import os, sys, json
PIPE = '/home/claude/ft/kepatihan_finetune_files/pipeline'
KIT = '/home/claude/handoff/kepatihan_handoff'
OUT = '/home/claude/ft/conf_sweep'
sys.path.insert(0, PIPE)
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO
from predict_page import read_page
from assemble import assemble, to_text
from extract import extract_pdf
from eval_sequence import reference, score, EVAL_MARKS, prf
from vlm_eval import parse

confs = [float(c) for c in sys.argv[1:]] or [0.25, 0.10, 0.05]
model = YOLO('/home/claude/ft/kepatihan_finetune_files/best.pt')
L = pd.read_csv(os.path.join(KIT, 'data', 'daftar_tulisan.csv'))
refs = {r['ID']: reference(extract_pdf(os.path.join(KIT, 'data', 'pdfs', r['file']))[0][0]['symbols']) for _, r in L.iterrows()}
summary = []
for conf in confs:
    d = os.path.join(OUT, f'conf_{conf:.2f}'); os.makedirs(d, exist_ok=True)
    rows, marks = [], []
    for _, r in L.iterrows():
        p = os.path.join(d, r['ID'] + '.txt')
        if not os.path.exists(p):
            img = cv2.imread(os.path.join(KIT, 'photos_jpg', r['ID'] + '.jpg'))
            open(p, 'w').write(to_text(assemble(read_page(model, img, conf))) + '\n')
        s = score(parse(open(p).read()), refs[r['ID']]); marks.append(s['marks'])
        rows.append({'ID': r['ID'], 'conf': conf, 'SER': s['SER'], 'n_pred': s['n_pred'], 'n_ref': s['n_ref'],
                     'octave_acc': s['octave_acc'], 'exact_gatra': s['exact_gatra']})
        print(conf, r['ID'], round(s['SER'], 3), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(d, 'scores.csv'), index=False)
    T = {m: np.sum([x[m] for x in marks], axis=0) for m in EVAL_MARKS}
    summary.append({'conf': conf, 'SER_mean': df.SER.mean() * 100, 'SER_median': df.SER.median() * 100,
                    'octave_wrong': 100 - df.octave_acc.mean() * 100, 'gatra_wrong': 100 - df.exact_gatra.mean() * 100,
                    'notes_pred': int(df.n_pred.sum()), 'notes_ref': int(df.n_ref.sum()),
                    **{f'{m}_F1': prf(T[m])[2] for m in ['gong', 'kenong', 'kempul']}})
print(pd.DataFrame(summary).round(3).to_string(index=False))
