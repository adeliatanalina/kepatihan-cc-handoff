"""Re-evaluate the fine-tuned model with page orientation chosen by the printed-only model.
Handwriting: 21 photos. Print: the 43 test songs, clean + degraded renders, same procedure as eval_sequence.py."""
import sys, os, json
PIPE = '/home/claude/ft/kepatihan_finetune_files/pipeline'
sys.path.insert(0, PIPE)
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO
import predict_page as pp
from assemble import assemble, to_text, estimate_skew
from extract import extract_pdf
from eval_sequence import reference, score
from generate_dataset import render, geometric, photometric
from hw_eval import score_folder

OUT = '/home/claude/ft/orient_fix'; os.makedirs(OUT, exist_ok=True)
OLD = YOLO('/home/claude/ft/kepatihan_finetune_files/best.pt'); NEW = YOLO('/home/claude/res/results/results_hw/best.pt')
MARKS = ('gong', 'kenong', 'kempul', 'gong_suwuk', 'kethuk', 'garis')

def read(det, orient, img, conf=0.25):
    small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
    sc = [sum(d['conf'] for d in pp._scaled_detect(orient, np.ascontiguousarray(np.rot90(small, -q)), 0.4) if d['cls'] not in MARKS) for q in range(4)]
    k = int(np.argmax(sc))
    if k: img = np.ascontiguousarray(np.rot90(img, -k))
    dets = pp._scaled_detect(det, img, conf)
    if len(dets) >= 10:
        deg = float(np.degrees(estimate_skew(dets)))
        if abs(deg) > 1.5: img = pp._rotate_image(img, deg); dets = pp._scaled_detect(det, img, conf)
    return dets

systems = {'new_oldorient': (NEW, OLD), 'old': (OLD, OLD), 'new': (NEW, NEW)}
# ---- handwriting
K = '/home/claude/handoff/kepatihan_handoff'; L = pd.read_csv(f'{K}/data/daftar_tulisan.csv')
rows = []
for name, (det, ori) in systems.items():
    d = f'{OUT}/hw_{name}'; os.makedirs(d, exist_ok=True)
    for i in L.ID:
        p = f'{d}/{i}.txt'
        if not os.path.exists(p): open(p, 'w').write(to_text(assemble(read(det, ori, cv2.imread(f'{K}/photos_jpg/{i}.jpg')))) + '\n')
    for subset, sel in [('all 21', None), ('writers 5-7', [i for i in L.ID if int(i[1]) >= 5])]:
        _, s = score_folder(d, f'{K}/data/daftar_tulisan.csv', f'{K}/data/pdfs', sel); rows.append({'system': name, 'photos': subset, **s})
    print('hw done', name, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/hw_results.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string(), flush=True)
# ---- print (same loop as eval_sequence.main: rng seed 123, dpi 200, one clean + one degraded render per page)
G = json.load(open('/home/claude/ft/kepatihan_finetune_files/ground_truth.json'))
PD = '/home/claude/ft/kit/kepatihan_kit/data/pdfs'
prow = []
for name, (det, ori) in systems.items():
    if name == 'new': continue
    rng = np.random.default_rng(123)
    for f, info in G.items():
        if not info['split'].startswith('test'): continue
        for p in info['pages']:
            ref = reference(p['symbols']); clean = render(f'{PD}/{f}', p['page'], 200)
            deg, _ = geometric(clean, [], rng, 1.0); deg = photometric(deg, rng, 1.0)
            for cond, im in [('clean', clean), ('degraded', deg)]:
                pred = [n for r in assemble(read(det, ori, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))) for n in r]
                prow.append({'system': name, 'file': f, 'page': p['page'], 'condition': cond, 'SER': score(pred, ref)['SER']})
    print('print done', name, flush=True)
pr = pd.DataFrame(prow); pr.to_csv(f'{OUT}/printed_pages.csv', index=False)
print(pr.groupby(['system', 'condition']).SER.agg(['mean', 'median', 'max', 'count']).round(4).to_string())
