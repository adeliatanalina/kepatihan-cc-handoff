"""Diagnosis only (nothing is tuned): run the R7 setup on ONE photo, W4P1, and cache the detections.
R7 = page orientation chosen by the printed-only model, detection by the fine-tuned model, CPU.
Same steps as scripts/orient_fix_eval.read(), but every stage is saved so old/new assemble can be compared later on
IDENTICAL boxes (the detector varies between runs). Refuses to overwrite an existing cache file.

Usage: .venv/bin/python scripts/dump_w4p1_skew.py
"""
import sys, os, json, hashlib, functools
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import cv2, numpy as np
from ultralytics import YOLO
import predict_page as pp
from assemble import assemble, estimate_skew, MARK_CLASSES

DL = os.path.expanduser('~/Downloads')
OLD_W = f'{DL}/kepatihan_finetune_files/best.pt'          # printed-only (orientation)
NEW_W = f'{DL}/results/results_hw/best.pt'                 # fine-tuned (detection)
PHOTO = f'{DL}/kepatihan_handoff/photos_jpg/W4P1.jpg'
OUT = os.path.join(ROOT, 'cache', 'detections', 'W4P1_R7.json')
MD5 = {OLD_W: 'a07065a5448976291b77d40f4d91a6a7', NEW_W: '2e3fc8e34bf27964af1976cb08fc3c69'}

if os.path.exists(OUT): sys.exit(f'{OUT} exists; not overwriting (caches must stay identical).')
for w, want in MD5.items():
    got = hashlib.md5(open(w, 'rb').read()).hexdigest()
    print(os.path.basename(os.path.dirname(w)), 'md5', got, 'OK' if got == want else f'MISMATCH (expected {want})')
    if got != want: sys.exit('wrong weights; stop.')


def cpu(model):
    model.predict = functools.partial(model.predict, device='cpu')  # detect_tiled calls model.predict(...)
    return model


OLD, NEW = cpu(YOLO(OLD_W)), cpu(YOLO(NEW_W))
img = cv2.imread(PHOTO)
small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
sc = [sum(d['conf'] for d in pp._scaled_detect(OLD, np.ascontiguousarray(np.rot90(small, -q)), 0.4) if d['cls'] not in MARK_CLASSES)
      for q in range(4)]
k = int(np.argmax(sc))
if k: img = np.ascontiguousarray(np.rot90(img, -k))
dets1 = pp._scaled_detect(NEW, img, 0.25)
a1 = float(np.degrees(estimate_skew(dets1)))
dets2, a2 = None, None
if len(dets1) >= 10 and abs(a1) > 1.5:
    img2 = pp._rotate_image(img, a1); dets2 = pp._scaled_detect(NEW, img2, 0.25)
    a2 = float(np.degrees(estimate_skew(dets2)))
final = dets2 if dets2 is not None else dets1

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump({'photo': 'W4P1', 'setup': 'R7: orientation=printed-only, detector=fine-tuned, cpu, conf 0.25',
           'weights_md5': {os.path.basename(os.path.dirname(w)): m for w, m in MD5.items()},
           'orient_scores': sc, 'orient_k': k, 'skew1_deg': a1, 'skew2_deg': a2,
           'dets_first_pass': dets1, 'dets_after_deskew': dets2}, open(OUT, 'w'))
print('cached ->', OUT)

# ---- what the skew estimator sees (read-only look; same scoring as assemble.estimate_skew)
notes = [d for d in final if d['cls'] not in MARK_CLASSES]
hs = [d['box'][3] - d['box'][1] for d in notes if d['cls'] != 'pin']
hdig = float(np.median(hs)); bin_h = 0.25 * hdig
P = np.array([((d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2) for d in notes])


def sharp(deg):
    a = np.radians(deg); y = -P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a)
    return float((np.bincount(((y - y.min()) / bin_h).astype(int)).astype(float) ** 2).sum())


print(f'\norientation scores {np.round(sc, 1).tolist()} -> rot90 k={k}')
print(f'detections: first pass {len(dets1)}, after deskew {len(dets2) if dets2 is not None else "n/a (|angle| <= 1.5)"}; '
      f'notes in final {len(notes)} (reference: 80), median digit height {hdig:.1f}px')
print(f'estimate_skew: first pass {a1:+.2f} deg, after deskew {a2 if a2 is None else round(a2, 2)} deg')
print('sharpness score by angle (higher wins):')
for deg in (-6, -4.5, -3, -1.5, 0, 1.5, 3, 4.5, 6): print(f'  {deg:+5.1f} deg  {sharp(deg):8.0f}')
print(f'  estimator best on final dets: {np.degrees(estimate_skew(final)):+.2f} deg, score {sharp(np.degrees(estimate_skew(final))):.0f}')
rows = assemble(final)
print(f'\nassemble(): {len(rows)} rows (true: 5 lines); notes per row: {[len(r) for r in rows]}')
