"""Cache the detections for the FINAL evaluation of this assembly round (scripts/final_eval_assembly.py).

Protocol (fixed before the run):
  setup      R7: page orientation chosen by the printed-only model, detection by the fine-tuned model, CPU, conf 0.25,
             deskew + second detection when |angle| > 1.5 deg (the same steps as scripts/orient_fix_eval.read()).
  weights    printed-only a07065a5448976291b77d40f4d91a6a7, fine-tuned 2e3fc8e34bf27964af1976cb08fc3c69 (md5 checked).
  photos     the 21 handwritten photos, read once -> cache/detections/photos_R7/<ID>.json. (W4P1 is detected again in this
             run; the earlier diagnostic cache cache/detections/W4P1_R7.json stays as it is and is not used for scoring.)
  print      the 43 printed test pages, clean and degraded renders, same procedure as eval_sequence.main (dpi 200,
             rng seed 123, one degraded render per page in ground-truth order) -> cache/detections/print_R7/
  caches     written ONCE and never overwritten: an existing file is skipped (so an interrupted run can resume).
             The random stream of the degraded renders is advanced for skipped pages too, so resuming gives the same images.
The detector varies between runs, so these caches are one fixed sample; every variant is scored on exactly these boxes.

Usage: .venv/bin/python scripts/cache_final_detections.py
"""
import csv, functools, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
DL = os.path.expanduser('~/Downloads')
OLD_W = f'{DL}/kepatihan_finetune_files/best.pt'   # printed-only: orientation
NEW_W = f'{DL}/results/results_hw/best.pt'          # fine-tuned: detection
MD5 = {OLD_W: 'a07065a5448976291b77d40f4d91a6a7', NEW_W: '2e3fc8e34bf27964af1976cb08fc3c69'}
PHOTOS = f'{DL}/kepatihan_handoff/photos_jpg'
LIST = f'{ROOT}/data/daftar_tulisan_CORRECTED.csv'
PRINT_PDFS = f'{DL}/kepatihan_finetune_files/kepatihan_kit/data/pdfs'
GT = f'{DL}/kepatihan_finetune_files/ground_truth.json'
PHOTO_DIR = f'{ROOT}/cache/detections/photos_R7'; PRINT_DIR = f'{ROOT}/cache/detections/print_R7'


def photo_path(i): return f'{PHOTO_DIR}/{i}.json'
def print_path(f, page, cond): return f'{PRINT_DIR}/{os.path.splitext(f)[0]}__p{page}__{cond}.json'


def save_once(path, obj):
    """Write path atomically unless it already exists. True if written."""
    if os.path.exists(path): return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'; json.dump(obj, open(tmp, 'w')); os.replace(tmp, path); return True


def main():
    import cv2, numpy as np
    from ultralytics import YOLO
    import predict_page as pp
    from assemble import estimate_skew, MARK_CLASSES
    from generate_dataset import render, geometric, photometric
    for w, want in MD5.items():
        got = hashlib.md5(open(w, 'rb').read()).hexdigest()
        if got != want: sys.exit(f'wrong weights {w}: {got}')
    cpu = lambda m: (setattr(m, 'predict', functools.partial(m.predict, device='cpu')), m)[1]
    OLD, NEW = cpu(YOLO(OLD_W)), cpu(YOLO(NEW_W))

    def read_r7(img, conf=0.25):
        small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
        sc = [sum(d['conf'] for d in pp._scaled_detect(OLD, np.ascontiguousarray(np.rot90(small, -q)), 0.4) if d['cls'] not in MARK_CLASSES) for q in range(4)]
        k = int(np.argmax(sc))
        if k: img = np.ascontiguousarray(np.rot90(img, -k))
        dets = pp._scaled_detect(NEW, img, conf); skew, redone = None, False
        if len(dets) >= 10:
            skew = float(np.degrees(estimate_skew(dets)))
            if abs(skew) > 1.5: img = pp._rotate_image(img, skew); dets = pp._scaled_detect(NEW, img, conf); redone = True
        return {'orient_scores': sc, 'orient_k': k, 'skew_deg': skew, 'redetected': redone, 'dets': dets}

    meta = {'setup': 'R7: orientation=printed-only, detector=fine-tuned, cpu, conf 0.25', 'weights_md5': {os.path.basename(os.path.dirname(w)): m for w, m in MD5.items()}}
    ids = [r['ID'] for r in csv.DictReader(open(LIST))]
    for n, i in enumerate(ids):
        if os.path.exists(photo_path(i)): print(f'photo {i}: cached, skipped', flush=True); continue
        save_once(photo_path(i), {**meta, 'photo': i, **read_r7(cv2.imread(f'{PHOTOS}/{i}.jpg'))}); print(f'photo {i} done ({n + 1}/{len(ids)})', flush=True)
    G = json.load(open(GT)); rng = np.random.default_rng(123); k = 0
    for f, info in G.items():
        if not info['split'].startswith('test'): continue
        for p in info['pages']:
            clean = render(f'{PRINT_PDFS}/{f}', p['page'], 200)
            deg, _ = geometric(clean, [], rng, 1.0); deg = photometric(deg, rng, 1.0)  # always advance the stream
            for cond, im in (('clean', clean), ('degraded', deg)):
                path = print_path(f, p['page'], cond)
                if not os.path.exists(path): save_once(path, {**meta, 'file': f, 'page': p['page'], 'cond': cond, **read_r7(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))})
            k += 1; print(f'print {f} page {p["page"]} done ({k}/43)', flush=True)
    print('all caches written')


if __name__ == '__main__':
    main()
