"""Evaluate the detector on real phone photos of printed test pages.
Photos are named <ID>_<a|b|c>.jpg; daftar_foto.csv maps ID -> source PDF. No manual labels needed:
the true reading comes from the source PDF.
Usage: python eval_photos.py --weights best.pt --photos DIR --list daftar_foto.csv --pdfs PDF_DIR --out photo_results.csv [--save_vis DIR]"""
import argparse, csv, os, sys
import numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import extract_pdf
from assemble import assemble, to_text
from eval_sequence import reference, score, EVAL_MARKS, prf
from predict_page import read_page, draw

COND = {'a': 'normal', 'b': 'tilted', 'c': 'bad_light'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True); ap.add_argument('--photos', required=True)
    ap.add_argument('--list', required=True); ap.add_argument('--pdfs', required=True)
    ap.add_argument('--out', default='photo_results.csv'); ap.add_argument('--save_vis', default=None)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--v1', action='store_true', help='no orientation/deskew pre-processing')
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    ids = {r['ID']: r for r in csv.DictReader(open(a.list))}
    rows, marks = [], {}
    for f in sorted(os.listdir(a.photos)):
        if not f.lower().endswith(('.jpg', '.jpeg', '.png')): continue
        pid, c = os.path.splitext(f)[0].split('_')
        info = ids[pid]; ref = reference(extract_pdf(os.path.join(a.pdfs, info['file']))[0][0]['symbols'])
        img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(os.path.join(a.photos, f))).convert('RGB')), cv2.COLOR_RGB2BGR)
        dets, img = read_page(model, img, a.conf, normalise=not a.v1, return_image=True); rows_ = assemble(dets)
        pred = [n for r in rows_ for n in r]; s = score(pred, ref)
        cond = COND.get(c, c); marks.setdefault(cond, []).append(s['marks'])
        rows.append({'photo': f, 'ID': pid, 'file': info['file'], 'laras': info['laras'], 'condition': cond,
                     **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items() if k != 'marks'}})
        if a.save_vis:
            os.makedirs(a.save_vis, exist_ok=True); draw(img, dets, os.path.join(a.save_vis, f[:-4] + '_boxes.jpg'))
            open(os.path.join(a.save_vis, f[:-4] + '.txt'), 'w').write(to_text(rows_) + '\n')
        print(f, 'SER=%.3f' % s['SER'], flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby('condition')[['SER', 'pitch_acc', 'octave_acc', 'exact_gatra']].agg(['mean', 'median']).round(3).to_string())
    for cond, L in marks.items():
        tot = {m: np.sum([x[m] for x in L], axis=0) for m in EVAL_MARKS}
        print(cond, ' '.join(f"{m}:F1={prf(tot[m])[2]:.3f}" for m in ['gong', 'kenong', 'kempul']))


if __name__ == '__main__':
    main()
