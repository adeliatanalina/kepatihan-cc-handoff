"""Assembly robustness: perfect boxes (from the PDF) + strong photo-like distortion -> how often is the reading wrong?"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble import assemble
from eval_sequence import reference, score
from generate_dataset import geometric
from extract import extract_pdf
man, pdfs = sys.argv[1], sys.argv[2]
m = pd.read_csv(man); rng = np.random.default_rng(7); out = []
for _, r in m.iterrows():
    for p in extract_pdf(os.path.join(pdfs, r.file))[0]:
        s = 200 / 72; img = np.full((int(p['h'] * s), int(p['w'] * s)), 255, np.uint8)
        ref = reference(p['symbols'])
        _, nb = geometric(img, [tuple(np.array(x['box']) * s) for x in p['symbols']], rng, 1.0)
        pred = [n for rr in assemble([{'cls': x['cls'], 'box': b} for x, b in zip(p['symbols'], nb)]) for n in rr]
        sc = score(pred, ref); out.append((r.file, r.split, sc['SER'], sc['exact_gatra']))
d = pd.DataFrame(out, columns=['file', 'split', 'SER', 'gatra'])
print('pages', len(d), '| SER mean', round(d.SER.mean(), 4), '| pages with SER>0.05:', int((d.SER > 0.05).sum()))
print(d.sort_values('SER', ascending=False).head(8).to_string())
