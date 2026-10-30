"""Page-level evaluation: read whole test pages, assemble, and compare with the true symbol sequence.

Metrics per page (then averaged over pages):
  SER          symbol error rate = edit distance / reference length, token = note+octave
  pitch_acc    octave-blind: 1 - edit distance on note names only / length
  octave_acc   among aligned notes with the same name, share with the correct octave
  mark P/R/F1  gong/kenong/kempul/... on aligned notes
  exact_gatra  share of reference gatra (4 notes) reproduced exactly incl. marks

Usage (on Kaggle after training):
  python eval_sequence.py --weights best.pt --gt DATASET/ground_truth.json --pdf_dirs PDFS SLENDRO --out results.csv
"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble import assemble, MARK_CLASSES, split_note

EVAL_MARKS = ['gong', 'kenong', 'kempul', 'gong_suwuk', 'kethuk', 'garis']


def reference(symbols):
    """True reading of the page. Note ORDER and octaves = PDF text order (the typesetter's own order, independent
    of our layout rules). MARKS are attached by position to the note they sit on (the text order puts a mark that
    starts a line after the previous line's last note, so it is not reliable for marks)."""
    rows = assemble([{'cls': s['cls'], 'box': tuple(s['box'])} for s in symbols])
    marks_by_box = {tuple(n['box']): list(n['marks']) for r in rows for n in r}
    out = []
    for s in symbols:
        if s['cls'] in MARK_CLASSES: continue
        n, o = split_note(s['cls'])
        out.append({'note': n, 'octave': o, 'marks': marks_by_box.get(tuple(s['box']), [])})
    return out


def reference_text_order(symbols):
    """Note sequence in PDF text order (marks follow their note; kethuk precedes it). Used only as a check."""
    ref, pending = [], []
    for s in symbols:
        if s['cls'] == 'kethuk': pending.append('kethuk'); continue
        if s['cls'] in MARK_CLASSES:
            if ref and s['cls'] not in ref[-1]['marks']: ref[-1]['marks'].append(s['cls'])
            continue
        n, o = split_note(s['cls']); ref.append({'note': n, 'octave': o, 'marks': pending}); pending = []
    return ref


def align(a, b):
    """Levenshtein alignment; returns (distance, list of matched index pairs (i, j))."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), np.int32); D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ai != b[j - 1]))
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]): pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return int(D[n, m]), pairs[::-1]


def score(pred, ref):
    tok = lambda x: x['note'] + x['octave']
    ser, _ = align([tok(x) for x in ref], [tok(x) for x in pred])
    pd, pairs = align([x['note'] for x in ref], [x['note'] for x in pred])
    oct_ok = [ref[i]['octave'] == pred[j]['octave'] for i, j in pairs if ref[i]['note'] == pred[j]['note'] and ref[i]['note'] != '.']
    tp = fp = fn = 0; per = {m: [0, 0, 0] for m in EVAL_MARKS}
    matched_r = set(i for i, _ in pairs); matched_p = set(j for _, j in pairs)
    for i, j in pairs:
        R, P = set(ref[i]['marks']), set(pred[j]['marks'])
        for m in EVAL_MARKS:
            per[m][0] += (m in R and m in P); per[m][1] += (m in P and m not in R); per[m][2] += (m in R and m not in P)
    for i, r in enumerate(ref):
        if i not in matched_r:
            for m in r['marks']: per[m][2] += 1
    for j, p in enumerate(pred):
        if j not in matched_p:
            for m in p['marks']: per[m][1] += 1
    # exact gatra: compare reference gatra with the aligned prediction
    full = lambda x: (x['note'], x['octave'], tuple(sorted(x['marks'])))
    jmap = dict(pairs); g_ok = g_n = 0
    for g in range(0, len(ref) - len(ref) % 4, 4):
        g_n += 1
        g_ok += all(i in jmap and full(ref[i]) == full(pred[jmap[i]]) for i in range(g, g + 4))
    L = max(1, len(ref))
    return {'n_ref': len(ref), 'n_pred': len(pred), 'SER': ser / L, 'pitch_acc': 1 - pd / L,
            'octave_acc': float(np.mean(oct_ok)) if oct_ok else float('nan'),
            'exact_gatra': g_ok / max(1, g_n), 'marks': per}


def prf(t):
    tp, fp, fn = t
    p = tp / (tp + fp) if tp + fp else float('nan'); r = tp / (tp + fn) if tp + fn else float('nan')
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float('nan')
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True); ap.add_argument('--gt', required=True)
    ap.add_argument('--pdf_dirs', nargs='+', required=True); ap.add_argument('--out', default='page_eval.csv')
    ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--dpi', type=float, default=200)
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO
    from predict_page import read_page
    from generate_dataset import render, geometric, photometric
    model = YOLO(a.weights); G = json.load(open(a.gt)); rng = np.random.default_rng(123)
    find = lambda f: next(os.path.join(d, f) for d in a.pdf_dirs if os.path.exists(os.path.join(d, f)))
    rows_out = []; agg = {}
    for f, info in G.items():
        if not info['split'].startswith('test'): continue
        for p in info['pages']:
            ref = reference(p['symbols'])
            clean = render(find(f), p['page'], a.dpi)
            deg, _ = geometric(clean, [], rng, 1.0); deg = photometric(deg, rng, 1.0)
            for cond, im in [('clean', clean), ('degraded', deg)]:
                pred = [n for r in assemble(read_page(model, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), a.conf)) for n in r]
                s = score(pred, ref); key = (info['split'], cond)
                agg.setdefault(key, []).append(s)
                rows_out.append({'file': f, 'page': p['page'], 'split': info['split'], 'condition': cond,
                                 **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items() if k != 'marks'}})
            print(f, p['page'], 'done', flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    print('\n=== page-level results (mean over pages) ===')
    for key, L in sorted(agg.items()):
        tot = {m: np.sum([s['marks'][m] for s in L], axis=0) for m in EVAL_MARKS}
        line = f"{key[0]:<12} {key[1]:<9} pages={len(L):<3} SER={np.mean([s['SER'] for s in L]):.3f} " \
               f"pitch_acc={np.mean([s['pitch_acc'] for s in L]):.3f} octave_acc={np.nanmean([s['octave_acc'] for s in L]):.3f} " \
               f"exact_gatra={np.mean([s['exact_gatra'] for s in L]):.3f}"
        print(line)
        for m in ['gong', 'kenong', 'kempul', 'garis']:
            p_, r_, f_ = prf(tot[m]); print(f"      {m:<8} P={p_:.3f} R={r_:.3f} F1={f_:.3f} (n={int(tot[m][0] + tot[m][2])})")


if __name__ == '__main__':
    main()
