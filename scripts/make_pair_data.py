"""Build the pair dataset for the learned linker (frozen in NOTES_row_assembly.md, S2-A1 / S2-A2).

TRAIN: every TRAIN page that the baseline reassembles exactly (snapshot ok, not two-column, >= 8 notes), 3 draws each. A draw:
strength s drawn uniformly from {0.25, 0.5, 0.75, 1.0}; the distortion ranges of test_assemble_hw.py (missing notes and extras
included); in 30% of the draws also a wide gap of 4 to 8 digit heights in every line with an offset (aligned / small /
large, as the GAP negatives of test_assemble_cols_hw.py).
VAL (diagnostics of the model only): the same for VAL pages, 1 draw each, other seeds. Test songs are never used.
Seeds: np.random.default_rng([20261031, page index (VAL: 10000 + index), draw]) for the draw, [.., 1] for the distortion.
Output (git-ignored, reproducible): cache/pairs/{train,val}.npz (X float32, y uint8, page int32, feature names) + *_meta.json.

Usage: .venv/bin/python scripts/make_pair_data.py --set train|val [--workers 8]
"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import assemble as A
from assemble import MARK_CLASSES
import pair_data as P
import test_assemble_hw as T
import test_assemble_cols_hw as C

SEED = 20261031; GT = os.path.expanduser('~/Downloads/kepatihan_finetune_files/ground_truth.json'); PAGES = []


def eligible(gt, split):
    snap = json.load(open(f'{ROOT}/cache/snapshots/baseline.json')); out = []
    for f, info in sorted(gt.items()):
        if info['split'] != split: continue
        for p in info['pages']:
            s = snap.get(f"{f}|{p['page']}")
            if s and s['ok'] and not s['two_col'] and sum(y['cls'] not in MARK_CLASSES for y in p['symbols']) >= 8: out.append((f, p))
    return out


def build(job):
    k, d, base = job; f, p = PAGES[k]; syms = p['symbols']; t0 = time.time()
    rng = np.random.default_rng([SEED, base + k, d]); s = float(rng.choice([0.25, 0.5, 0.75, 1.0])); gap = bool(rng.random() < 0.3); cat = ''
    with T.baseline_rules():
        row_of, rank_of = P.true_rows(syms)
        if gap:
            _, pitch, hd = C.layout(syms); G = float(rng.uniform(4, 8) * hd); cat = C.CATS[int(rng.integers(0, 3))]
            dy = {'aligned': 0.0, 'small': float(rng.uniform(3, 7)), 'large': float(rng.uniform(0.25, 0.75) * pitch)}[cat]
            syms = C.insert_gap(syms, G, dy)
        dets = P.distort_ids(syms, s, np.random.default_rng([SEED, base + k, d, 1]))
    # as at prediction time: assemble() deskews the boxes before assemble_column (amendment S2-A3)
    dets = A._rotate(dets, A.estimate_skew([{'cls': q['cls'], 'box': q['box']} for q in dets]))
    pairs, X = P.pair_features(dets); y, n_true, n_found = P.link_labels(dets, pairs, row_of, rank_of)
    return X, y, {'file': f, 'page': p['page'], 'draw': d, 's': s, 'gap': gap, 'offset': cat, 'n_dets': len(dets), 'n_true': n_true, 'n_found': n_found,
                  'n_pairs': len(pairs), 'sec': round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True, choices=['train', 'val']); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    global PAGES
    PAGES = eligible(json.load(open(GT)), a.set); draws, base = (3, 0) if a.set == 'train' else (1, 10000)
    jobs = [(k, d, base) for k in range(len(PAGES)) for d in range(draws)]
    print(f'{a.set}: {len(PAGES)} pages x {draws} draws = {len(jobs)} pages to build', flush=True)
    Xs, ys, pg, meta = [], [], [], []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n, (X, y, m) in enumerate(pool.imap(build, jobs, chunksize=4)):
            Xs.append(X); ys.append(y); pg.append(np.full(len(y), n, np.int32)); meta.append(m)
            if (n + 1) % 100 == 0: print(f'  {n + 1}/{len(jobs)}', flush=True)
    X = np.concatenate(Xs); y = np.concatenate(ys); page = np.concatenate(pg); os.makedirs(f'{ROOT}/cache/pairs', exist_ok=True)
    np.savez_compressed(f'{ROOT}/cache/pairs/{a.set}.npz', X=X, y=y, page=page, features=np.array(P.FEATURES))
    json.dump(meta, open(f'{ROOT}/cache/pairs/{a.set}_meta.json', 'w'))
    nt = sum(m['n_true'] for m in meta); nf = sum(m['n_found'] for m in meta)
    print(f'{a.set}: {len(y)} candidate links, {int(y.sum())} positive ({100 * y.mean():.1f}%); window coverage of the true links {100 * nf / nt:.2f}% '
          f'(gap pages {100 * sum(m["n_found"] for m in meta if m["gap"]) / max(1, sum(m["n_true"] for m in meta if m["gap"])):.2f}%); '
          f'{sum(m["gap"] for m in meta)} gap draws; slowest page {max(m["sec"] for m in meta)} s')


if __name__ == '__main__':
    main()
