"""Diagnostic only (nothing tuned): does the existing column cue (min _aligned_fraction over the candidate gutters of
_assemble_cols) separate the frozen bench's positives from its negatives, cell by cell?
Re-runs the frozen bench unchanged (current assemble.py defaults) and records the cue for every scored page."""
import json, os, sys
import numpy as np
ROOT = '/Users/adeliatanalina/Downloads/kepatihan_cc_handoff'
sys.path.insert(0, f'{ROOT}/pipeline')
import assemble as A
import test_assemble_cols_hw as T

FEATS = []  # per scored assembly, in the order of the bench records: (min aligned fraction or None, n candidate gutters)


def logged(dets):
    seen, orig = [], A._aligned_fraction
    def wrap(*a, **k):
        f = orig(*a, **k); seen.append(f); return f
    A._aligned_fraction = wrap
    try: rows = A.assemble(dets)
    finally: A._aligned_fraction = orig
    FEATS.append((min(seen) if seen else None, len(seen)))
    return rows, bool(seen and min(seen) < 0.3)


T.assemble_logged = logged
gt = json.load(open(os.path.expanduser('~/Downloads/kepatihan_finetune_files/ground_truth.json')))
recs = T.run(gt, 'train', 60, 1)
assert len(recs) == len(FEATS)
for r, (f, n) in zip(recs, FEATS): r['f'] = 1.0 if f is None else f; r['has_cand'] = f is not None


def auc(pos, neg):  # P(negative cue > positive cue): 1.0 = perfect (positives have the lower alignment fraction)
    p = np.array(pos)[:, None]; n = np.array(neg)[None, :]
    return float(((n > p).mean() + 0.5 * (n == p).mean()))


print('cue = min aligned fraction f (split taken if f < 0.3). AUC 0.5 = no information, 1.0 = perfect.')
print(f'{"cat":>8} {"s":>5} | pos: no gutter cand | pos: cand but f>=.3 | pos: split | neg: no cand | neg: f>=.3 | neg: split | AUC')
for cat in T.CATS:
    for s in T.LEVELS:
        P = [r for r in recs if r['kind'] == 'two_col' and r['cat'] == cat and r['level'] == s]
        N = [r for r in recs if r['kind'] == 'one_col_gap' and r['cat'] == cat and r['level'] == s]
        pc = lambda L, fn: f'{sum(fn(r) for r in L):3d}/{len(L)}'
        print(f'{cat:>8} {s:5.2f} | {pc(P, lambda r: not r["has_cand"]):>19} | {pc(P, lambda r: r["has_cand"] and r["f"] >= .3):>19} | '
              f'{pc(P, lambda r: r["two_col"]):>9} | {pc(N, lambda r: not r["has_cand"]):>12} | {pc(N, lambda r: r["has_cand"] and r["f"] >= .3):>9} | '
              f'{pc(N, lambda r: r["two_col"]):>9} | {auc([r["f"] for r in P], [r["f"] for r in N]):.2f}')
P = [r for r in recs if r['kind'] == 'two_col']; N = [r for r in recs if r['kind'] == 'one_col_gap']
print(f'\nall cells: AUC {auc([r["f"] for r in P], [r["f"] for r in N]):.2f};  positives with no gutter candidate at all: '
      f'{sum(not r["has_cand"] for r in P)}/{len(P)};  negatives: {sum(not r["has_cand"] for r in N)}/{len(N)}')
# best single threshold on f over ALL cells, only to show what this cue could ever give (not used anywhere)
best = max(((np.mean([r['f'] < t for r in P]) - np.mean([r['f'] < t for r in N]), t) for t in np.linspace(0.0, 1.0, 101)))
print(f'best threshold on f over all cells: t={best[1]:.2f}: share of positives split minus share of negatives split = {best[0]:+.2f} (current t=0.30)')
