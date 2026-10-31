"""Pair-level diagnostics of the linker on the VAL pair set (cache/pairs/val.npz; VAL songs, never used for training).
Nothing is selected or tuned here. Reported: AUC and average precision of P(link); for every note that has a true successor among
its candidates, whether the highest-scoring candidate is that successor ("top-1"), compared with two simple heuristics (smallest
slope-corrected vertical error |res_A|, nearest in x); the share of row-end notes (no true successor) whose best candidate scores
below 0.5; precision / recall at 0.5; and the same by strength and for wide-gap draws.

Usage: .venv/bin/python scripts/linker_pair_diag.py
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import linker, pair_data
from sklearn.metrics import roc_auc_score, average_precision_score


def groups(X, ci):
    """Block id per candidate link: the candidates of one note A are consecutive and start with dx_rank 0."""
    return np.cumsum(X[:, ci['dx_rank']] == 0)


def top1(p, y, g, key):
    """Share of notes with a true successor among their candidates whose best candidate by `key` (higher = better) is it."""
    hit = tot = 0
    for b in np.unique(g):
        m = np.where(g == b)[0]
        if y[m].sum() == 0: continue
        tot += 1; hit += y[m[np.argmax(key[m])]] == 1
    return hit, tot


def report(name, X, y, p, ci):
    g = groups(X, ci); res = np.abs(X[:, ci['res_A_hd']]); dxk = X[:, ci['dx_rank']]
    out = {'links': len(y), 'positive': int(y.sum())}
    if y.sum() and (y == 0).any(): out['auc'] = roc_auc_score(y, p); out['ap'] = average_precision_score(y, p)
    for nm, key in (('model', p), ('min |res_A|', -res), ('nearest in x', -dxk)):
        h, t = top1(p, y, g, key); out[f'top1 {nm}'] = f'{100 * h / max(t, 1):.2f}% ({h}/{t})'
    ends = [b for b in np.unique(g) if y[g == b].sum() == 0]; out['row-end notes with best p < 0.5'] = f'{100 * np.mean([p[g == b].max() < 0.5 for b in ends]):.1f}% of {len(ends)}'
    pred = p >= 0.5; tp = int((pred & (y == 1)).sum()); out['precision/recall @0.5'] = f'{100 * tp / max(pred.sum(), 1):.1f}% / {100 * tp / max(y.sum(), 1):.1f}%'
    print(f'\n{name}: ' + ' | '.join(f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}' for k, v in out.items()))


def main():
    z = np.load(f'{ROOT}/cache/pairs/val.npz'); X, y, page = z['X'], z['y'], z['page']; meta = json.load(open(f'{ROOT}/cache/pairs/val_meta.json'))
    ci = {k: i for i, k in enumerate(pair_data.FEATURES)}; model = linker.load_model(f'{ROOT}/cache/models/linker_v1.joblib'); p = linker.predict_link_proba(model, X)
    s = np.array([meta[k]['s'] for k in page]); gap = np.array([meta[k]['gap'] for k in page])
    report('VAL all', X, y, p, ci)
    for lv in (0.25, 0.5, 0.75, 1.0):
        m = s == lv
        if m.any(): report(f'VAL strength {lv}', X[m], y[m], p[m], ci)
    if gap.any(): report('VAL wide-gap draws', X[gap], y[gap], p[gap], ci)
    imp = []
    rng = np.random.default_rng(0); idx = rng.choice(len(y), min(len(y), 20000), replace=False); base = average_precision_score(y[idx], p[idx])
    for j, name in enumerate(pair_data.FEATURES):
        Xp = X[idx].copy(); Xp[:, j] = Xp[rng.permutation(len(idx)), j]; imp.append((base - average_precision_score(y[idx], linker.predict_link_proba(model, Xp)), name))
    print('\npermutation importance (drop in average precision on 20,000 VAL links, top 10): ' + ', '.join(f'{n} {v:.3f}' for v, n in sorted(imp, reverse=True)[:10]))


if __name__ == '__main__':
    main()
