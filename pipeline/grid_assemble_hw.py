"""Grid over the row-grouping switches of assemble.py (K_TOL, FIT_N, HDIG_MID) on the Level-1 bench.

The distorted pages are built ONCE, under the original rules (baseline_rules(): K_TOL=0, FIT_N=0, HDIG_MID off,
whatever assemble.py's defaults are), with the seeds of test_assemble_hw.py, so every cell scores exactly the same boxes. A cell then only changes assemble.py's constants and re-assembles.
Every cell x strength goes to the CSV (SER, rows found/true, false / lost 2-column counts), not just the winner.
The cell K_TOL=0, FIT_N=0, HDIG_MID=0 is the baseline (the original rules).

Selection rule (fixed before the first grid run): a cell is REJECTED if, against the baseline cell, its SER at s=0 is
higher, or its false-2-column or lost-2-column count is higher at any strength. Among the rest, take the lowest mean of
the SER at s=0.75 and s=1.0; ties go to the smaller K_TOL, then the smaller FIT_N.

Final choice on VAL (fixed before val was run; --split val runs final_choice instead of select). Cells: baseline
(0, 0, 0) and the candidates (0.35, 4, 0) and (0.35, 0, 0), same strengths and seed scheme, all val pages (stride 1).
A candidate is kept if its mean SER is not more than 0.3 points above the val baseline at ANY strength AND its
false-2-column and lost-2-column counts are not higher than the val baseline's at ANY strength (the same 2-column
check as on train). Of the kept candidates take the lower mean of the SER at s=0.75 and s=1.0; if both are kept and
those scores are within 0.5 points of each other, take the simpler (0.35, 0, 0). If neither is kept, report it;
nothing is picked without Della.

HDIG_MID (fixed before the result was read; judged on TRAIN, stride 3, for the pair of the final-choice cell, e.g.
(0.35, 0, 1) against (0.35, 0, 0)): adopt it only if it lowers the mean of the SER at s=0.75 and s=1.0 by at least
1.0 point AND is not more than 0.3 points worse at any strength. Otherwise it stays off and the result is only noted.

Usage: python grid_assemble_hw.py GT.json --split train --stride 3 --out cache/bench/grid_train.csv [--append]
         [--kt 0,0.25,0.35,0.45] [--fit 0,3,4] [--mid 0]            (product of the three lists)
         [--cells K_TOL:FIT_N:HDIG_MID,...]                         (explicit cells instead, e.g. 0.35:4:1)
"""
import argparse, csv, itertools, json, multiprocessing as mp, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble as A
from assemble import MARK_CLASSES
from eval_sequence import reference, score
from snapshot_assemble import assemble_logged
from test_assemble_hw import distort, LEVELS, baseline_rules

CASES = []  # (file, page, level, detections, reference, true rows, clean page taken as two columns)


def build_cases(gt, split, stride, seed):
    pages = [(f, p) for f, info in sorted(gt.items()) if info['split'] == split for p in info['pages'] if any(
        s['cls'] not in MARK_CLASSES for s in p['symbols'])][::stride]
    with baseline_rules():  # the cases never depend on the defaults of assemble.py
        for i, (f, p) in enumerate(pages):
            syms = p['symbols']; ref = reference(syms)
            rows_c, two_c = assemble_logged([{'cls': y['cls'], 'box': tuple(y['box'])} for y in syms])
            for li, s in enumerate(LEVELS):
                CASES.append((f, p['page'], s, distort(syms, s, np.random.default_rng([seed, i, li])), ref, len(rows_c), two_c))
    return len(pages)


def eval_cell(cell):
    kt, fit, mid = cell; A.K_TOL, A.FIT_N, A.HDIG_MID = kt, fit, bool(mid)
    by = {s: [] for s in LEVELS}
    for f, pg, s, dets, ref, n_true, two_c in CASES:
        rows, two = assemble_logged(dets)
        by[s].append((score([n for r in rows for n in r], ref)['SER'], len(rows) / max(1, n_true), two_c, two))
    out = []
    for s, R in by.items():
        single = [r for r in R if not r[2]]; double = [r for r in R if r[2]]
        out.append({'K_TOL': kt, 'FIT_N': fit, 'HDIG_MID': mid, 'level': s, 'pages': len(R),
                    'SER_mean': float(np.mean([r[0] for r in R])), 'SER_median': float(np.median([r[0] for r in R])),
                    'rows_ratio': float(np.mean([r[1] for r in R])), 'false_2col': sum(r[3] for r in single), 'n_single': len(single),
                    'lost_2col': sum(not r[3] for r in double), 'n_double': len(double)})
    return out


def select(rows):
    cells = sorted({(r['K_TOL'], r['FIT_N'], r['HDIG_MID']) for r in rows})
    get = lambda c, s: next(r for r in rows if (r['K_TOL'], r['FIT_N'], r['HDIG_MID']) == c and r['level'] == s)
    base = (0.0, 0, 0)
    if base not in cells: print('no baseline cell; cannot apply the selection rule'); return None
    keep = []
    print(f'\n{"K_TOL":>5} {"FIT_N":>5} {"MID":>3} | {"SER s=0":>8} {"s=.5":>7} {"s=.75":>7} {"s=1":>7} | rows/true s=1 | false2col (by s) | lost2col (by s) | verdict')
    for c in cells:
        g = lambda s: get(c, s)
        bad = []
        if g(0.0)['SER_mean'] > get(base, 0.0)['SER_mean'] + 1e-12: bad.append('SER@0 up')
        if any(g(s)['false_2col'] > get(base, s)['false_2col'] for s in LEVELS): bad.append('false 2-col up')
        if any(g(s)['lost_2col'] > get(base, s)['lost_2col'] for s in LEVELS): bad.append('lost 2-col up')
        score_ = np.mean([g(0.75)['SER_mean'], g(1.0)['SER_mean']])
        print(f'{c[0]:5.2f} {c[1]:5d} {c[2]:3d} | {100 * g(0.0)["SER_mean"]:7.2f}% {100 * g(0.5)["SER_mean"]:6.2f}% {100 * g(0.75)["SER_mean"]:6.2f}% '
              f'{100 * g(1.0)["SER_mean"]:6.2f}% | {g(1.0)["rows_ratio"]:13.2f} | {[g(s)["false_2col"] for s in LEVELS]} | {[g(s)["lost_2col"] for s in LEVELS]} | '
              + ('REJECTED: ' + ', '.join(bad) if bad else f'ok, score {100 * score_:.2f}%'))
        if not bad: keep.append((score_, c[0], c[1], c))
    best = min(keep)[3] if keep else None
    print('selected:', best); return best


FINAL_MARGIN, FINAL_TIE = 0.003, 0.005  # 0.3 and 0.5 points of SER (see the header)


def final_choice(rows):
    """The val rule from the header (SER margin and 2-column counts). Needs the cells (0,0,0), (0.35,4,0), (0.35,0,0) in rows."""
    get = lambda c, s: next(r for r in rows if (r['K_TOL'], r['FIT_N'], r['HDIG_MID']) == c and r['level'] == s)
    base, cands = (0.0, 0, 0), [(0.35, 4, 0), (0.35, 0, 0)]
    print(f'\n{"K_TOL":>5} {"FIT_N":>5} | SER mean % at s=0 .25 .5 .75 1.0 | rows/true s=1 | false 2-col | lost 2-col | worst gap to baseline')
    for c in [base] + cands:
        gap = max(get(c, s)['SER_mean'] - get(base, s)['SER_mean'] for s in LEVELS)
        print(f'{c[0]:5.2f} {c[1]:5d} | ' + ' '.join(f'{100 * get(c, s)["SER_mean"]:6.2f}' for s in LEVELS) +
              f' | {get(c, 1.0)["rows_ratio"]:.2f} | {[get(c, s)["false_2col"] for s in LEVELS]} | {[get(c, s)["lost_2col"] for s in LEVELS]} | {100 * gap:+.2f} pts')
    keep = []
    for c in cands:
        bad = []
        if any(get(c, s)['SER_mean'] - get(base, s)['SER_mean'] > FINAL_MARGIN + 1e-12 for s in LEVELS): bad.append('SER more than 0.3 pts above baseline')
        if any(get(c, s)['false_2col'] > get(base, s)['false_2col'] for s in LEVELS): bad.append('false 2-col up')
        if any(get(c, s)['lost_2col'] > get(base, s)['lost_2col'] for s in LEVELS): bad.append('lost 2-col up')
        print(f'{c}: ' + ('REJECTED: ' + ', '.join(bad) if bad else 'kept'))
        if not bad: keep.append(c)
    if not keep: print('final choice: NO candidate passes the val rule; report to Della'); return None
    sc = lambda c: np.mean([get(c, 0.75)['SER_mean'], get(c, 1.0)['SER_mean']])
    best = min(keep, key=sc)
    if len(keep) == 2 and abs(sc(keep[0]) - sc(keep[1])) <= FINAL_TIE + 1e-12: best = (0.35, 0, 0)
    print(f'kept: {keep}; scores: ' + ', '.join(f'{c}: {100 * sc(c):.2f}%' for c in keep) + f'\nfinal choice: {best}'); return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt'); ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--stride', type=int, default=3); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--kt', default='0,0.25,0.35,0.45'); ap.add_argument('--fit', default='0,3,4'); ap.add_argument('--mid', default='0')
    ap.add_argument('--cells', default=None); ap.add_argument('--out', required=True); ap.add_argument('--append', action='store_true')
    a = ap.parse_args()
    cells = ([(float(k), int(f), int(m)) for k, f, m in (c.split(':') for c in a.cells.split(','))] if a.cells else
             [(float(k), int(f), int(m)) for k, f, m in itertools.product(a.kt.split(','), a.fit.split(','), a.mid.split(','))])
    n = build_cases(json.load(open(a.gt)), a.split, a.stride, a.seed)
    print(f'{a.split}: {n} pages (stride {a.stride}, seed {a.seed}) x {len(LEVELS)} strengths; {len(cells)} cells', file=sys.stderr, flush=True)
    rows = []
    with mp.get_context('fork').Pool(min(max(1, os.cpu_count() - 1), len(cells))) as pool:
        for k, out in enumerate(pool.imap(eval_cell, cells)):
            rows += out; print(f'  cell {k + 1}/{len(cells)} done: {cells[k]}', file=sys.stderr, flush=True)
    new = not (a.append and os.path.exists(a.out)); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w' if new else 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['split', 'stride', 'seed'] + list(rows[0].keys()))
        if new: w.writeheader()
        w.writerows([{'split': a.split, 'stride': a.stride, 'seed': a.seed, **r} for r in rows])
    final_choice(rows) if a.split == 'val' else select(rows)


if __name__ == '__main__':
    main()
