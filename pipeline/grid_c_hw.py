"""Grid for switch C (join row pieces across gaps) of assemble.py, tested against A through the FULL assemble(), in both
COLUMN_MODEs. Everything below was fixed BEFORE the first C run (committed first).

Fixed, not tuned: K_TOL = 0.35 (A), FIT_N = 0, HDIG_MID off, SLOPE_MAX = 0.1, C_FIT = 6.
Cells (C_TOL, C_MAXGAP): the A-only cell (0, 0) and C_TOL in {0.35, 0.45} x C_MAXGAP in {12, 0} (0 = no limit), each in
COLUMN_MODE 'auto' and 'single': 10 cells. C_TOL is a share of the line pitch (like K_TOL, capped at 0.45 x pitch, never
below the tracking tolerance); C_MAXGAP is in digit heights.
Datasets (test pages are built ONCE under baseline_rules(), with the seeds of the other benches, so every cell scores
the same boxes):
  L1   ordinary Level-1 pages (test_assemble_hw.distort): train, stride 3, seed 1 (val: stride 1)
  GAP  the column bench's negatives (test_assemble_cols_hw.insert_gap): single-column pages with a wide gap in every
       line, 3 offset categories x 5 strengths: train, first 60 pairs = 120 pages, seed 1 (val: its own pairs)
Rule. For a column mode m, A-cell(m) is the cell with C_TOL = 0 in that mode.
  A C cell is REJECTED if, in EITHER mode: (i) its L1 SER mean is more than 0.3 points above A-cell(m) at any strength;
  (ii) its L1 false-2-col or lost-2-col count is higher than A-cell(m) at any strength; (iii) its GAP false-2-col total
  (all categories and strengths) is higher than A-cell(m).
  score(cell) = GAP SER mean in 'single' mode, averaged over the 3 categories and the strengths s = 0.75 and s = 1.0.
  Among the kept cells take the lowest score; scores within 0.5 points of the lowest go to the smaller C_TOL, then to
  C_MAXGAP = 0. C is ADOPTED only if that winner's score is at least 1.0 point below score(A-cell('single')).
  Otherwise C stays off. The 'auto'-mode GAP score is printed next to it but is not part of the rule.
Val: the same rule and datasets on the val split (L1 stride 1; GAP from the val pairs), with the cells = the A-cells and
the train winner; C is adopted only if it passes on val as well. The 21 photos are not touched.

Usage: python grid_c_hw.py GT.json --split train --stride 3 --pairs 60 --out cache/bench/gridC_train.csv [--cells C_TOL:C_MAXGAP:mode,...]
"""
import argparse, csv, json, multiprocessing as mp, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import assemble as A
from eval_sequence import reference, score
from snapshot_assemble import assemble_logged
import grid_assemble_hw as G
import test_assemble_cols_hw as T
from test_assemble_hw import distort, LEVELS, baseline_rules

GAP = []  # (page, category, level, detections, truth, true rows)
DEFAULT_CELLS = [(ct, cg, m) for m in ('auto', 'single') for ct, cg in ((0.0, 0), (0.35, 12), (0.35, 0), (0.45, 12), (0.45, 0))]
BASE = (0.0, 0)


def build_gap_cases(gt, split, n_pairs, seed):
    pages = T.eligible_pages(gt, split); pairs = [(pages[i], pages[i + 1]) for i in range(0, len(pages) - 1, 2)][:n_pairs]
    with baseline_rules():
        for kk, (f, p) in enumerate([pg for pair in pairs for pg in pair]):
            _, pitch, hd = T.layout(p['symbols']); truth = reference(p['symbols']); n_rows = len(A.assemble(T.clean_dets(p['symbols'])))
            for li, s in enumerate(LEVELS):
                for ci, cat in enumerate(T.CATS):  # same draws as test_assemble_cols_hw.run
                    r = np.random.default_rng([seed, kk, ci, li, 4]); g = r.uniform(4, 8) * hd
                    dy = {'aligned': 0.0, 'small': r.uniform(3, 7), 'large': r.uniform(0.25, 0.75) * pitch}[cat]
                    GAP.append((kk, cat, s, distort(T.insert_gap(p['symbols'], g, dy), s, np.random.default_rng([seed, kk, li, 3])), truth, n_rows))
    return len(pairs) * 2


def eval_cell(cell):
    ct, cg, mode = cell
    A.K_TOL, A.FIT_N, A.HDIG_MID, A.C_TOL, A.C_MAXGAP, A.COLUMN_MODE = 0.35, 0, False, ct, cg, mode
    base = {'C_TOL': ct, 'C_MAXGAP': cg, 'mode': mode}; out = []
    by = {s: [] for s in LEVELS}
    for f, pg, s, dets, ref, n_true, two_c in G.CASES:
        rows, two = assemble_logged(dets)
        by[s].append((score([n for r in rows for n in r], ref)['SER'], len(rows) / max(1, n_true), two_c, two))
    for s, R in by.items():
        single = [r for r in R if not r[2]]; double = [r for r in R if r[2]]
        out.append({**base, 'dataset': 'L1', 'cat': '', 'level': s, 'n': len(R), 'SER_mean': float(np.mean([r[0] for r in R])),
                    'rows_ratio': float(np.mean([r[1] for r in R])), 'false_2col': sum(r[3] for r in single), 'lost_2col': sum(not r[3] for r in double)})
    byg = {(c, s): [] for c in T.CATS for s in LEVELS}
    for kk, cat, s, dets, truth, n_true in GAP:
        rows, two = assemble_logged(dets)
        byg[(cat, s)].append((score([n for r in rows for n in r], truth)['SER'], len(rows) / max(1, n_true), two))
    for (cat, s), R in byg.items():
        if R: out.append({**base, 'dataset': 'GAP', 'cat': cat, 'level': s, 'n': len(R), 'SER_mean': float(np.mean([r[0] for r in R])),
                          'rows_ratio': float(np.mean([r[1] for r in R])), 'false_2col': sum(r[2] for r in R), 'lost_2col': 0})
    return out


def select(rows):
    get = lambda ds, c, m, s, cat='': next(r for r in rows if (r['dataset'], r['C_TOL'], r['C_MAXGAP'], r['mode'], r['level'], r['cat']) == (ds, c[0], c[1], m, s, cat))
    cells = sorted({(r['C_TOL'], r['C_MAXGAP']) for r in rows}); modes = sorted({r['mode'] for r in rows})
    score_ = lambda c, m: float(np.mean([get('GAP', c, m, s, cat)['SER_mean'] for cat in T.CATS for s in (0.75, 1.0)]))
    gap_false = lambda c, m: sum(get('GAP', c, m, s, cat)['false_2col'] for cat in T.CATS for s in LEVELS)
    print(f'\n{"C_TOL":>5} {"MAXGAP":>6} {"mode":>6} | L1 SER %: s=0   .5   .75   1.0 | GAP SER % at s=1: aligned small large | GAP score | GAP rows/true s=1 | GAP false 2-col | L1 false/lost 2-col')
    for c in cells:
        for m in modes:
            l1 = lambda s: 100 * get('L1', c, m, s)['SER_mean']
            print(f'{c[0]:5.2f} {c[1]:6d} {m:>6} | {l1(0.0):13.2f}{l1(0.5):6.2f}{l1(0.75):6.2f}{l1(1.0):6.2f} | '
                  + ' '.join(f'{100 * get("GAP", c, m, 1.0, k)["SER_mean"]:{w}.2f}' for k, w in (('aligned', 22), ('small', 6), ('large', 6))) +
                  f' | {100 * score_(c, m):8.2f}% | {np.mean([get("GAP", c, m, 1.0, k)["rows_ratio"] for k in T.CATS]):17.2f} | {gap_false(c, m):15d} | '
                  f'{sum(get("L1", c, m, s)["false_2col"] for s in LEVELS)}/{sum(get("L1", c, m, s)["lost_2col"] for s in LEVELS)}')
    if BASE not in cells or 'single' not in modes: print('no A-cell / single mode; cannot apply the rule'); return None
    keep = []
    for c in cells:
        if c == BASE: continue
        bad = []
        for m in modes:
            if any(get('L1', c, m, s)['SER_mean'] - get('L1', BASE, m, s)['SER_mean'] > 0.003 + 1e-12 for s in LEVELS): bad.append(f'{m}: L1 SER > 0.3 pts above A')
            if any(get('L1', c, m, s)['false_2col'] > get('L1', BASE, m, s)['false_2col'] or get('L1', c, m, s)['lost_2col'] > get('L1', BASE, m, s)['lost_2col'] for s in LEVELS): bad.append(f'{m}: L1 2-col count up')
            if gap_false(c, m) > gap_false(BASE, m): bad.append(f'{m}: GAP false 2-col up')
        print(f'cell {c}: ' + ('REJECTED: ' + '; '.join(bad) if bad else f'kept, score(single) {100 * score_(c, "single"):.2f}%'))
        if not bad: keep.append(c)
    print(f'A-cell score(single) {100 * score_(BASE, "single"):.2f}%, score(auto) {100 * score_(BASE, "auto"):.2f}% (auto not part of the rule)' if 'auto' in modes else '')
    if not keep: print('result: no C cell kept; C stays off'); return None
    lo = min(score_(c, 'single') for c in keep); best = min([c for c in keep if score_(c, 'single') <= lo + 0.005])
    gain = score_(BASE, 'single') - score_(best, 'single')
    print(f'winner {best}: score(single) {100 * score_(best, "single"):.2f}% ({100 * gain:+.2f} pts better than A); ' + (
        'ADOPT' if gain >= 0.01 - 1e-12 else 'gain below 1.0 point: C stays off')); return best if gain >= 0.01 - 1e-12 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt'); ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--stride', type=int, default=3); ap.add_argument('--pairs', type=int, default=60); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cells', default=None); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cells = [(float(c.split(':')[0]), int(c.split(':')[1]), c.split(':')[2]) for c in a.cells.split(',')] if a.cells else DEFAULT_CELLS
    gt = json.load(open(a.gt)); n1 = G.build_cases(gt, a.split, a.stride, a.seed); n2 = build_gap_cases(gt, a.split, a.pairs, a.seed)
    print(f'{a.split}: L1 {n1} pages (stride {a.stride}), GAP {n2} pages; {len(cells)} cells', file=sys.stderr, flush=True)
    rows = []
    with mp.get_context('fork').Pool(min(max(1, os.cpu_count() - 1), len(cells))) as pool:
        for k, out in enumerate(pool.imap(eval_cell, cells)):
            rows += out; print(f'  cell {k + 1}/{len(cells)} done: {cells[k]}', file=sys.stderr, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['split', 'stride', 'pairs', 'seed'] + list(rows[0].keys())); w.writeheader()
        w.writerows([{'split': a.split, 'stride': a.stride, 'pairs': a.pairs, 'seed': a.seed, **r} for r in rows])
    select(rows)


if __name__ == '__main__':
    main()
