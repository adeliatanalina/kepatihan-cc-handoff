"""Level-1 synthetic-handwriting bench for assemble(): geometry only, exact labels, no detector.

Take the ground-truth boxes of a TRAIN or VAL song (never test), distort them like handwriting, run assemble(), and
score the note sequence with the same SER as everywhere else (eval_sequence.score against eval_sequence.reference of
the CLEAN page). Marks move with their note. Every random draw is seeded from (seed, page, level), so old and new
assemble code see exactly the same distorted pages.

DISTORTION RANGES: written from first principles BEFORE the first run; they must NOT be changed after seeing results.
No photo was measured to choose them. Likewise assemble.SLOPE_MAX = 0.1 was set before any tuning and stays fixed. Strength s is one of LEVELS = 0, .25, .5, .75, 1 (s = 0 is the clean page);
every range below is multiplied by s. 'hd' = the page's median digit height, 'row' = a true line of the clean page,
'gatra' = 4 consecutive notes of a row.
  x spread            sx = 1 + 2 s u,  u ~ U(0,1)           note spacing x1 .. x3 (about the page's top-left corner)
  y spread            sy = 1 + 1 s u,  u ~ U(0,1)           line spacing x1 .. x2
  per-row tilt        slope ~ U(-0.05, 0.05) s              about +-2.9 deg, independent for every row
  per-row offset      N(0, 0.15 hd s)
  per-gatra drift     random walk, step N(0, 0.25 hd s) per gatra, added to the notes and marks of that gatra
                      (linearly interpolated between gatra centres), so a row can wander 1-2 hd by its end
  page rotation       U(-3, 3) deg s, about the page centre
  jitter              notes N(0, 0.10 hd s) in x and y; marks N(0, 0.03 hd s)
  symbol size         every box scaled by 1 + s U(-0.2, 0.3) about its centre
  missing notes       each note dropped with probability 0.05 s (its marks stay)
  extra detections    Poisson(0.03 s x number of notes) spurious digits 1-7, size ~hd, uniform over the page box
Usage:
  python test_assemble_hw.py GT.json [--split train|val] [--limit N pages] [--seed 1] [--out per_page.csv]
         [--set NAME=VALUE ...]    set module-level constants of assemble.py (for tuning; e.g. --set K_TOL=0.3)
"""
import argparse, ast, contextlib, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble as A
from assemble import MARK_CLASSES
from eval_sequence import reference, score
from snapshot_assemble import assemble_logged

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


@contextlib.contextmanager
def baseline_rules():
    """The original row rules (K_TOL=0, FIT_N=0, HDIG_MID off, C off, COLUMN_MODE 'auto'), restored afterwards. Test
    pages are always built under these, so changing assemble.py's defaults cannot change them."""
    names = ('K_TOL', 'FIT_N', 'HDIG_MID', 'C_TOL', 'COLUMN_MODE', 'ASSEMBLER', 'ROW_ORDER'); old = [getattr(A, n) for n in names]
    for n, v in zip(names, (0.0, 0, False, 0.0, 'auto', 'rules', 'median')): setattr(A, n, v)
    try: yield
    finally:
        for n, v in zip(names, old): setattr(A, n, v)


def distort(symbols, s, rng):
    """Distorted detections [{'cls','box'}] for one page at strength s."""
    rows = A.assemble([{'cls': y['cls'], 'box': tuple(y['box'])} for y in symbols])
    notes = [n for r in rows for n in r]
    if not notes: return []
    hd = float(np.median([n['box'][3] - n['box'][1] for n in notes if n['note'] != '.'] or [20.0]))
    cx = lambda b: (b[0] + b[2]) / 2; cy = lambda b: (b[1] + b[3]) / 2
    row_of_note = {tuple(n['box']): ri for ri, r in enumerate(rows) for n in r}
    nc = np.array([[cx(n['box']), cy(n['box'])] for n in notes]); nrow = np.array([row_of_note[tuple(n['box'])] for n in notes])
    rx0 = [min(cx(n['box']) for n in r) for r in rows]
    tilt = rng.uniform(-0.05, 0.05, len(rows)) * s
    off = rng.normal(0, 0.15 * hd * s, len(rows))
    walk = []
    for r in rows:
        gx = np.array([np.mean([cx(n['box']) for n in r[i:i + 4]]) for i in range(0, len(r), 4)])
        walk.append((gx, np.cumsum(rng.normal(0, 0.25 * hd * s, len(gx)))))
    allb = np.array([y['box'] for y in symbols], float)
    ax, ay = allb[:, 0].min(), allb[:, 1].min()
    sx, sy = 1 + 2 * s * rng.uniform(), 1 + 1 * s * rng.uniform()
    th = np.radians(rng.uniform(-3, 3) * s)
    out = []
    for y in symbols:
        b = tuple(y['box']); is_note = y['cls'] not in MARK_CLASSES
        if is_note and rng.random() < 0.05 * s: continue
        x, yy = cx(b), cy(b)
        if b in row_of_note: ri = row_of_note[b]
        else: ri = int(nrow[np.argmin(np.abs(nc[:, 0] - x) + 2 * np.abs(nc[:, 1] - yy))])  # a mark follows its nearest note
        X = ax + sx * (x - ax); Y = ay + sy * (yy - ay)
        Y += off[ri] + tilt[ri] * (X - (ax + sx * (rx0[ri] - ax))) + float(np.interp(x, *walk[ri]))
        X += rng.normal(0, (0.10 if is_note else 0.03) * hd * s); Y += rng.normal(0, (0.10 if is_note else 0.03) * hd * s)
        f = 1 + s * rng.uniform(-0.2, 0.3)
        out.append([y['cls'], X, Y, (b[2] - b[0]) * f, (b[3] - b[1]) * f])
    if not out: return []
    P = np.array([[o[1], o[2]] for o in out])
    for _ in range(rng.poisson(0.03 * s * len(notes))):
        out.append([str(int(rng.integers(1, 8))), rng.uniform(P[:, 0].min(), P[:, 0].max()), rng.uniform(P[:, 1].min(), P[:, 1].max()),
                    hd * 0.6 * rng.uniform(0.8, 1.2), hd * rng.uniform(0.8, 1.2)])
    P = np.array([[o[1], o[2]] for o in out]); c0 = (P.min(0) + P.max(0)) / 2; ct, st = np.cos(th), np.sin(th)
    dets = []
    for c, X, Y, w, h in out:
        dx, dy = X - c0[0], Y - c0[1]; X, Y = c0[0] + dx * ct - dy * st, c0[1] + dx * st + dy * ct  # rotate centres only
        dets.append({'cls': c, 'box': (X - w / 2, Y - h / 2, X + w / 2, Y + h / 2)})
    return dets


def run(gt, split, limit, seed, set_=(), stride=1):
    for kv in set_:
        k, v = kv.split('=', 1)
        if not hasattr(A, k): sys.exit(f'assemble.py has no constant {k}')
        setattr(A, k, ast.literal_eval(v))
    pages = [(f, p) for f, info in sorted(gt.items()) if info['split'] == split for p in info['pages'] if any(
        s['cls'] not in MARK_CLASSES for s in p['symbols'])]
    pages = pages[::stride]  # every stride-th page of the sorted list: a fixed subset for quick tuning runs
    if limit: pages = pages[:limit]
    recs = []
    for i, (f, p) in enumerate(pages):
        syms = p['symbols']
        with baseline_rules():  # truth and distorted pages never depend on the rules being tested
            ref = reference(syms)
            rows_c, two_c = assemble_logged([{'cls': y['cls'], 'box': tuple(y['box'])} for y in syms])
        for li, s in enumerate(LEVELS):
            with baseline_rules(): dets = distort(syms, s, np.random.default_rng([seed, i, li]))
            rows_h, two_h = assemble_logged(dets)
            r = score([n for row in rows_h for n in row], ref)
            recs.append({'file': f, 'page': p['page'], 'level': s, 'n_ref': r['n_ref'], 'SER': r['SER'], 'rows_true': len(rows_c),
                         'rows_found': len(rows_h), 'two_col_clean': two_c, 'two_col': two_h})
        if (i + 1) % 50 == 0: print(f'  {i + 1}/{len(pages)} pages', file=sys.stderr, flush=True)
    return recs


def summarise(recs):
    print(f'{"level":>5} {"pages":>5} {"SER mean":>9} {"median":>7} {"rows found/true":>16} {"false 2-col":>12} {"lost 2-col":>11}')
    for s in LEVELS:
        R = [r for r in recs if r['level'] == s]
        if not R: continue
        single = [r for r in R if not r['two_col_clean']]; double = [r for r in R if r['two_col_clean']]
        print(f'{s:5.2f} {len(R):5d} {100 * np.mean([r["SER"] for r in R]):8.2f}% {100 * np.median([r["SER"] for r in R]):6.2f}% '
              f'{np.mean([r["rows_found"] / max(1, r["rows_true"]) for r in R]):16.2f} '
              f'{sum(r["two_col"] for r in single):>5}/{len(single):<6} {sum(not r["two_col"] for r in double):>4}/{len(double):<6}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt'); ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1, help='use every N-th page (after sorting)')
    ap.add_argument('--out', default=None); ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    recs = run(json.load(open(a.gt)), a.split, a.limit, a.seed, a.set, a.stride)
    print(f'split={a.split} seed={a.seed} set={a.set}'); summarise(recs)
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)


if __name__ == '__main__':
    main()
