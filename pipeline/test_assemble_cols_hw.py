"""Level-1 bench for the COLUMN decision of assemble(): synthetic two-column pages built from two single-column pages.

Two printed single-column pages (train or val songs only) are put side by side; each column is distorted like
handwriting by test_assemble_hw.distort at strength s, independently. Truth = the left column's notes, then the right
column's notes (eval_sequence.reference of each clean page, concatenated); the page IS two-column, so a correct
column decision is two_col = True. Scored with the same SER (eval_sequence.score) as everywhere. Test pages are built
under baseline_rules(), so they do not depend on the defaults of assemble.py; the rules under test are the current
constants of assemble.py (or --set).

LAYOUT RANGES: written BEFORE the first run; they must NOT be changed after seeing results. No photo was used.
Pages: the TRAIN split (or --split val), pages that the baseline snapshot (cache/snapshots/baseline.json) reassembles
exactly (ok) and takes as one column, with 40 to 200 notes and at least 4 rows. They are sorted by (file, page) and
paired consecutively: (1st, 2nd), (3rd, 4th), ...; the first --pairs pairs are used (default 60).
  row alignment    the right column's y positions are scaled about its first row so that its median row pitch equals
                   the left column's, and its first row is put at the left column's first row (rows aligned across the
                   gutter) BEFORE distortion and offset; box sizes unchanged
  gutter           between the right edge of the (distorted) left column and the left edge of the (distorted) right
                   column: U(4, 8) digit heights (drawn per page; one printed layout has 6.1)
  right-column     three offset categories, each page is run with all three (the right column is moved down by dy):
  y offset dy         aligned  dy = 0
                      small    dy ~ U(3, 7) pt
                      large    dy ~ U(0.25, 0.75) x the left column's clean row pitch (the right lines sit between
                               the left lines)
  strength s       LEVELS of test_assemble_hw (0, .25, .5, .75, 1); every distortion range of that file applies to each
                   column independently (seeds: [seed, pair, level, side]; the offsets use [seed, pair, category,
                   level, 2])
Report per category x strength: pages, share taken as two columns (should be 100%), SER mean / median against the
left-then-right truth, rows found / rows true (rows true = baseline rows of the two clean pages together).
Usage:
  python test_assemble_cols_hw.py GT.json [--split train|val] [--pairs 60] [--seed 1] [--out per_page.csv] [--set NAME=VALUE ...]
"""
import argparse, ast, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import assemble as A
from assemble import MARK_CLASSES
from eval_sequence import reference, score
from snapshot_assemble import assemble_logged
from test_assemble_hw import distort, LEVELS, baseline_rules

CATS = ('aligned', 'small', 'large')
SNAPSHOT = os.path.join(HERE, '..', 'cache', 'snapshots', 'baseline.json')


def clean_dets(symbols):
    return [{'cls': y['cls'], 'box': tuple(y['box'])} for y in symbols]


def layout(symbols):
    """(row y medians sorted, row pitch, digit height) of a clean single-column page, under the baseline rules."""
    rows = A.assemble(clean_dets(symbols))
    cy = lambda n: (n['box'][1] + n['box'][3]) / 2
    ys = sorted(float(np.median([cy(n) for n in r])) for r in rows)
    hd = float(np.median([n['box'][3] - n['box'][1] for r in rows for n in r if n['note'] != '.']))
    return ys, float(np.median(np.diff(ys))), hd


def eligible_pages(gt, split):
    snap = json.load(open(SNAPSHOT)); out = []
    for f, info in sorted(gt.items()):
        if info['split'] != split: continue
        for p in info['pages']:
            s = snap.get(f"{f}|{p['page']}")
            n_notes = sum(y['cls'] not in MARK_CLASSES for y in p['symbols'])
            if s and s['ok'] and not s['two_col'] and 40 <= n_notes <= 200 and s['n_rows'] >= 4: out.append((f, p))
    return out


def fit_right(symbols, ys2, pitch2, y_first_left, pitch_left):
    """Scale the right page's y positions about its first row to the left page's row pitch; first row at the left's."""
    f = float(np.clip(pitch_left / pitch2, 0.5, 2.0)); out = []
    for y in symbols:
        b = y['box']; c = (b[1] + b[3]) / 2; d = y_first_left + f * (c - ys2[0]) - c
        out.append({'cls': y['cls'], 'box': (b[0], b[1] + d, b[2], b[3] + d)})
    return out


def shifted(dets, dx, dy):
    return [{'cls': d['cls'], 'box': (d['box'][0] + dx, d['box'][1] + dy, d['box'][2] + dx, d['box'][3] + dy)} for d in dets]


def run(gt, split, n_pairs, seed, set_=()):
    for kv in set_:
        k, v = kv.split('=', 1)
        if not hasattr(A, k): sys.exit(f'assemble.py has no constant {k}')
        setattr(A, k, ast.literal_eval(v))
    pages = eligible_pages(gt, split); pairs = [(pages[i], pages[i + 1]) for i in range(0, len(pages) - 1, 2)][:n_pairs]
    print(f'{split}: {len(pages)} eligible pages -> {len(pairs)} pairs', file=sys.stderr, flush=True)
    recs = []
    for k, ((f1, p1), (f2, p2)) in enumerate(pairs):
        with baseline_rules():
            ys1, pitch1, hd = layout(p1['symbols']); ys2, pitch2, _ = layout(p2['symbols'])
            right = fit_right(p2['symbols'], ys2, pitch2, ys1[0], pitch1)
            truth = reference(p1['symbols']) + reference(right)
            n_rows_true = len(A.assemble(clean_dets(p1['symbols']))) + len(A.assemble(clean_dets(right)))
        for li, s in enumerate(LEVELS):
            with baseline_rules():
                L = distort(p1['symbols'], s, np.random.default_rng([seed, k, li, 0]))
                R = distort(right, s, np.random.default_rng([seed, k, li, 1]))
            for ci, cat in enumerate(CATS):
                r = np.random.default_rng([seed, k, ci, li, 2])
                G = r.uniform(4, 8) * hd
                dy = {'aligned': 0.0, 'small': r.uniform(3, 7), 'large': r.uniform(0.25, 0.75) * pitch1}[cat]
                dx = max(d['box'][2] for d in L) + G - min(d['box'][0] for d in R)
                rows, two = assemble_logged(L + shifted(R, dx, dy))
                sc = score([n for row in rows for n in row], truth)
                recs.append({'pair': k, 'left': f1, 'right': f2, 'cat': cat, 'level': s, 'n_ref': sc['n_ref'], 'SER': sc['SER'],
                             'rows_true': n_rows_true, 'rows_found': len(rows), 'two_col': two})
        if (k + 1) % 10 == 0: print(f'  {k + 1}/{len(pairs)} pairs', file=sys.stderr, flush=True)
    return recs


def summarise(recs):
    print(f'{"category":>8} {"s":>5} {"pages":>5} {"two-col found":>14} {"SER mean":>9} {"median":>7} {"rows found/true":>16}')
    for cat in CATS:
        for s in LEVELS:
            R = [r for r in recs if r['cat'] == cat and r['level'] == s]
            if not R: continue
            print(f'{cat:>8} {s:5.2f} {len(R):5d} {sum(r["two_col"] for r in R):>6}/{len(R):<7} {100 * np.mean([r["SER"] for r in R]):8.2f}% '
                  f'{100 * np.median([r["SER"] for r in R]):6.2f}% {np.mean([r["rows_found"] / max(1, r["rows_true"]) for r in R]):16.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt'); ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--pairs', type=int, default=60); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None); ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    recs = run(json.load(open(a.gt)), a.split, a.pairs, a.seed, a.set)
    print(f'split={a.split} pairs={a.pairs} seed={a.seed} set={a.set}'); summarise(recs)
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)


if __name__ == '__main__':
    main()
