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
NEGATIVE CASES (added and frozen before any result of this bench was looked at; truth two_col = False): the SAME
pages as above (both pages of every pair, so 2 x pairs of them) as ONE column with a wide gap in the middle of every
line. Each line of 8 or more notes is split at the gatra boundary nearest its middle (4 x round(n / 8) notes on the
left); everything right of the split moves right by the gap G ~ U(4, 8) digit heights and down by dy, with the same
three offset categories (aligned / small 3-7 pt / large 0.25-0.75 x the page's own row pitch); a mark moves with its
nearest note. Lines shorter than 8 notes are left alone. The gapped clean page is then distorted as a whole page by
test_assemble_hw.distort at the same strengths (seeds [seed, page, level, 3]; gap and offset use [seed, page,
category, level, 4]). Truth = that page's own reading order (eval_sequence.reference of the clean page); rows true =
baseline rows of the clean page. A column fix counts only if the positives' LOST 2-col goes down AND the negatives'
FALSE 2-col does not go up (counts over all categories and strengths are printed at the end).
Report per category x strength: pages, share taken as two columns (positives: should be 100%; negatives: 0%), SER
mean / median against the truth, rows found / rows true (rows true = baseline rows of the clean pages).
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


def insert_gap(symbols, G, dy):
    """Single-column page with a wide gap in the middle of every line (see the header): the part of each line right of
    the split moves right by G and down by dy; marks move with their nearest note."""
    rows = A.assemble(clean_dets(symbols)); notes = [n for r in rows for n in r]
    cx = lambda b: (b[0] + b[2]) / 2; cy = lambda b: (b[1] + b[3]) / 2
    moved = {}
    for r in rows:
        k = 4 * int(round(len(r) / 8)) if len(r) >= 8 else None
        for rank, n in enumerate(r): moved[tuple(n['box'])] = k is not None and rank >= k
    nc = np.array([[cx(n['box']), cy(n['box'])] for n in notes]); out = []
    for y in symbols:
        b = tuple(y['box'])
        m = moved[b] if b in moved else moved[tuple(notes[int(np.argmin(np.abs(nc[:, 0] - cx(b)) + 2 * np.abs(nc[:, 1] - cy(b))))]['box'])]
        out.append({'cls': y['cls'], 'box': (b[0] + G, b[1] + dy, b[2] + G, b[3] + dy) if m else b})
    return out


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
                recs.append({'kind': 'two_col', 'pair': k, 'left': f1, 'right': f2, 'cat': cat, 'level': s, 'n_ref': sc['n_ref'],
                             'SER': sc['SER'], 'rows_true': n_rows_true, 'rows_found': len(rows), 'two_col': two})
        if (k + 1) % 10 == 0: print(f'  {k + 1}/{len(pairs)} pairs', file=sys.stderr, flush=True)
    for kk, (f, p) in enumerate([pg for pair in pairs for pg in pair]):  # negatives: one column with a gap in every line
        with baseline_rules():
            _, pitch, hd = layout(p['symbols']); truth = reference(p['symbols']); n_rows_true = len(A.assemble(clean_dets(p['symbols'])))
        for li, s in enumerate(LEVELS):
            for ci, cat in enumerate(CATS):
                r = np.random.default_rng([seed, kk, ci, li, 4])
                G = r.uniform(4, 8) * hd
                dy = {'aligned': 0.0, 'small': r.uniform(3, 7), 'large': r.uniform(0.25, 0.75) * pitch}[cat]
                with baseline_rules(): dets = distort(insert_gap(p['symbols'], G, dy), s, np.random.default_rng([seed, kk, li, 3]))
                rows, two = assemble_logged(dets)
                sc = score([n for row in rows for n in row], truth)
                recs.append({'kind': 'one_col_gap', 'pair': kk, 'left': f, 'right': '', 'cat': cat, 'level': s, 'n_ref': sc['n_ref'],
                             'SER': sc['SER'], 'rows_true': n_rows_true, 'rows_found': len(rows), 'two_col': two})
        if (kk + 1) % 20 == 0: print(f'  {kk + 1}/{2 * len(pairs)} negative pages', file=sys.stderr, flush=True)
    return recs


def summarise(recs):
    for kind, label in (('two_col', 'POSITIVES: two columns (want all taken as 2-col)'), ('one_col_gap', 'NEGATIVES: one column with a gap (want none taken as 2-col)')):
        print(f'\n{label}\n{"category":>8} {"s":>5} {"pages":>5} {"taken as 2-col":>14} {"SER mean":>9} {"median":>7} {"rows found/true":>16}')
        for cat in CATS:
            for s in LEVELS:
                R = [r for r in recs if r['kind'] == kind and r['cat'] == cat and r['level'] == s]
                if not R: continue
                print(f'{cat:>8} {s:5.2f} {len(R):5d} {sum(r["two_col"] for r in R):>6}/{len(R):<7} {100 * np.mean([r["SER"] for r in R]):8.2f}% '
                      f'{100 * np.median([r["SER"] for r in R]):6.2f}% {np.mean([r["rows_found"] / max(1, r["rows_true"]) for r in R]):16.2f}')
    pos = [r for r in recs if r['kind'] == 'two_col']; neg = [r for r in recs if r['kind'] == 'one_col_gap']
    print(f'\nTOTALS  lost 2-col (positives): {sum(not r["two_col"] for r in pos)}/{len(pos)}   false 2-col (negatives): {sum(r["two_col"] for r in neg)}/{len(neg)}'
          f'   SER mean positives {100 * np.mean([r["SER"] for r in pos]):.2f}%, negatives {100 * np.mean([r["SER"] for r in neg]):.2f}%')
    for cat in CATS:
        P = [r for r in pos if r['cat'] == cat]; N = [r for r in neg if r['cat'] == cat]
        print(f'        {cat:>8}: lost {sum(not r["two_col"] for r in P)}/{len(P)}, false {sum(r["two_col"] for r in N)}/{len(N)}')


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
