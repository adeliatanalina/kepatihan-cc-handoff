"""Per-page snapshot of assemble() on ground-truth boxes, so a change to assemble.py can be checked page by page.

For every ground-truth page it records: ok (rebuilt exactly like the PDF text order, same test as test_assemble.py),
two_col (did _assemble_cols accept a column split?), n_rows, n_ref, n_diff.
  snapshot_assemble.py GT.json OUT.json [--split train|val|test]          write a snapshot
  snapshot_assemble.py GT.json OUT.json --compare BASE.json               also list pages that got worse / better

assemble_logged(dets) is shared with test_assemble_hw.py. It finds the column decision without editing assemble.py:
_assemble_cols accepts a split when the smallest _aligned_fraction over its candidate gutters is < 0.3, so the wrapper
records every _aligned_fraction value. If that rule in assemble.py changes, change it here too.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble as A
from assemble import MARK_CLASSES, split_note

COL_ACCEPT = 0.3  # same constant as in assemble._assemble_cols


def assemble_logged(dets):
    """(rows, two_col): assemble(dets) plus whether the two-column split was taken."""
    seen, orig = [], A._aligned_fraction
    def logged(*a, **k):
        f = orig(*a, **k); seen.append(f); return f
    A._aligned_fraction = logged
    try: rows = A.assemble(dets)
    finally: A._aligned_fraction = orig
    return rows, bool(seen and min(seen) < COL_ACCEPT)


def text_order_reference(syms):
    """Same reference as test_assemble.py: marks follow their note, kethuk precedes it."""
    ref, pending = [], []
    for s in syms:
        if s['cls'] == 'kethuk': pending.append('kethuk'); continue
        if s['cls'] in MARK_CLASSES:
            if ref and s['cls'] not in ref[-1][2]: ref[-1][2].append(s['cls'])
            continue
        n, o = split_note(s['cls']); ref.append([n, o, pending]); pending = []
    return ref


def snapshot(gt, split=None):
    out = {}
    for f, info in gt.items():
        if split and not info['split'].startswith(split): continue
        for p in info['pages']:
            syms = p['symbols']
            rows, two = assemble_logged([{'cls': s['cls'], 'box': s['box']} for s in syms])
            norm = lambda L: [(a, b, tuple(sorted(c))) for a, b, c in L]
            ref = norm(text_order_reference(syms)); hyp = norm([[n['note'], n['octave'], n['marks']] for r in rows for n in r])
            out[f"{f}|{p['page']}"] = {'ok': ref == hyp, 'two_col': two, 'n_rows': len(rows), 'n_ref': len(ref),
                                      'n_diff': sum(x != y for x, y in zip(ref, hyp)) + abs(len(ref) - len(hyp))}
    return out


def compare(new, base):
    keys = [k for k in base if k in new]
    worse = [k for k in keys if base[k]['ok'] and not new[k]['ok']]
    better = [k for k in keys if not base[k]['ok'] and new[k]['ok']]
    cols = [k for k in keys if base[k]['two_col'] != new[k]['two_col']]
    rows = [k for k in keys if base[k]['n_rows'] != new[k]['n_rows']]
    print(f'compared {len(keys)} pages: exact {sum(base[k]["ok"] for k in keys)} -> {sum(new[k]["ok"] for k in keys)}')
    print(f'  newly FAILING: {len(worse)} {worse[:10]}'); print(f'  newly passing: {len(better)} {better[:10]}')
    print(f'  column decision changed: {len(cols)} {cols[:10]}'); print(f'  row count changed: {len(rows)} {rows[:10]}')
    return worse, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt'); ap.add_argument('out'); ap.add_argument('--split', default=None)
    ap.add_argument('--compare', default=None)
    a = ap.parse_args()
    snap = snapshot(json.load(open(a.gt)), a.split)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(snap, open(a.out, 'w'), indent=0)
    print(f'{sum(v["ok"] for v in snap.values())}/{len(snap)} pages reassembled exactly; '
          f'{sum(v["two_col"] for v in snap.values())} pages taken as two columns -> {a.out}')
    if a.compare:
        worse, cols = compare(snap, json.load(open(a.compare)))
        if worse or cols: sys.exit(1)


if __name__ == '__main__':
    main()
