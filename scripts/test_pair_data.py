"""Tests for pipeline/pair_data.py (S2 pair-data generator). Development data only (TRAIN pages); nothing from the new writers.

 1. distort_ids reproduces test_assemble_hw.distort exactly (class and box of every detection) for the same seed, ordinary
    and wide-gap pages, all strengths.
 2. pair_features cannot see provenance: features are identical when the detections carry the true source index, a
    shuffled one, poisoned row / rank keys, or nothing (amendment S2-A2).
 3. features are finite, have the declared width, and do not change between two calls.
 4. labels: at strength 0 every true successor link is a candidate and the positive count is n_notes - n_rows; at strength 1
    (missing notes, extras, drift, tilt) the candidate window still covers at least 97% of the true links.
Exit status 0 only if all pass.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import assemble as A
from assemble import MARK_CLASSES
import pair_data as P
import test_assemble_hw as T
import test_assemble_cols_hw as C

GT = os.path.expanduser('~/Downloads/kepatihan_finetune_files/ground_truth.json')


def eligible(gt, n):
    snap = json.load(open(f'{ROOT}/cache/snapshots/baseline.json')); out = []
    for f, info in sorted(gt.items()):
        if info['split'] != 'train': continue
        for p in info['pages']:
            s = snap.get(f"{f}|{p['page']}")
            if s and s['ok'] and not s['two_col'] and sum(y['cls'] not in MARK_CLASSES for y in p['symbols']) >= 8: out.append((f, p))
    return out[::max(1, len(out) // n)][:n]


def main():
    ok = True
    def check(name, cond, extra=''):
        nonlocal ok; ok &= bool(cond); print(f'  {"ok  " if cond else "FAIL"} {name} {extra}', flush=True)
    gt = json.load(open(GT)); pages = eligible(gt, 12)
    print(f'{len(pages)} TRAIN pages (baseline-exact, single column)')
    # 1. equivalence with the frozen bench distortion
    same = tot = 0
    for k, (f, p) in enumerate(pages):
        syms = p['symbols']
        with T.baseline_rules():
            _, pitch, hd = C.layout(syms)
            for li, s in enumerate(T.LEVELS):
                for gap in (False, True):
                    sy = C.insert_gap(syms, 6.0 * hd, 0.4 * pitch) if gap else syms
                    a = T.distort(sy, s, np.random.default_rng([7, k, li])); b = P.distort_ids(sy, s, np.random.default_rng([7, k, li])); tot += 1
                    same += len(a) == len(b) and all(x['cls'] == y['cls'] and x['box'] == y['box'] for x, y in zip(a, b))
    check('distort_ids equals the frozen bench distort for the same seed (ordinary and wide-gap, 5 strengths)', same == tot, f'({same}/{tot} pages)')
    # 2. provenance cannot influence the features
    rng = np.random.default_rng(3); leak_ok = True; nfeat = 0
    for k, (f, p) in enumerate(pages):
        with T.baseline_rules(): dets = P.distort_ids(p['symbols'], 0.75, np.random.default_rng([8, k]))
        strip = [{'cls': d['cls'], 'box': d['box']} for d in dets]
        shuf = [{**d, 'src': int(rng.integers(0, 999)), 'row': int(rng.integers(0, 9)), 'rank': int(rng.integers(0, 20)), 'conf': float(rng.random())} for d in dets]
        p0, X0 = P.pair_features(strip); p1, X1 = P.pair_features(dets); p2, X2 = P.pair_features(shuf); nfeat += len(p0)
        leak_ok &= p0 == p1 == p2 and np.array_equal(X0, X1) and np.array_equal(X0, X2)
    check('features are identical with no provenance, the true source index, or shuffled / poisoned row, rank, conf keys', leak_ok, f'({nfeat} candidate links)')
    # 3. shape, finiteness, repeatability
    pr, X = P.pair_features(strip); pr2, X2 = P.pair_features(strip)
    check('feature matrix has the declared width and only finite values', X.shape[1] == P.NF == len(P.FEATURES) and np.isfinite(X).all(), f'({X.shape})')
    check('two calls give identical output', pr == pr2 and np.array_equal(X, X2))
    # 4. labels and window coverage
    cov = {0.0: [0, 0], 1.0: [0, 0]}; cnt_ok = True
    for k, (f, p) in enumerate(pages):
        row_of, rank_of = P.true_rows(p['symbols'])
        for s in (0.0, 1.0):
            with T.baseline_rules(): dets = P.distort_ids(p['symbols'], s, np.random.default_rng([9, k, int(s)]))
            pairs, X = P.pair_features(dets); y, n_true, n_found = P.link_labels(dets, pairs, row_of, rank_of)
            cov[s][0] += n_found; cov[s][1] += n_true
            if s == 0.0: cnt_ok &= (n_true == len(row_of) - len(set(row_of.values())) and n_found == n_true)
    check('strength 0: positives = notes - rows and every true link is a candidate', cnt_ok)
    for s, (found, tot_) in cov.items(): check(f'strength {s}: candidate window covers >= 97% of the true links', found / tot_ >= 0.97, f'({100 * found / tot_:.2f}%)')
    # 5. training and prediction see the same representation (amendment S2-A3): the boxes assemble_column receives from assemble()
    #    equal what make_pair_data feeds to pair_features (distorted page, then estimate_skew + _rotate)
    import make_pair_data as M
    same = True; seen = {}
    real = A.assemble_column
    def capture(d): seen['dets'] = d; return real(d)
    for k, (f, p) in enumerate(pages[:6]):
        with T.baseline_rules(): dets = P.distort_ids(p['symbols'], 0.75, np.random.default_rng([11, k]))
        plain = [{'cls': q['cls'], 'box': q['box']} for q in dets]; mine = A._rotate(dets, A.estimate_skew(plain))
        A.assemble_column = capture; A.COLUMN_MODE = 'single'
        try: A.assemble(plain)
        finally: A.assemble_column = real; A.COLUMN_MODE = 'auto'
        same &= len(seen['dets']) == len(mine) and all(a['cls'] == b['cls'] and np.allclose(a['box'], b['box']) for a, b in zip(seen['dets'], mine))
    check('the page the linker sees at prediction time equals the page it was trained on (deskewed), 6 pages', same)
    print('RESULT:', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
