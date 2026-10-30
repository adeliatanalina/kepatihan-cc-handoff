"""FINAL evaluation of this assembly round on the cached detections (scripts/cache_final_detections.py). Run ONCE.
Protocol fixed and committed BEFORE the detections were cached and before any variant was scored.

This is the final evaluation of this assembly round. Any later assembly change is evaluated on NEW writers, not on
these 21 photos again. Switch C was not adopted on synthetic data and is not part of this run.

Variants (all on exactly the same cached boxes; constants of assemble.py):
  base_auto    K_TOL=0    FIT_N=0  COLUMN_MODE='auto'     the original rules
  A_auto       K_TOL=0.35 FIT_N=0  COLUMN_MODE='auto'     A, the current default
  AB_auto      K_TOL=0.35 FIT_N=4  COLUMN_MODE='auto'     ABLATION, not adopted (B was rejected on val)
  base_single  K_TOL=0    FIT_N=0  COLUMN_MODE='single'  SECONDARY
  A_single     K_TOL=0.35 FIT_N=0  COLUMN_MODE='single'  SECONDARY
Comparisons on the handwriting photos (per-photo SER, the same scorer as before: hw_eval.score_folder with the corrected
photo list):
  PRIMARY (pre-registered): A_auto against base_auto.
  SECONDARY, labelled: A_single against base_single. 'single' is justified by the 21 source PDFs being single-column
      (known from the training-side data, not from the photos); 'auto' stays the honest default.
  ABLATION, labelled not adopted: AB_auto against A_auto (and against base_auto).
Subsets: all 21 photos, and writers 5 and 7 (6 photos) as the clean subset (writers 4 and 6 were looked at earlier).
Per comparison: SER mean and median of each variant; gain = SER(reference variant) - SER(tested variant), in points,
per photo (positive = the tested variant is better); photos better / worse / equal; exact two-sided sign test on the
photos with a nonzero gain; 95% bootstrap interval of the MEAN gain (10,000 resamples of photos, seed 1, percentile
method). A comparison is called significant only if p < 0.05 AND the interval excludes 0; otherwise it is reported as
not significant, whichever way the numbers go.
Print: the 43 printed test pages, clean and degraded, on the cached R7 boxes: mean / median SER per variant and
condition, and for each of A_auto, AB_auto, A_single against its reference variant the number of pages worse / better /
equal and the mean change. Reported as it is; the standing expectation (README) is that printed SER does not get worse.
Outputs go to cache/final_eval/ (refused if it already exists: this is run once).

Usage: .venv/bin/python scripts/final_eval_assembly.py
"""
import csv, json, math, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline')); sys.path.insert(0, HERE)
import assemble as A
from assemble import assemble, to_text
from eval_sequence import reference, score
from hw_eval import score_folder
from test_assemble_hw import baseline_rules
from cache_final_detections import photo_path, print_path, LIST, GT

DL = os.path.expanduser('~/Downloads'); HW_PDFS = f'{DL}/kepatihan_handoff/data/pdfs'
OUT = f'{ROOT}/cache/final_eval'
DEFAULTS = dict(K_TOL=0.0, FIT_N=0, HDIG_MID=False, C_TOL=0.0, COLUMN_MODE='auto')
VARIANTS = {'base_auto': {}, 'A_auto': dict(K_TOL=0.35), 'AB_auto': dict(K_TOL=0.35, FIT_N=4),
            'base_single': dict(COLUMN_MODE='single'), 'A_single': dict(K_TOL=0.35, COLUMN_MODE='single')}
# (label, tested variant, reference variant)
COMPARISONS = [('PRIMARY', 'A_auto', 'base_auto'), ('SECONDARY (single mode)', 'A_single', 'base_single'),
               ('ABLATION, not adopted', 'AB_auto', 'A_auto'), ('ABLATION, not adopted', 'AB_auto', 'base_auto')]


def set_variant(name):
    for k, v in {**DEFAULTS, **VARIANTS[name]}.items(): setattr(A, k, v)


def dets_of(path):
    d = json.load(open(path))['dets']
    return [{**x, 'box': tuple(x['box'])} for x in d]


def sign_p(better, worse):
    n = better + worse
    if n == 0: return 1.0
    k = min(better, worse); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(gain):
    """gain: array of per-item gains (points). Returns the summary used in the tables."""
    g = np.asarray(gain, float); b, w = int((g > 1e-9).sum()), int((g < -1e-9).sum())
    boot = np.random.default_rng(1).integers(0, len(g), (10000, len(g)))
    lo, hi = np.percentile(g[boot].mean(1), [2.5, 97.5]); p = sign_p(b, w)
    return {'n': len(g), 'better': b, 'worse': w, 'equal': len(g) - b - w, 'mean_gain': float(g.mean()), 'sign_p': p,
            'ci_lo': float(lo), 'ci_hi': float(hi), 'significant': bool(p < 0.05 and (lo > 0 or hi < 0))}


def main():
    if os.path.exists(OUT): sys.exit(f'{OUT} exists: the final evaluation is run once; not overwriting.')
    L = pd.read_csv(LIST); ids = list(L.ID); G = json.load(open(GT))
    missing = [i for i in ids if not os.path.exists(photo_path(i))]
    test_pages = [(f, p) for f, info in G.items() if info['split'].startswith('test') for p in info['pages']]
    missing += [print_path(f, p['page'], c) for f, p in test_pages for c in ('clean', 'degraded') if not os.path.exists(print_path(f, p['page'], c))]
    if missing: sys.exit(f'caches missing: {missing[:5]} ...')
    os.makedirs(OUT)
    # ---------------------------------------------------------------- handwriting
    photo = {i: dets_of(photo_path(i)) for i in ids}; per = []
    for v in VARIANTS:
        set_variant(v); d = f'{OUT}/txt_{v}'; os.makedirs(d)
        for i in ids: open(f'{d}/{i}.txt', 'w').write(to_text(assemble(photo[i])) + '\n')
        df, _ = score_folder(d, LIST, HW_PDFS); df['variant'] = v; per.append(df)
    per = pd.concat(per); per['SER'] *= 100; per.to_csv(f'{OUT}/per_photo.csv', index=False)
    subsets = {'all 21': ids, 'writers 5+7': [i for i in ids if int(i[1]) in (5, 7)]}
    S = lambda v, sub: per[(per.variant == v) & per.ID.isin(subsets[sub])].set_index('ID').SER
    rows = []
    print('\n================ HANDWRITING: 21 photos, SER % (mean / median) ================')
    for sub in subsets:
        print(f'\n-- subset: {sub} ({len(subsets[sub])} photos)')
        for v in VARIANTS: print(f'   {v:>12}: mean {S(v, sub).mean():6.2f}  median {S(v, sub).median():6.2f}')
        for label, t, r in COMPARISONS:
            c = compare((S(r, sub) - S(t, sub)).values); rows.append({'subset': sub, 'label': label, 'tested': t, 'reference': r, **c})
            print(f'   {label}: {t} vs {r}: gain {c["mean_gain"]:+.2f} pts (95% CI {c["ci_lo"]:+.2f} to {c["ci_hi"]:+.2f}); '
                  f'better {c["better"]} / worse {c["worse"]} / equal {c["equal"]}; sign p = {c["sign_p"]:.3f}; ' + ('SIGNIFICANT' if c['significant'] else 'not significant'))
    pd.DataFrame(rows).to_csv(f'{OUT}/handwriting_comparisons.csv', index=False)
    # ---------------------------------------------------------------- print
    recs = []
    with baseline_rules(): refs = {(f, p['page']): reference(p['symbols']) for f, p in test_pages}
    for v in VARIANTS:
        set_variant(v)
        for f, p in test_pages:
            for cond in ('clean', 'degraded'):
                pred = [n for r in assemble(dets_of(print_path(f, p['page'], cond))) for n in r]
                recs.append({'variant': v, 'file': f, 'page': p['page'], 'cond': cond, 'SER': 100 * score(pred, refs[(f, p['page'])])['SER']})
    pr = pd.DataFrame(recs); pr.to_csv(f'{OUT}/print_pages.csv', index=False)
    print('\n================ PRINT: 43 test pages, SER % ================')
    for v in VARIANTS:
        print(f'   {v:>12}: ' + ' | '.join(f'{c}: mean {pr[(pr.variant == v) & (pr.cond == c)].SER.mean():5.2f} median {pr[(pr.variant == v) & (pr.cond == c)].SER.median():5.2f}' for c in ('clean', 'degraded')))
    prow = []
    for label, t, r in COMPARISONS:
        for c in ('clean', 'degraded'):
            a = pr[(pr.variant == t) & (pr.cond == c)].set_index(['file', 'page']).SER; b = pr[(pr.variant == r) & (pr.cond == c)].set_index(['file', 'page']).SER
            g = (b - a).values; prow.append({'label': label, 'tested': t, 'reference': r, 'cond': c, 'better': int((g > 1e-9).sum()), 'worse': int((g < -1e-9).sum()),
                                             'equal': int((abs(g) <= 1e-9).sum()), 'mean_gain': float(g.mean())})
            print(f'   {label}: {t} vs {r} [{c}]: better {prow[-1]["better"]} / worse {prow[-1]["worse"]} / equal {prow[-1]["equal"]}, mean gain {g.mean():+.2f} pts')
    pd.DataFrame(prow).to_csv(f'{OUT}/print_comparisons.csv', index=False)


if __name__ == '__main__':
    main()
