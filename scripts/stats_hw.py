"""Paired statistics for the photo evaluations, identical to scripts/final_eval_assembly.py (compare / sign_p), plus a
writer-level bootstrap used as the sensitivity check of the new-writers pre-registration.

gain = SER(reference system) - SER(tested system), in points, per photo; positive = the tested system is better.
compare(): better / worse / equal photos (ties are photos with |gain| <= 1e-9), exact two-sided sign test on the
non-tied photos, 95% bootstrap interval of the MEAN gain (10,000 resamples of photos, seed 1, percentile method).
significant = p < 0.05 AND the interval excludes 0.
cluster_compare(): the same interval with WRITERS as the resampling unit (photos of one writer are not independent),
and the mean gain per writer. Reported as a sensitivity check; it is not part of the significance rule.
"""
import math
import numpy as np


def sign_p(better, worse):
    n = better + worse
    if n == 0: return 1.0
    k = min(better, worse); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(gain):
    g = np.asarray(gain, float); b, w = int((g > 1e-9).sum()), int((g < -1e-9).sum())
    boot = np.random.default_rng(1).integers(0, len(g), (10000, len(g)))
    lo, hi = np.percentile(g[boot].mean(1), [2.5, 97.5]); p = sign_p(b, w)
    return {'n': len(g), 'better': b, 'worse': w, 'equal': len(g) - b - w, 'mean_gain': float(g.mean()), 'sign_p': p,
            'ci_lo': float(lo), 'ci_hi': float(hi), 'significant': bool(p < 0.05 and (lo > 0 or hi < 0))}


def cluster_compare(gain, writers):
    """Interval of the mean gain resampling writers (all photos of a drawn writer come along); mean gain per writer."""
    g = np.asarray(gain, float); ws = sorted(set(writers)); w = np.asarray(writers)
    sums = np.array([g[w == x].sum() for x in ws]); cnt = np.array([(w == x).sum() for x in ws], float)
    idx = np.random.default_rng(1).integers(0, len(ws), (10000, len(ws)))
    means = sums[idx].sum(1) / cnt[idx].sum(1); lo, hi = np.percentile(means, [2.5, 97.5])
    return {'writers': len(ws), 'ci_lo': float(lo), 'ci_hi': float(hi), 'per_writer': {x: float(g[w == x].mean()) for x in ws}}
