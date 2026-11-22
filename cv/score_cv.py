"""Final scoring of the writer cross-validation: PREREG_cv.md, AMENDMENT_CV-A1 to A4. Nothing under pipeline/ is changed.

  selftest   mechanics, on synthetic data (no photo read, no S3 weights loaded)
  read       S3-A reads W8-W13 only, S3-B reads W1-W7 only (R7 reader, CPU, conf 0.25, 8 threads, md5 of the weights checked); S2, S3-A and S3-B read the 86
             print renders (43 test songs, clean + degraded, rendered exactly as scripts/cache_final_detections.py). Caches are written once, never overwritten.
             Before anything is written, 2 print pages are re-read with the S1 reader and must be bit-equal to S1's cached detections (the renders are the same).
  score      ONE run into results/cv_final/ (refused if the folder exists), from the caches only: S1 from results/s1_all39.csv (recomputed from its cache and
             required to be equal), S2 from the committed cache/detections/cv_S2/, S3 (S3-A on W8-W13, S3-B on W1-W7), ChatGPT as a descriptive reference.

Photos: SER of the S1-rules assembly (K_TOL 0.35, FIT_N 0, HDIG_MID off, C off, COLUMN_MODE 'single') against the PDF reference (full for W1-W7, truncated to
notes_copied for W8-W13), the same scorer as scripts/cv_s1_all39.py. gain = SER(reference system) - SER(tested system), per photo; positive = tested is better.
stats_hw.compare: exact two-sided sign test on the non-tied photos + 95% bootstrap CI of the mean gain (10,000 resamples of photos, seed 1); significant only if
p < 0.05 AND the CI excludes 0. Writer-cluster CI as sensitivity. No correction for multiple comparisons; PRIMARY = S3 vs S1 on all 39 photos only.
"""
import argparse, collections, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in (f'{ROOT}/pipeline', f'{ROOT}/scripts', HERE): sys.path.insert(0, p)
import assemble as A
from assemble import assemble, to_text
from eval_sequence import reference, score, prf, EVAL_MARKS
from extract import extract_pdf
from vlm_eval import parse
from test_assemble_hw import baseline_rules
from new_writers_eval import check_frozen, RULES, ORIGINAL, clean_reply, dets_of, save_once
from stats_hw import compare, cluster_compare
from cv_s1_all39 import photos as all_photos, ref_of

DL = os.path.expanduser('~/Downloads')
S3_PT = {'A': f'{DL}/kepatihan_s3_weights/S3A_best.pt', 'B': f'{DL}/kepatihan_s3_weights/S3B_best.pt'}
S3_MD5 = {'A': '6dfcb77af19bb92eae9e9033b2efd031', 'B': '98f11203fd5275188d97a621b1419461'}   # cv/S3_WEIGHTS.md
DET = f'{ROOT}/cache/detections'
PHOTO_CACHE = {'S2': f'{DET}/cv_S2', 'S3A': f'{DET}/cv_S3A', 'S3B': f'{DET}/cv_S3B'}
PRINT_CACHE = {'S1': f'{DET}/print_R7', 'S2': f'{DET}/cv_S2_print', 'S3A': f'{DET}/cv_S3A_print', 'S3B': f'{DET}/cv_S3B_print'}
OUT = f'{ROOT}/results/cv_final'
S1_CSV = f'{ROOT}/results/s1_all39.csv'
CHATGPT_DIRS = {'old': f'{ROOT}/data/chatgpt_answers_clean', 'new': f'{ROOT}/data/new_writers/chatgpt_replies'}   # W1-W7 (clean) / W8-W13 (as copied)
STORED_CHATGPT = {'B': (27.89, 1.59), 'A': (4.42, 1.56)}   # mean / median SER of cache/dev_dryrun/score.txt (W1-W7) and cache/new_writers_score.txt (W8-W13)
SEEN_STATS = {F: f'{DL}/kepatihan_s3_data/fold{F}_cva3/pseudo_stats.csv' for F in 'AB'}   # photos that gave real tiles: copies > 0
LOWRES = ['W10P3', 'W12P1', 'W12P2', 'W12P3']
SYS = ['S1', 'S2', 'S3', 'ChatGPT']
SUBSETS = [('pooled (39)', None), ('fold A test W8-W13 (18)', 'A'), ('fold B test W1-W7 (21)', 'B')]   # fold = the fold whose model tests these photos
COMPARISONS = [('PRIMARY', 'S3', 'S1'), ('SECONDARY', 'S2', 'S1'), ('SECONDARY', 'S3', 'S2')]
PRINT_RULES = {**ORIGINAL, 'K_TOL': 0.35}                  # print check: A rules, 'auto' mode (new_writers_eval.print_report)


# ------------------------------------------------------------------ reading
def cv_reader(fold):
    """R7 reader with the S3 weights of `fold` (md5 checked), as R7Reader.read, unchanged otherwise."""
    from reader_r7 import R7Reader, set_deterministic, _load, MD5, OLD_W, THREADS
    class CVReader(R7Reader):
        def __init__(self, path, md5):
            set_deterministic(THREADS); self.old, self.new, self.conf = _load(OLD_W, MD5['old']), _load(path, md5), 0.25
            import torch; self.meta = {'reader': f'R7-S3{fold}', 'conf': 0.25, 'threads': torch.get_num_threads(), 'torch': torch.__version__, 'weights_md5': {'old': MD5['old'], 'new': md5}}
    r = CVReader(S3_PT[fold], S3_MD5[fold])
    if r.meta['threads'] != THREADS: sys.exit(f'torch threads {r.meta["threads"]}, expected {THREADS}')
    return r


def s2_reader():
    from reader_r7 import THREADS
    import make_pseudo_labels as M
    r = M.S2Reader()   # R7 reader with the S2 weights (md5 a909fc4c8226aa906633b39c1400089c checked)
    if r.meta['threads'] != THREADS: sys.exit(f'torch threads {r.meta["threads"]}, expected {THREADS}')
    return r


def print_renders():
    """The 86 renders exactly as scripts/cache_final_detections.py: dpi 200, rng seed 123, one degraded render per page in ground-truth order, the stream advanced
    for every page. Yields (file, page, cond, BGR image)."""
    import cv2
    from generate_dataset import render, geometric, photometric
    from cache_final_detections import PRINT_PDFS, GT
    G = json.load(open(GT)); rng = np.random.default_rng(123)
    for f, info in G.items():
        if not info['split'].startswith('test'): continue
        for p in info['pages']:
            clean = render(f'{PRINT_PDFS}/{f}', p['page'], 200)
            deg, _ = geometric(clean, [], rng, 1.0); deg = photometric(deg, rng, 1.0)
            for cond, im in (('clean', clean), ('degraded', deg)): yield f, p['page'], cond, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)


def pp_path(system, f, page, cond):
    from cache_final_detections import print_path
    return f'{PRINT_CACHE[system]}/{os.path.basename(print_path(f, page, cond))}'


def cmd_read(a):
    check_frozen()
    import cv2, hashlib
    for F in 'AB':
        got = hashlib.md5(open(S3_PT[F], 'rb').read()).hexdigest()
        if got != S3_MD5[F]: sys.exit(f'S3-{F} weights md5 {got}, expected {S3_MD5[F]}')
    if not os.path.isdir(PRINT_CACHE['S1']) or len(os.listdir(PRINT_CACHE['S1'])) != 86: sys.exit('S1 print cache missing')
    # 0. the renders are the ones S1's cache was made from: re-read 2 pages with the S1 reader, bit-equal
    from reader_r7 import R7Reader
    s1 = R7Reader(); chk = 0
    for f, page, cond, im in print_renders():
        cached = json.load(open(pp_path('S1', f, page, cond)))['dets']; now = json.loads(json.dumps(s1.read(im)['dets']))
        assert now == cached, f'the print render of {f} p{page} {cond} does not reproduce the S1 cache'
        chk += 1
        if chk == 2: break
    print('render check ok: 2 print pages re-read with the S1 reader are bit-equal to cache/detections/print_R7', flush=True); del s1
    ph = all_photos()
    for fold, which in (('A', 'S3A'), ('B', 'S3B')):                       # photos: S3-A on W8-W13 (fold_test A), S3-B on W1-W7 (fold_test B)
        todo = [r for r in ph if r['fold_test'] == fold and not os.path.exists(f'{PHOTO_CACHE[which]}/{r["ID"]}.json')]
        if not todo: print(f'{which}: all photos cached'); continue
        rd = cv_reader(fold)
        for n, r in enumerate(todo):
            img = cv2.imread(r['photo'])
            if img is None: sys.exit(f'cannot read photo {r["photo"]}')
            save_once(f'{PHOTO_CACHE[which]}/{r["ID"]}.json', {'photo': r['ID'], **rd.read(img)}); print(f'{which} {r["ID"]} read ({n + 1}/{len(todo)})', flush=True)
        del rd
    for which in ('S2', 'S3A', 'S3B'):                                       # print pages: 86 renders per system
        rd = s2_reader() if which == 'S2' else cv_reader(which[-1])
        n = 0
        for f, page, cond, im in print_renders():
            path = pp_path(which, f, page, cond); n += 1
            if os.path.exists(path): continue
            save_once(path, {'file': f, 'page': page, 'cond': cond, **rd.read(im)})
            if n % 10 == 0: print(f'{which} print {n}/86', flush=True)
        print(f'{which}: 86 print pages cached', flush=True); del rd


# ------------------------------------------------------------------ scoring
def rec(system, r, sc):
    return dict(ID=r['ID'], writer=r['writer'], fold_test=r['fold_test'], system=system, n_ref=sc['n_ref'], n_pred=sc['n_pred'], SER=100 * sc['SER'], octave_acc=sc['octave_acc'],
                exact_gatra=sc['exact_gatra'], **{f'{m}_{x}': sc['marks'][m][i] for m in EVAL_MARKS for i, x in enumerate(('tp', 'fp', 'fn'))})


def score_dets(dets, ref):
    for k, v in RULES['S1'].items(): setattr(A, k, v)
    return score(parse(to_text(assemble(dets)) + '\n'), ref)


def chatgpt_score(r, ref):
    d = CHATGPT_DIRS['old'] if r['writer'] <= 7 else CHATGPT_DIRS['new']
    return score(parse(clean_reply(open(f'{d}/{r["ID"]}.txt', encoding='utf-8', errors='replace').read())), ref)


def pooled_f1(d, m):
    t = [d[f'{m}_{x}'].sum() for x in ('tp', 'fp', 'fn')]; return prf(t)[2]


def sys_line(name, d):
    return (f'   {name:<8} n={len(d):2d}  SER mean {d.SER.mean():6.2f}  median {d.SER.median():6.2f} | octave wrong {100 - 100 * d.octave_acc.mean():5.1f}% | exact gatra {100 * d.exact_gatra.mean():5.1f}% | '
            'F1 gong/kenong/kempul ' + '/'.join(f'{pooled_f1(d, m):.2f}' for m in ('gong', 'kenong', 'kempul')))


def photo_tables():
    ph = all_photos(); rows = []
    s1 = pd.read_csv(S1_CSV).set_index('ID')
    for r in ph:
        ref = ref_of(r['file'], r['k'])
        sc1 = score_dets(dets_of(f'{ROOT}/cache/detections/cv_S1/{r["ID"]}.json'), ref); rows.append(rec('S1', r, sc1))
        for c in ('n_ref', 'n_pred', 'SER', 'exact_gatra'):                      # S1 recomputed with this code equals results/s1_all39.csv (the scorer is the same)
            assert np.isclose(rows[-1][c], s1.at[r['ID'], c], rtol=0, atol=1e-9), f'{r["ID"]} {c}: {rows[-1][c]} vs {s1.at[r["ID"], c]}'
        assert np.isclose(rows[-1]['octave_acc'], s1.at[r['ID'], 'octave_acc'], rtol=0, atol=1e-9, equal_nan=True)
        for m in ('gong', 'kenong', 'kempul'):
            for i, x in enumerate(('tp', 'fp', 'fn')): assert rows[-1][f'{m}_{x}'] == s1.at[r['ID'], f'{m}_{x}']
        rows.append(rec('S2', r, score_dets(dets_of(f'{PHOTO_CACHE["S2"]}/{r["ID"]}.json'), ref)))
        rows.append(rec('S3', r, score_dets(dets_of(f'{PHOTO_CACHE["S3" + r["fold_test"]]}/{r["ID"]}.json'), ref)))   # the model of the fold that did not train on this photo
        rows.append(rec('ChatGPT', r, chatgpt_score(r, ref)))
    return pd.DataFrame(rows)


def subset(d, fold): return d if fold is None else d[d.fold_test == fold]


def stats_tables(d):
    out = []
    S = lambda s, fold: subset(d[d.system == s], fold).set_index('ID')
    for label, t, ref_ in COMPARISONS:
        for sname, fold in SUBSETS:
            a, b = S(t, fold), S(ref_, fold); gain = (b.SER - a.SER).values; w = list(a.writer.values)
            c = compare(gain); cc = cluster_compare(gain, w)
            out.append(dict(label=label, tested=t, reference=ref_, subset=sname, **c, writer_ci_lo=cc['ci_lo'], writer_ci_hi=cc['ci_hi'], writers=cc['writers'],
                            per_writer_mean_gain=json.dumps({str(k): round(v, 2) for k, v in cc['per_writer'].items()})))
    return pd.DataFrame(out)


def cmp_line(r):
    verdict = 'SIGNIFICANT' if r.significant else 'not significant'
    return (f'   {r.label:<9} {r.tested} vs {r.reference} [{r.subset}]: gain {r.mean_gain:+.2f} pts (95% CI {r.ci_lo:+.2f} to {r.ci_hi:+.2f}); better {r.better} / worse {r.worse} / equal {r.equal}; '
            f'sign p = {r.sign_p:.3f}; {verdict}  [writer-cluster CI {r.writer_ci_lo:+.2f} to {r.writer_ci_hi:+.2f}, {r.writers} writers]')


# ------------------------------------------------------------------ print check
def print_tables(seen):
    import cv2
    from cache_final_detections import GT
    G = json.load(open(GT)); pages = [(f, p['page'], p['symbols']) for f, i in G.items() if i['split'].startswith('test') for p in i['pages']]
    for k, v in PRINT_RULES.items(): setattr(A, k, v)
    with baseline_rules(): refs = {(f, pg): reference(sy) for f, pg, sy in pages}
    for k, v in PRINT_RULES.items(): setattr(A, k, v)
    rows = []
    for system in ('S1', 'S2', 'S3A', 'S3B'):
        for f, pg, _ in pages:
            for cond in ('clean', 'degraded'):
                dets = dets_of(pp_path(system, f, pg, cond))
                sc = score([n for r in assemble(dets) for n in r], refs[(f, pg)])
                rows.append(dict(system=system, file=f, page=pg, cond=cond, SER=100 * sc['SER'], **{f'{m}_{x}': sc['marks'][m][i] for m in EVAL_MARKS for i, x in enumerate(('tp', 'fp', 'fn'))}))
    return pd.DataFrame(rows)


def print_subsets(seen):
    return {'all 43 songs': None, 'seen by S3-A (15)': ('seen', 'A'), 'unseen by S3-A (28)': ('unseen', 'A'), 'seen by S3-B (15)': ('seen', 'B'), 'unseen by S3-B (28)': ('unseen', 'B')}


def pick(d, spec, seen):
    if spec is None: return d
    kind, F = spec; return d[d.file.isin(seen[F])] if kind == 'seen' else d[~d.file.isin(seen[F])]


# ------------------------------------------------------------------ the scoring run
def cmd_score(a):
    check_frozen()
    if os.path.exists(OUT): sys.exit(f'{OUT} exists: scoring is run once; not overwriting.')
    ph = all_photos(); miss = [f'{PHOTO_CACHE["S2"]}/{r["ID"]}.json' for r in ph if not os.path.exists(f'{PHOTO_CACHE["S2"]}/{r["ID"]}.json')]
    miss += [f'{PHOTO_CACHE["S3" + r["fold_test"]]}/{r["ID"]}.json' for r in ph if not os.path.exists(f'{PHOTO_CACHE["S3" + r["fold_test"]]}/{r["ID"]}.json')]
    if miss: sys.exit(f'caches missing, run read first: {miss[:3]} ...')
    for s in ('S2', 'S3A', 'S3B'):
        if len(os.listdir(PRINT_CACHE[s])) != 86: sys.exit(f'{PRINT_CACHE[s]}: {len(os.listdir(PRINT_CACHE[s]))} files, 86 expected')
    os.makedirs(OUT); lines = []
    P = lambda s='': (print(s), lines.append(s))
    d = photo_tables(); d.to_csv(f'{OUT}/per_photo.csv', index=False)
    for F, (m_, md_) in STORED_CHATGPT.items():   # the ChatGPT scores reproduce the stored ones (same scorer, corrected mapping): F = fold whose model tests the photos
        c = d[(d.system == 'ChatGPT') & (d.fold_test == F)]
        assert (round(c.SER.mean(), 2), round(c.SER.median(), 2)) == (m_, md_), (F, c.SER.mean(), c.SER.median())
    P('================ CV FINAL: S1 / S2 / S3 on 39 handwritten photos, SER % (ChatGPT = descriptive reference, no test) ================')
    P('checks: S1 recomputed from its cache equals results/s1_all39.csv (all 39 photos); ChatGPT mean / median reproduce the stored 27.89 / 1.59 (W1-W7) and 4.42 / 1.56 (W8-W13)')
    for sname, fold in SUBSETS:
        P(f'\n-- {sname}')
        for s in SYS: P(sys_line(s if s != 'S3' else 'S3', subset(d[d.system == s], fold)))
    st = stats_tables(d); st.to_csv(f'{OUT}/comparisons.csv', index=False)
    P('\n================ COMPARISONS (gain = SER(reference) - SER(tested), points; positive = tested is better). Significant only if sign p < 0.05 AND the 95% CI excludes 0. ================')
    P('PRIMARY (the only decisive test): S3 vs S1, all 39 photos pooled. S2 vs S1 and S3 vs S2 are secondary (ablation); per-fold rows are secondary. No correction for multiple comparisons.')
    for r in st.itertuples(): P(cmp_line(r))
    # per writer
    pw = d.pivot_table(index='writer', columns='system', values='SER', aggfunc='mean')[SYS]; pw['gain S3 vs S1'] = pw.S1 - pw.S3; pw['gain S2 vs S1'] = pw.S1 - pw.S2; pw['gain S3 vs S2'] = pw.S2 - pw.S3
    pw.insert(0, 'photos', d[d.system == 'S1'].groupby('writer').size()); pw.to_csv(f'{OUT}/per_writer.csv')
    P('\n================ PER WRITER: mean SER % (3 photos each), and gains in points ================'); P(pw.round(2).to_string())
    # W10 and W12 (CV-A1 risk: faint ink / low resolution)
    wd = d[d.ID.str.match(r'^W(10|12)P')].pivot_table(index='ID', columns='system', values='SER')[SYS]; wd['low-res'] = [i in LOWRES for i in wd.index]
    wd['gain S3 vs S1'] = wd.S1 - wd.S3; wd['gain S2 vs S1'] = wd.S1 - wd.S2; wd.to_csv(f'{OUT}/w10_w12.csv')
    P('\n================ W10 AND W12 SEPARATELY (CV-A1 risk: faint ink / low resolution); low-res = W10P3, W12P1, W12P2, W12P3 ================'); P(wd.round(2).to_string())
    for name, ids in (('the 4 low-resolution photos', LOWRES), ('W10 (3 photos)', ['W10P1', 'W10P2', 'W10P3']), ('W12 (3 photos)', ['W12P1', 'W12P2', 'W12P3'])):
        g = wd.loc[ids]; P(f'   {name}: mean SER S1 {g.S1.mean():.2f}, S2 {g.S2.mean():.2f}, S3 {g.S3.mean():.2f}, ChatGPT {g.ChatGPT.mean():.2f} | mean gain S2 vs S1 {g["gain S2 vs S1"].mean():+.2f}, S3 vs S1 {g["gain S3 vs S1"].mean():+.2f}; '
                          f'photos S3 better / worse than S1: {int((g["gain S3 vs S1"] > 1e-9).sum())} / {int((g["gain S3 vs S1"] < -1e-9).sum())} (descriptive, not part of the rule)')
    # descriptive table
    rows = []
    for sname, fold in SUBSETS:
        for s in SYS:
            x = subset(d[d.system == s], fold)
            rows.append(dict(subset=sname, system=s, n=len(x), SER_mean=x.SER.mean(), SER_median=x.SER.median(), octave_wrong_pct=100 - 100 * x.octave_acc.mean(), exact_gatra_pct=100 * x.exact_gatra.mean(),
                             **{f'F1_{m}': pooled_f1(x, m) for m in EVAL_MARKS}))
    pd.DataFrame(rows).to_csv(f'{OUT}/systems_descriptive.csv', index=False)
    # print check
    seen = {}
    for F in 'AB':
        ps = pd.read_csv(SEEN_STATS[F]); seen[F] = {r['file'] for r in all_photos() if r['ID'] in set(ps[ps.copies > 0].ID)}
        assert len(seen[F]) == 15, (F, len(seen[F]))
    pr = print_tables(seen); pr.to_csv(f'{OUT}/print_pages.csv', index=False)
    P('\n================ PRINT CHECK (descriptive): 43 test songs, A rules in auto mode, per system; gain = SER(S1) - SER(system) per page ================')
    P('seen = the songs of the 15 photos whose pseudo-labelled tiles trained that S3 model (S1 and S2 are shown on the same subsets); the S3 models are not pooled')
    prow = []
    for sub_name, spec in print_subsets(seen).items():
        P(f'\n-- {sub_name}')
        for cond in ('clean', 'degraded'):
            base = pick(pr[(pr.system == 'S1') & (pr.cond == cond)], spec, seen).set_index(['file', 'page']).SER
            for s in ('S1', 'S2', 'S3A', 'S3B'):
                x = pick(pr[(pr.system == s) & (pr.cond == cond)], spec, seen); g = (base - x.set_index(['file', 'page']).SER).values
                rr = dict(subset=sub_name, cond=cond, system=s, pages=len(x), SER_mean=x.SER.mean(), SER_median=x.SER.median(), better=int((g > 1e-9).sum()), worse=int((g < -1e-9).sum()), equal=int((abs(g) <= 1e-9).sum()),
                          mean_gain=float(g.mean()), **{f'F1_{m}': pooled_f1(x, m) for m in EVAL_MARKS}); prow.append(rr)
                P(f'   {cond:<8} {s:<4} pages {rr["pages"]:2d}  SER mean {rr["SER_mean"]:5.2f} median {rr["SER_median"]:5.2f} | vs S1: better {rr["better"]} / worse {rr["worse"]} / equal {rr["equal"]}, mean gain {rr["mean_gain"]:+.2f} | '
                  f'F1 garis {rr["F1_garis"]:.3f}  gong {rr["F1_gong"]:.3f}  kenong {rr["F1_kenong"]:.3f}  kempul {rr["F1_kempul"]:.3f}  kethuk {rr["F1_kethuk"]:.3f}  gong_suwuk {rr["F1_gong_suwuk"]:.3f}')
    pd.DataFrame(prow).to_csv(f'{OUT}/print_summary.csv', index=False)
    json.dump({'seen_songs_S3A': sorted(seen['A']), 'seen_songs_S3B': sorted(seen['B'])}, open(f'{OUT}/seen_songs.json', 'w'), indent=1)
    open(f'{OUT}/report.txt', 'w').write('\n'.join(lines) + '\n')
    print(f'\nresults written to {OUT}')


# ------------------------------------------------------------------ selftest
def selftest():
    ok = True
    def check(name, cond):
        nonlocal ok; ok &= bool(cond); print(f'  {"ok  " if cond else "FAIL"} {name}', flush=True)
    g = np.array([5.0, 3.0, 4.0, 6.0, 2.0, 7.0, 1.0, 8.0, 4.0, 5.0])
    c = compare(g); check(f'ten photos all better (+1 to +8): sign p {c["sign_p"]:.4f} < 0.05 and CI {c["ci_lo"]:.2f}..{c["ci_hi"]:.2f} excludes 0 -> significant', c['better'] == 10 and c['significant'])
    g2 = np.array([30.0, -20.0, 25.0, -25.0, 10.0, -12.0, 5.0, -3.0]); c2 = compare(g2)
    check(f'mixed gains: p {c2["sign_p"]:.2f} >= 0.05 and the CI contains 0 -> not significant', not c2['significant'] and c2['ci_lo'] < 0 < c2['ci_hi'])
    g3 = np.array([0.5, 0.2, 0.9, 0.1, 0.6, 0.3, 0.4]); c3 = compare(np.concatenate([g3, -np.array([0.0] * 0)])); check('sign convention: positive gain = tested better', c3['mean_gain'] > 0 and c3['better'] == 7)
    # the S1 rule is applied through the same function as cv_s1_all39: a perfect transcription scores 0 (also through ChatGPT-style text)
    import make_pseudo_labels as M
    ref = M.ref_of_spec(M.BASE); dets = M.mk_dets(M.BASE); sc = score_dets(dets, ref); check('score_dets: a perfect synthetic page scores SER 0 and exact gatra 1', sc['SER'] == 0 and sc['exact_gatra'] == 1.0)
    rows = [[{'note': n['note'], 'octave': n['octave'], 'marks': []} for n in ref[i:i + 8]] for i in range(0, 24, 8)]
    check('chatgpt-style text (clean_reply + parse) of a perfect transcription scores SER 0', score(parse(clean_reply(to_text(rows) + '\\\n')), ref)['SER'] == 0)
    d = pd.DataFrame({'gong_tp': [3, 1], 'gong_fp': [1, 1], 'gong_fn': [0, 2]}); check('pooled F1 uses pooled counts (tp 4, fp 2, fn 2 -> 0.667)', abs(pooled_f1(d, 'gong') - 8 / 12) < 1e-9)
    pr = pd.DataFrame({'file': ['a', 'b', 'c', 'd'], 'SER': [1.0, 2, 3, 4]}); seen = {'A': {'a', 'b'}}
    check('seen / unseen split: 2 seen, 2 unseen, disjoint and complete', set(pick(pr, ('seen', 'A'), seen).file) == {'a', 'b'} and set(pick(pr, ('unseen', 'A'), seen).file) == {'c', 'd'} and len(pick(pr, None, seen)) == 4)
    check('cache names: print caches of S2 / S3-A / S3-B use the S1 names in their own folders', pp_path('S3A', 'X.pdf', 0, 'clean').endswith('cv_S3A_print/X__p0__clean.json') and pp_path('S1', 'X.pdf', 0, 'clean').endswith('print_R7/X__p0__clean.json'))
    check('fold of a photo: W8-W13 are tested by S3-A (fold_test A), W1-W7 by S3-B (fold_test B)', {r['ID']: r['fold_test'] for r in all_photos()}['W8P1'] == 'A' and {r['ID']: r['fold_test'] for r in all_photos()}['W1P1'] == 'B')
    check('the subsets are the 39 / 18 / 21 photos of the pre-registration', [len(subset(pd.DataFrame({'fold_test': [r['fold_test'] for r in all_photos()]}), f)) for _, f in SUBSETS] == [39, 18, 21])
    check('check_frozen passes (nothing under pipeline/ changed)', (check_frozen() or True))
    print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    for n in ('selftest', 'read', 'score'): sub.add_parser(n)
    a = ap.parse_args(); {'selftest': lambda _: selftest(), 'read': cmd_read, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
