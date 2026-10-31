"""Grid for the S2 switch ASSEMBLER = 'learned' (frozen rule: NOTES_row_assembly.md, "S2 ... selection rule" + amendments S2-A1, S2-A2, S2-A3).

Cells: tau {0.3, 0.5, 0.7} x ROW_ORDER {median, leftmost} x LAMBDA {0, 1.0} = 12, model linker_v1 (trained once on TRAIN pairs).
Reference = S1: ASSEMBLER 'rules' (A on: K_TOL 0.35), ROW_ORDER 'median'. Diagnostic ablation (reported, not a candidate): the rules
assembler with ROW_ORDER 'leftmost'. Every cell is run on:
  L1, GAP   the val benches of grid_c_hw.py (VAL songs; L1 stride 1, GAP from the val pairs), seed 1, 'single' mode, geometry only
  PHOTO21   the 21 old photos on the cached R7 boxes (cache/detections/photos_R7), 'single' mode, text route as score_folder
  PRINT     the 43 test pages on the cached R7 boxes (print_R7), clean + degraded, 'auto' mode
  SNAPSHOT  the 377 ground-truth pages (snapshot_assemble), 'auto' mode, against cache/snapshots/A_ktol035.json
Safety (per cell; all must hold): PRINT mean SER not higher than the reference (clean and degraded, compared at 0.01); SNAPSHOT exact count
not lower than the reference's and 0 newly failing pages; L1 and GAP mean SER not more than 0.3 points above the reference at any of the five
strengths (GAP pooled over the offsets); PHOTO21 mean SER not higher than the reference and no photo worse by more than 5 points.
Selection: among the cells that pass safety, the largest bench gain (mean over {L1, GAP} of reference SER - SER, each averaged over s = 0.75 and
1.0); scores within 0.3 points of the best go to the simpler cell (LAMBDA 0, then ROW_ORDER median, then tau 0.5).
Adoption: the selected cell's bench gain >= 1.0 point AND its PHOTO21 mean SER >= 1.0 point below the reference. Otherwise S2 = S1 for this switch.

Usage: .venv/bin/python scripts/grid_s2_hw.py [--out cache/bench/gridS2]
"""
import argparse, csv, itertools, json, multiprocessing as mp, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline')); sys.path.insert(0, HERE)
import assemble as A
from assemble import assemble, to_text, MARK_CLASSES
from eval_sequence import reference, score
from extract import extract_pdf
from vlm_eval import parse
import grid_assemble_hw as G
import grid_c_hw as GC
import snapshot_assemble as S
from test_assemble_hw import baseline_rules, LEVELS
from cache_final_detections import print_path

DL = os.path.expanduser('~/Downloads'); GT = f'{DL}/kepatihan_finetune_files/ground_truth.json'; HW_PDFS = f'{DL}/kepatihan_handoff/data/pdfs'
PHOTO, PRINT = [], []  # (id, dets, ref) / (key, cond, dets, ref)
GT_DATA = {}
CELLS = [('learned', t, o, l) for t in (0.3, 0.5, 0.7) for o in ('median', 'leftmost') for l in (0.0, 1.0)]
REFS = [('rules', 0.5, 'median', 0.0), ('rules', 0.5, 'leftmost', 0.0)]


def dets_of(path): return [{**d, 'box': tuple(d['box'])} for d in json.load(open(path))['dets']]


def build_other(gt):
    import csv as _csv
    with baseline_rules():
        for r in _csv.DictReader(open(f'{ROOT}/data/daftar_tulisan_CORRECTED.csv')):
            PHOTO.append((r['ID'], dets_of(f'{ROOT}/cache/detections/photos_R7/{r["ID"]}.json'), reference(extract_pdf(os.path.join(HW_PDFS, r['file']))[0][0]['symbols'])))
        for f, info in gt.items():
            if not info['split'].startswith('test'): continue
            for p in info['pages']:
                ref = reference(p['symbols'])
                for cond in ('clean', 'degraded'): PRINT.append((f'{f}|{p["page"]}', cond, dets_of(print_path(f, p['page'], cond)), ref))


def run_cell(cell):
    mode, tau, order, lam = cell
    A.ASSEMBLER, A.LINK_TAU, A.ROW_ORDER, A.LINK_LAMBDA = mode, tau, order, lam
    A.K_TOL, A.FIT_N, A.HDIG_MID, A.C_TOL = 0.35, 0, False, 0.0
    res = {'cell': cell}; A.COLUMN_MODE = 'single'
    by = {s: [] for s in LEVELS}
    for f, pg, s, dets, ref, n_true, two_c in G.CASES: by[s].append(score([n for r in assemble(dets) for n in r], ref)['SER'])
    res['L1'] = {s: float(np.mean(v)) for s, v in by.items()}
    by = {s: [] for s in LEVELS}
    for kk, cat, s, dets, truth, n_true in GC.GAP: by[s].append(score([n for r in assemble(dets) for n in r], truth)['SER'])
    res['GAP'] = {s: float(np.mean(v)) for s, v in by.items()}
    res['PHOTO'] = {i: 100 * score(parse(to_text(assemble(dets)) + '\n'), ref)['SER'] for i, dets, ref in PHOTO}
    A.COLUMN_MODE = 'auto'
    pr = {'clean': [], 'degraded': []}
    for key, cond, dets, ref in PRINT: pr[cond].append(100 * score([n for r in assemble(dets) for n in r], ref)['SER'])
    res['PRINT'] = {c: float(np.mean(v)) for c, v in pr.items()}
    snap = S.snapshot(GT_DATA); base = json.load(open(f'{ROOT}/cache/snapshots/A_ktol035.json'))
    res['SNAP'] = {'exact': sum(v['ok'] for v in snap.values()), 'newly_failing': sum(1 for k in base if base[k]['ok'] and not snap[k]['ok'])}
    A.ASSEMBLER, A.ROW_ORDER, A.LINK_LAMBDA, A.COLUMN_MODE = 'rules', 'median', 0.0, 'auto'
    return res


def bench_gain(ref, x):
    g = lambda r: np.mean([np.mean([r[d][0.75], r[d][1.0]]) for d in ('L1', 'GAP')])
    return 100 * (g(ref) - g(x))


def verdict(ref, x):
    bad = []
    if round(x['PRINT']['clean'], 2) > round(ref['PRINT']['clean'], 2) or round(x['PRINT']['degraded'], 2) > round(ref['PRINT']['degraded'], 2): bad.append('print SER up')
    if x['SNAP']['exact'] < ref['SNAP']['exact'] or x['SNAP']['newly_failing'] > 0: bad.append('snapshot')
    for d in ('L1', 'GAP'):
        if any(100 * (x[d][s] - ref[d][s]) > 0.3 + 1e-9 for s in LEVELS): bad.append(f'{d} > 0.3 pts above the reference at a strength')
    if np.mean(list(x['PHOTO'].values())) > np.mean(list(ref['PHOTO'].values())) + 1e-9: bad.append('21 photos mean up')
    if max(x['PHOTO'][i] - ref['PHOTO'][i] for i in ref['PHOTO']) > 5: bad.append('a photo worse by > 5 points')
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=f'{ROOT}/cache/bench/gridS2'); a = ap.parse_args()
    global GT_DATA
    GT_DATA = json.load(open(GT)); G.build_cases(GT_DATA, 'val', 1, 1); GC.build_gap_cases(GT_DATA, 'val', 60, 1); build_other(GT_DATA)
    print(f'datasets: L1 {len(G.CASES)} cases, GAP {len(GC.GAP)} cases, PHOTO21 {len(PHOTO)}, PRINT {len(PRINT)} pages-conditions', flush=True)
    t0 = time.time(); out = {}
    for c in REFS + CELLS[:1]: out[c] = run_cell(c); print(f'  {c} done ({time.time() - t0:.0f} s; first runs fill the score cache)', flush=True)
    rest = [c for c in CELLS if c not in out]
    with mp.get_context('fork').Pool(min(8, len(rest))) as pool:
        for c, r in zip(rest, pool.imap(run_cell, rest)): out[c] = r; print(f'  {c} done ({time.time() - t0:.0f} s)', flush=True)
    ref = out[REFS[0]]; fmt = lambda d: ' '.join(f'{100 * d[s]:6.2f}' for s in LEVELS)
    lines = [f'REFERENCE S1 (rules, A, median): L1 {fmt(ref["L1"])} | GAP {fmt(ref["GAP"])} | PHOTO21 mean {np.mean(list(ref["PHOTO"].values())):.2f} | print {ref["PRINT"]["clean"]:.2f}/{ref["PRINT"]["degraded"]:.2f} | snapshot exact {ref["SNAP"]["exact"]}', '',
             f'{"cell (assembler tau order lambda)":38s} | L1 SER by strength 0 .25 .5 .75 1 | GAP SER by strength | bench gain | PHOTO21 mean (gain) worst photo | print c/d | snap | safety']
    kept = []
    for c in REFS[1:] + CELLS:
        r = out[c]; bad = verdict(ref, r) if c[0] == 'learned' else []; gain = bench_gain(ref, r); pg = np.mean(list(ref['PHOTO'].values())) - np.mean(list(r['PHOTO'].values()))
        worst = max(r['PHOTO'][i] - ref['PHOTO'][i] for i in ref['PHOTO'])
        lines.append(f'{str(c):38s} | {fmt(r["L1"])} | {fmt(r["GAP"])} | {gain:+6.2f} | {np.mean(list(r["PHOTO"].values())):6.2f} ({pg:+.2f}) {worst:+5.1f} | {r["PRINT"]["clean"]:.2f}/{r["PRINT"]["degraded"]:.2f} | {r["SNAP"]["exact"]}/{r["SNAP"]["newly_failing"]} | '
                     + ('diagnostic only' if c[0] == 'rules' else ('REJECTED: ' + '; '.join(bad) if bad else 'passes')))
        if c[0] == 'learned' and not bad: kept.append((gain, c))
    lines.append('')
    if not kept: lines.append('SELECTION: no cell passes the safety conditions; ASSEMBLER stays off (S2 = S1 for this switch).'); best = None
    else:
        top = max(g for g, _ in kept); tie = [c for g, c in kept if top - g <= 0.3]; best = min(tie, key=lambda c: (c[3] != 0, c[2] != 'median', abs(c[1] - 0.5), c))
        r = out[best]; g = bench_gain(ref, r); pg = np.mean(list(ref['PHOTO'].values())) - np.mean(list(r['PHOTO'].values()))
        lines.append(f'SELECTION: best bench gain {top:+.2f}; cells within 0.3 points: {tie}; selected {best}: bench gain {g:+.2f}, PHOTO21 gain {pg:+.2f}')
        lines.append('ADOPTION: ' + ('ADOPT (bench gain >= 1.0 and PHOTO21 gain >= 1.0)' if g >= 1.0 and pg >= 1.0 else f'NOT ADOPTED (needs bench gain >= 1.0 [{g:+.2f}] and PHOTO21 gain >= 1.0 [{pg:+.2f}]); S2 = S1 for this switch'))
    print('\n'.join(lines)); open(a.out + '.txt', 'w').write('\n'.join(lines) + '\n')
    json.dump({str(k): v for k, v in out.items()}, open(a.out + '.json', 'w'), default=float, indent=1)


if __name__ == '__main__':
    main()
