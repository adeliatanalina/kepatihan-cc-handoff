"""Evaluation for the NEW-WRITERS test (protocol: NOTES_row_assembly.md, section "New-writers test: pre-registration").

Systems (all scored with the same parser and scorer as the 21 photos: vlm_eval.parse, eval_sequence.score):
  S1       the system under test: fine-tuned model + R7 orientation (pipeline/reader_r7.R7Reader), assemble.py with A on
           (K_TOL 0.35, FIT_N 0, HDIG_MID off, C off) and COLUMN_MODE = 'single'
  S0       the original pipeline: printed-only model with its own orientation (S0Reader), original rules (K_TOL 0,
           FIT_N 0, COLUMN_MODE 'auto')
  S1'      the S1 detections with the original rules in 'auto' mode (the assembly-only effect)
  ChatGPT  the reply text of <ID>.txt (the same prompt as for the 21 sheets); only a trailing backslash is removed
Reference of a sheet: eval_sequence.reference() of page 1 of its source PDF, truncated to the first `notes_copied` notes
(assignment_new_writers.csv), the same for every system.
Comparisons: PRIMARY S1 vs S0; SECONDARY S1 vs ChatGPT; SECONDARY S1 vs S1'. Per photo SER; gain = SER(reference system) -
SER(tested system); better / worse / equal; exact two-sided sign test; 95% bootstrap interval of the mean gain
(10,000 resamples of photos, seed 1); significant only if p < 0.05 AND the interval excludes 0. Sensitivity (not part of the
rule): the interval with writers as the resampling unit and the mean gain per writer. Descriptive: octave error, gong /
kenong / kempul F1 (pooled), exact-gatra share.

  detect    --assignment CSV --photos DIR --cache DIR       cache the S1 and S0 detections of every photo ONCE
                                                            (<cache>/S1/<ID>.json, <cache>/S0/<ID>.json; existing files are
                                                            never overwritten). Needs the weights; reads photos.
  score     --assignment CSV --cache DIR --chatgpt DIR --pdfs DIR --out DIR [--print-cache DIR --gt GT.json]
                                                            reads caches and replies only, scores every system in ONE run,
                                                            refuses to run if --out exists
  selftest                                                  mechanics checks on synthetic data and on cache/final_eval

Assignment CSV columns used: ID, writer, file, notes_copied. Photos are <DIR>/<ID>.jpg, replies <DIR>/<ID>.txt.
Nothing here runs on new-writer photos until the photos are final; the dry run on the old 21 photos is in
cache/dev_dryrun/ (the 21 photos are development data now).
"""
import argparse, csv, json, os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline')); sys.path.insert(0, HERE)
import assemble as A
from assemble import assemble, to_text
from eval_sequence import reference, score, prf, EVAL_MARKS
from extract import extract_pdf
from vlm_eval import parse
from test_assemble_hw import baseline_rules
from stats_hw import compare, cluster_compare

FROZEN_COMMIT = '8f0055ed28aa64b8b84b498e6511e8d44a8cd40a'  # S1 = pipeline/ as of this commit (NOTES_row_assembly.md)


def check_frozen():
    """Refuse to run if anything under pipeline/ differs from the frozen commit (committed, modified or untracked)."""
    import subprocess
    git = lambda *args: subprocess.run(['git', '-C', ROOT, *args], capture_output=True, text=True)
    changed = git('diff', '--name-only', FROZEN_COMMIT, '--', 'pipeline').stdout.split() + git('ls-files', '--others', '--exclude-standard', 'pipeline').stdout.split()
    changed = [c for c in changed if not c.endswith(('.pyc', '__pycache__'))]
    if changed: sys.exit(f'pipeline/ differs from the frozen commit {FROZEN_COMMIT[:7]}: {changed}')


ORIGINAL = dict(K_TOL=0.0, FIT_N=0, HDIG_MID=False, C_TOL=0.0, COLUMN_MODE='auto')
RULES = {'S1': dict(K_TOL=0.35, FIT_N=0, HDIG_MID=False, C_TOL=0.0, COLUMN_MODE='single'), 'S0': ORIGINAL, "S1'": ORIGINAL}
DETS = {'S1': 'S1', 'S0': 'S0', "S1'": 'S1'}  # detection cache read by each assembled system
SYSTEMS = ['S1', 'S0', "S1'", 'ChatGPT']
COMPARISONS = [('PRIMARY', 'S1', 'S0'), ('SECONDARY', 'S1', 'ChatGPT'), ('SECONDARY (assembly-only effect)', 'S1', "S1'")]


def read_assignment(path): return list(csv.DictReader(open(path)))
def det_path(cache, system, i): return f'{cache}/{system}/{i}.json'


def save_once(path, obj):
    if os.path.exists(path): return False
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + '.tmp'; json.dump(obj, open(tmp, 'w')); os.replace(tmp, path); return True


def clean_reply(text): return re.sub(r'\\+[ \t]*$', '', text, flags=re.M)  # only a trailing backslash (copy / paste artifact)


def truncated_reference(pdfs, file, k):
    with baseline_rules(): ref = reference(extract_pdf(os.path.join(pdfs, file))[0][0]['symbols'])
    if k > len(ref): raise SystemExit(f'{file}: notes_copied {k} is more than the {len(ref)} notes of the reference')
    return ref[:k]


def dets_of(path): return [{**d, 'box': tuple(d['box'])} for d in json.load(open(path))['dets']]


def cmd_detect(a):
    check_frozen()
    import cv2
    from reader_r7 import R7Reader, S0Reader
    ids = [r['ID'] for r in read_assignment(a.assignment)]
    for system, make in (('S1', R7Reader), ('S0', S0Reader)):
        todo = [i for i in ids if not os.path.exists(det_path(a.cache, system, i))]
        if not todo: print(f'{system}: all {len(ids)} cached'); continue
        reader = make()
        for n, i in enumerate(todo):
            img = cv2.imread(os.path.join(a.photos, i + '.jpg'))
            if img is None: sys.exit(f'cannot read photo {i}')
            save_once(det_path(a.cache, system, i), {'photo': i, **reader.read(img)}); print(f'{system} {i} done ({n + 1}/{len(todo)})', flush=True)


def system_text(system, i, a):
    if system == 'ChatGPT':
        p = os.path.join(a.chatgpt, i + '.txt')
        if not os.path.exists(p): raise SystemExit(f'ChatGPT reply missing: {p}')
        return clean_reply(open(p, encoding='utf-8', errors='replace').read())
    for k, v in RULES[system].items(): setattr(A, k, v)
    return to_text(assemble(dets_of(det_path(a.cache, DETS[system], i)))) + '\n'


def cmd_score(a):
    check_frozen()
    if os.path.exists(a.out): sys.exit(f'{a.out} exists: scoring is run once; not overwriting.')
    asg = read_assignment(a.assignment); miss = [det_path(a.cache, s, r['ID']) for r in asg for s in ('S1', 'S0') if not os.path.exists(det_path(a.cache, s, r['ID']))]
    if miss: sys.exit(f'detection caches missing, run detect first: {miss[:3]} ...')
    os.makedirs(a.out); rows = []; marks = {s: [] for s in SYSTEMS}
    for r in asg:
        ref = truncated_reference(a.pdfs, r['file'], int(r['notes_copied']))
        for s in SYSTEMS:
            text = system_text(s, r['ID'], a)
            if s != 'ChatGPT': os.makedirs(f'{a.out}/txt_{s.replace(chr(39), "p")}', exist_ok=True); open(f'{a.out}/txt_{s.replace(chr(39), "p")}/{r["ID"]}.txt', 'w').write(text)
            sc = score(parse(text), ref); marks[s].append(sc['marks'])
            rows.append({'ID': r['ID'], 'writer': r['writer'], 'system': s, 'n_ref': sc['n_ref'], 'n_pred': sc['n_pred'], 'SER': 100 * sc['SER'],
                         'octave_acc': sc['octave_acc'], 'exact_gatra': sc['exact_gatra']})
    d = pd.DataFrame(rows); d.to_csv(f'{a.out}/per_photo.csv', index=False)
    S = lambda s: d[d.system == s].set_index('ID').SER
    print(f'\n================ NEW WRITERS: {len(asg)} photos, {len({r["writer"] for r in asg})} writers, SER % ================')
    for s in SYSTEMS:
        T = {m: np.sum([x[m] for x in marks[s]], axis=0) for m in EVAL_MARKS}
        print(f'   {s:>8}: mean {S(s).mean():6.2f}  median {S(s).median():6.2f} | octave wrong {100 - 100 * d[d.system == s].octave_acc.mean():5.1f}% | exact gatra {100 * d[d.system == s].exact_gatra.mean():5.1f}% | '
              'F1 gong/kenong/kempul ' + '/'.join(f'{prf(T[m])[2]:.2f}' for m in ('gong', 'kenong', 'kempul')))
    writers = d[d.system == 'S1'].set_index('ID').writer.loc[S('S1').index].values; out = []
    for label, t, ref_ in COMPARISONS:
        gain = (S(ref_) - S(t)).values; c = compare(gain); cc = cluster_compare(gain, list(writers)); out.append({'label': label, 'tested': t, 'reference': ref_, **c, 'writer_ci_lo': cc['ci_lo'], 'writer_ci_hi': cc['ci_hi']})
        print(f'   {label}: {t} vs {ref_}: gain {c["mean_gain"]:+.2f} pts (95% CI {c["ci_lo"]:+.2f} to {c["ci_hi"]:+.2f}); better {c["better"]} / worse {c["worse"]} / equal {c["equal"]}; sign p = {c["sign_p"]:.3f}; '
              + ('SIGNIFICANT' if c['significant'] else 'not significant') + f'  [sensitivity, writers resampled: {cc["ci_lo"]:+.2f} to {cc["ci_hi"]:+.2f}; per-writer mean gain ' + ', '.join(f'W{k}: {v:+.1f}' for k, v in cc['per_writer'].items()) + ']')
    pd.DataFrame(out).to_csv(f'{a.out}/comparisons.csv', index=False)
    if a.print_cache: print_report(a)


def print_report(a):
    """Re-report print: the 43 test pages on the cached R7 boxes with the A rules in 'auto' mode (photos use 'single' only)."""
    from cache_final_detections import print_path
    G = json.load(open(a.gt)); pages = [(f, p) for f, i in G.items() if i['split'].startswith('test') for p in i['pages']]
    for k, v in {**ORIGINAL, 'K_TOL': 0.35}.items(): setattr(A, k, v)
    with baseline_rules(): refs = {(f, p['page']): reference(p['symbols']) for f, p in pages}
    for k, v in {**ORIGINAL, 'K_TOL': 0.35}.items(): setattr(A, k, v)
    res = {c: [100 * score([n for r in assemble(dets_of(os.path.join(a.print_cache, os.path.basename(print_path(f, p['page'], c))))) for n in r], refs[(f, p['page'])])['SER'] for f, p in pages] for c in ('clean', 'degraded')}
    print('\nPRINT (43 test pages, A rules, auto mode): ' + ' | '.join(f'{c}: mean {np.mean(v):.2f} median {np.median(v):.2f}' for c, v in res.items()))


def selftest():
    """Mechanics: truncation, reply cleaning, statistics against the final evaluation of the 21 photos."""
    ok = True
    def check(name, cond):
        nonlocal ok; ok &= bool(cond); print(f'  {"ok  " if cond else "FAIL"} {name}')
    G = json.load(open(os.path.expanduser('~/Downloads/kepatihan_finetune_files/ground_truth.json')))
    pdfs = os.path.expanduser('~/Downloads/kepatihan_finetune_files/kepatihan_kit/data/pdfs')
    f = 'SM_Ayak-Ayakan_Ayak2anUmbuldonga.pdf'  # the first sheet of the real assignment, W8P1: 117 of 157 notes copied
    full = truncated_reference(pdfs, f, 157); cut = truncated_reference(pdfs, f, 117)
    check('truncated reference is the first 117 notes of the full reference', cut == full[:117] and len(cut) == 117)
    rows = [[{'note': n['note'], 'octave': n['octave'], 'marks': []} for n in cut[i:i + 16]] for i in range(0, 117, 16)]
    text = to_text(rows); pred = parse(text)
    check('a perfect transcription of the copied lines scores SER 0 against the truncated reference', score(pred, cut)['SER'] == 0.0)
    check('the same transcription is penalised against the full reference (no truncation)', score(pred, full)['SER'] > 0.2)
    check('trailing backslashes are removed and nothing else changes', clean_reply('1 2 3 \\\n4 5 6\\\n') == '1 2 3 \n4 5 6\n' and clean_reply('5, 6 (1)\n') == '5, 6 (1)\n')
    try: truncated_reference(pdfs, f, 158); check('notes_copied beyond the reference is refused', False)
    except SystemExit: check('notes_copied beyond the reference is refused', True)
    p = pd.read_csv(f'{ROOT}/cache/final_eval/per_photo.csv'); S = lambda v: p[p.variant == v].set_index('ID').SER
    c = compare((S('base_auto') - S('A_auto')).values)
    check(f'stats reproduce the final evaluation (A_auto vs base_auto: +3.91, p 0.146; got {c["mean_gain"]:+.2f}, {c["sign_p"]:.3f})', abs(c['mean_gain'] - 3.91) < 0.01 and abs(c['sign_p'] - 0.146) < 0.001 and not c['significant'])
    g = np.array([5.0, 3.0, 4.0, 6.0, 2.0, 7.0]); cc = cluster_compare(g, ['a', 'a', 'b', 'b', 'c', 'c'])
    check('writer-level bootstrap runs and gives per-writer means', cc['writers'] == 3 and abs(cc['per_writer']['a'] - 4.0) < 1e-9)
    print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('detect'); d.add_argument('--assignment', required=True); d.add_argument('--photos', required=True); d.add_argument('--cache', required=True)
    s = sub.add_parser('score'); s.add_argument('--assignment', required=True); s.add_argument('--cache', required=True); s.add_argument('--chatgpt', required=True)
    s.add_argument('--pdfs', required=True); s.add_argument('--out', required=True); s.add_argument('--print-cache', dest='print_cache', default=None); s.add_argument('--gt', default=None)
    sub.add_parser('selftest'); a = ap.parse_args()
    {'detect': cmd_detect, 'score': cmd_score, 'selftest': lambda _: selftest()}[a.cmd](a)


if __name__ == '__main__':
    main()
