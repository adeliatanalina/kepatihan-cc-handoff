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
  ingest    --assignment CSV --incoming DIR [--dest data/new_writers] [--allow-partial] [--check-only]
                                                            photo intake (procedure A2, see ingest()): originals are copied
                                                            untouched to <dest>/originals/, each photo is converted to
                                                            <dest>/photos_jpg/<ID>.jpg, a manifest with SHA-256 is appended;
                                                            all-or-nothing per call; unknown names, duplicates and
                                                            IDs already ingested are refused
  selftest                                                  mechanics checks on synthetic data and on cache/final_eval

Assignment CSV columns used: ID, writer, file, notes_copied. Photos are <DIR>/<ID>.jpg, replies <DIR>/<ID>.txt.
Nothing here runs on new-writer photos until the photos are final; the dry run on the old 21 photos is in
cache/dev_dryrun/ (the 21 photos are development data now).
"""
import argparse, csv, hashlib, io, json, os, re, shutil, sys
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

FROZEN_COMMIT = '76230cbab2778794c285d834860b59ffa8b18706'  # S1 = pipeline/ as of this commit, switches off (NOTES_row_assembly.md, amendment A3). Was 8f0055e before the S2 code (all switches off, S2 not adopted) was added; equivalence: snapshot 0 changes + dry run reproduces S1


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


# ------------------------------------------------------------------ photo intake (amendment A2 of the pre-registration)
INGEST_VERSION = 'A2'
INGEST_EXTS = ('.heic', '.jpg', '.jpeg')  # case-insensitive
JPEG_PARAMS = dict(quality=95, subsampling=0, optimize=False, progressive=False)  # 4:4:4; no EXIF / ICC is written
DEST_DEFAULT = f'{ROOT}/data/new_writers'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()


def code_commit():
    """Commit of the repository when the intake ran, '+dirty' if scripts / pipeline have uncommitted changes."""
    import subprocess
    git = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True).stdout.strip()
    return (git('rev-parse', 'HEAD') or 'unknown') + ('+dirty' if git('status', '--porcelain', '--', 'scripts', 'pipeline') else '')


def ingest(ids, incoming, dest, allow_partial=False, check_only=False):
    """Photo intake. Procedure A2 (fixed):
    1. every entry of `incoming` must be a file named <ID>.<ext>, ext in .heic / .jpg / .jpeg (any case), <ID> an ID of the
       assignment (any case); dotfiles (.DS_Store) are ignored; anything else, a second file for one ID, or an ID that is
       already in <dest>/originals is REFUSED; unless allow_partial, every ID of the assignment must be present once
       (counting the ones ingested before). Nothing is written if anything is refused or a file cannot be decoded.
    2. the original is copied byte for byte, under its received name, to <dest>/originals/ and checked by SHA-256.
    3. the copy is decoded, the EXIF orientation is applied, converted to RGB, NOT resized, and saved as JPEG (quality 95,
       4:4:4, no EXIF / ICC) to <dest>/photos_jpg/<ID>.jpg. The same path for every file, JPEG or HEIC.
    4. a row per photo (SHA-256 of original and JPEG, sizes, EXIF orientation, library versions, UTC time) is appended to
       <dest>/ingest_manifest.csv. Returns (records, missing IDs)."""
    ids = set(ids)
    if not os.path.isdir(incoming): raise SystemExit(f'ingest refused: {incoming} is not a directory')
    orig_dir, jpg_dir = os.path.join(dest, 'originals'), os.path.join(dest, 'photos_jpg')
    done = {os.path.splitext(f)[0].upper() for f in os.listdir(orig_dir) if not f.startswith('.')} if os.path.isdir(orig_dir) else set()
    problems, found = [], {}
    for f in sorted(os.listdir(incoming)):
        if f.startswith('.'): continue
        stem, ext = os.path.splitext(f); i = stem.upper()
        if os.path.isdir(os.path.join(incoming, f)): problems.append(f'{f}: is a directory')
        elif ext.lower() not in INGEST_EXTS: problems.append(f'{f}: unknown file type (allowed: .heic .jpg .jpeg)')
        elif i not in ids: problems.append(f'{f}: the name is not an ID of the assignment')
        elif i in found: problems.append(f'{f}: second file for {i} (first: {found[i]})')
        elif i in done: problems.append(f'{f}: {i} was already ingested')
        else: found[i] = f
    missing = sorted(ids - set(found) - done)
    if missing and not allow_partial: problems.append(f'IDs of the assignment missing ({len(missing)}): {missing}')
    if problems: raise SystemExit('ingest refused, nothing written:\n  ' + '\n  '.join(problems))
    from PIL import Image, ImageOps
    import PIL
    versions = f'Pillow {PIL.__version__}'
    if any(os.path.splitext(f)[1].lower() == '.heic' for f in found.values()):
        try: import pillow_heif; pillow_heif.register_heif_opener(); versions += f', pillow-heif {pillow_heif.__version__}'
        except ImportError: raise SystemExit('ingest refused: HEIC needs pillow-heif (pip install pillow-heif)')
    prepared = {}  # decode and convert everything in memory first, so a bad file refuses the whole call
    for i, f in sorted(found.items()):
        try:
            im = Image.open(os.path.join(incoming, f)); im.load()
            orient = int(im.getexif().get(0x0112, 1)); im = ImageOps.exif_transpose(im).convert('RGB')
            buf = io.BytesIO(); im.save(buf, format='JPEG', **JPEG_PARAMS); prepared[i] = (buf.getvalue(), im.size, orient)
        except Exception as e: raise SystemExit(f'ingest refused, nothing written: {f} cannot be decoded ({type(e).__name__}: {e})')
    if check_only: return [], missing
    import datetime
    os.makedirs(orig_dir, exist_ok=True); os.makedirs(jpg_dir, exist_ok=True); records = []
    for i, f in sorted(found.items()):
        src, dst = os.path.join(incoming, f), os.path.join(orig_dir, f); shutil.copyfile(src, dst)
        if sha256(src) != sha256(dst): raise SystemExit(f'copy of {f} is not byte-identical; stopped')
        data, size, orient = prepared[i]; out = os.path.join(jpg_dir, i + '.jpg'); tmp = out + '.tmp'
        with open(tmp, 'wb') as fh: fh.write(data)
        os.replace(tmp, out)
        records.append({'ID': i, 'original': f, 'original_sha256': sha256(dst), 'original_bytes': os.path.getsize(dst), 'exif_orientation': orient,
                        'width': size[0], 'height': size[1], 'jpg_sha256': sha256(out), 'jpg_bytes': os.path.getsize(out), 'procedure': INGEST_VERSION,
                        'jpeg': ' '.join(f'{k}={v}' for k, v in JPEG_PARAMS.items()), 'libraries': versions, 'code_commit': code_commit(),
                        'ingested_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')})
    man = os.path.join(dest, 'ingest_manifest.csv'); new = not os.path.exists(man)
    with open(man, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        if new: w.writeheader()
        w.writerows(records)
    return records, missing


def cmd_ingest(a):
    ids = [r['ID'] for r in read_assignment(a.assignment)]
    recs, missing = ingest(ids, a.incoming, a.dest, a.allow_partial, a.check_only)
    print(('check only: nothing written; ' if a.check_only else f'ingested {len(recs)} photos into {a.dest}; ') + f'{len(ids) - len(missing)} of {len(ids)} IDs present' + (f'; missing: {missing}' if missing else '; all IDs present exactly once'))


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
    selftest_ingest(check)  # its checks update `ok` through check()
    print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def selftest_ingest(check):
    """Intake mechanics on synthetic images and a toy assignment of 6 IDs (no real photo is touched)."""
    import tempfile
    from PIL import Image
    import pillow_heif; pillow_heif.register_heif_opener()
    tmp = tempfile.mkdtemp(prefix='ingest_selftest_'); ids = [f'W{w}P{p}' for w in (8, 9) for p in (1, 2, 3)]
    def mk(d, name, size=(40, 30), orient=None):
        os.makedirs(d, exist_ok=True); im = Image.new('RGB', size, (30, 60, 200)); im.paste((250, 0, 0), (0, 0, 10, 10))  # red top-left corner
        ex = Image.Exif()
        if orient: ex[0x0112] = orient
        if name.lower().endswith('.heic'): im.save(os.path.join(d, name), format='HEIF', quality=90)
        else: im.save(os.path.join(d, name), format='JPEG', exif=ex, quality=100)
    def refused(**kw):
        try: ingest(ids, **kw); return False
        except SystemExit as e: return 'refused' in str(e)
    dest = os.path.join(tmp, 'dest'); b1 = os.path.join(tmp, 'batch1')
    mk(b1, 'W8P1.JPG', orient=6); mk(b1, 'W8P2.jpeg'); mk(b1, 'W8P3.HEIC'); open(os.path.join(b1, '.DS_Store'), 'w').write('x')
    check('incomplete set is refused by default and nothing is written', refused(incoming=b1, dest=dest) and not os.path.exists(dest))
    recs, missing = ingest(ids, b1, dest, allow_partial=True)
    check('partial intake of .JPG / .jpeg / .HEIC works, the dotfile is ignored, missing IDs are reported', [r['ID'] for r in recs] == ['W8P1', 'W8P2', 'W8P3'] and missing == ['W9P1', 'W9P2', 'W9P3'])
    check('originals are copied byte for byte under their received names', all(sha256(os.path.join(b1, r['original'])) == sha256(os.path.join(dest, 'originals', r['original'])) == r['original_sha256'] for r in recs))
    j = {r['ID']: Image.open(os.path.join(dest, 'photos_jpg', r['ID'] + '.jpg')) for r in recs}
    check('EXIF orientation 6 is applied (40x30 becomes 30x40) and the red corner lands top-right', j['W8P1'].size == (30, 40) and j['W8P1'].getpixel((29, 0))[0] > 200 and j['W8P1'].getpixel((29, 0))[2] < 80)
    check('no resize (.jpeg and .HEIC keep 40x30), JPEG output', j['W8P2'].size == (40, 30) and j['W8P3'].size == (40, 30) and all(i.format == 'JPEG' for i in j.values()))
    ref = os.path.join(tmp, 'ref.jpg'); Image.new('RGB', (40, 30)).save(ref, 'JPEG', **JPEG_PARAMS)
    check('quality 95 (quantisation tables equal a reference save at quality 95) and no EXIF in the output', all(i.quantization == Image.open(ref).quantization and not i.getexif() for i in j.values()))
    mk(os.path.join(tmp, 'b2'), 'IMG_0001.JPG'); mk(os.path.join(tmp, 'b2'), 'W9P1.jpg')
    check('an unknown name refuses the whole call (W9P1 is not ingested either)', refused(incoming=os.path.join(tmp, 'b2'), dest=dest, allow_partial=True) and not os.path.exists(os.path.join(dest, 'photos_jpg', 'W9P1.jpg')))
    mk(os.path.join(tmp, 'b3'), 'W9P1.jpg'); mk(os.path.join(tmp, 'b3'), 'w9p1.heic')
    check('two files for one ID are refused', refused(incoming=os.path.join(tmp, 'b3'), dest=dest, allow_partial=True))
    mk(os.path.join(tmp, 'b4'), 'W8P1.jpg')
    check('an ID that was already ingested is refused', refused(incoming=os.path.join(tmp, 'b4'), dest=dest, allow_partial=True))
    os.makedirs(os.path.join(tmp, 'b5'), exist_ok=True); open(os.path.join(tmp, 'b5', 'W9P1.png'), 'w').write('x')
    check('an unknown file type is refused', refused(incoming=os.path.join(tmp, 'b5'), dest=dest, allow_partial=True))
    os.makedirs(os.path.join(tmp, 'b6'), exist_ok=True); open(os.path.join(tmp, 'b6', 'W9P1.jpg'), 'w').write('not an image')
    check('a file that cannot be decoded refuses the call', refused(incoming=os.path.join(tmp, 'b6'), dest=dest, allow_partial=True))
    b7 = os.path.join(tmp, 'b7')
    for n in ('W9P1.jpg', 'W9P2.HEIC', 'W9P3.JPEG'): mk(b7, n)
    recs2, missing2 = ingest(ids, b7, dest)
    check('the completing batch passes the completeness check; every ID is present exactly once', not missing2 and sorted(os.listdir(os.path.join(dest, 'photos_jpg'))) == sorted(i + '.jpg' for i in ids) and len(os.listdir(os.path.join(dest, 'originals'))) == 6)
    check('the manifest has one row per photo with the SHA-256 of original and JPEG', len(list(csv.DictReader(open(os.path.join(dest, 'ingest_manifest.csv'))))) == 6 and all(r['jpg_sha256'] == sha256(os.path.join(dest, 'photos_jpg', r['ID'] + '.jpg')) for r in recs + recs2))
    shutil.rmtree(tmp); return True


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('detect'); d.add_argument('--assignment', required=True); d.add_argument('--photos', required=True); d.add_argument('--cache', required=True)
    s = sub.add_parser('score'); s.add_argument('--assignment', required=True); s.add_argument('--cache', required=True); s.add_argument('--chatgpt', required=True)
    s.add_argument('--pdfs', required=True); s.add_argument('--out', required=True); s.add_argument('--print-cache', dest='print_cache', default=None); s.add_argument('--gt', default=None)
    g = sub.add_parser('ingest'); g.add_argument('--assignment', required=True); g.add_argument('--incoming', required=True); g.add_argument('--dest', default=DEST_DEFAULT)
    g.add_argument('--allow-partial', dest='allow_partial', action='store_true'); g.add_argument('--check-only', dest='check_only', action='store_true')
    sub.add_parser('selftest'); a = ap.parse_args()
    {'detect': cmd_detect, 'score': cmd_score, 'ingest': cmd_ingest, 'selftest': lambda _: selftest()}[a.cmd](a)


if __name__ == '__main__':
    main()
