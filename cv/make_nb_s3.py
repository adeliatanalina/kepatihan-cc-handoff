"""Kaggle notebooks and kits for S3-A and S3-B (PREREG_cv.md, AMENDMENT_CV-A1/A2/A3). Based on cv/make_nb_s2.py, which is imported and not
edited; nothing under pipeline/ is changed.

  nb                                   write cv/kepatihan_s3A.ipynb and cv/kepatihan_s3B.ipynb (plain nbformat-4 JSON)
  kit --fold {A,B} [--out DIR] [--worktree]
                                       build ~/Downloads/kepatihan_s3<F>_kit/: zips of < 45 MB, each holding a folder kepatihan_s3<F>_kit/.
                                       Code comes from `git archive HEAD` (refuses if pipeline/ or cv/ differ from HEAD or pipeline/ from the frozen
                                       S1 commit; --worktree = LOCAL DRY RUN ONLY, stamped DRY-RUN). A fold's kit holds only that fold's real tiles.

An S3 notebook = the S2 notebook (the data-build cell and the training cell are the S2 cells, reused verbatim: same code, seeds, arguments) plus the
fold's real tiles (foldA_cva3 / foldB_cva3, produced by cv/make_pseudo_labels.py under AMENDMENT_CV-A3.md) added to TRAIN only. Start weights are
best_printed.pt (not S1, not S2), ultralytics is pinned as for S2. Nothing is scored here.

Kit layout (folder kepatihan_s3<F>_kit/):
  part1_code   pipeline/ cv/ KIT_COMMIT.txt PINS.txt md5sums.txt data/daftar_tulisan_CORRECTED.csv data/assignment_new_writers.csv
               reference/{args_S1_kaggle_2026-10-25.yaml, versions_S2.txt, tile_counts_S2.json, real_tiles.md5, pseudo_stats_cva3.csv, SOURCES.txt}
  part2_data   data/pdfs/ (373) data/manifest.csv digits/digits_mnist.npz
  part3_model  weights/best_printed.pt
  part4_real   real/images/real_<ID>_c<NN>_t<NN>.jpg and real/labels/real_<ID>_c<NN>_t<NN>.txt (split in chunks below 40 MB if needed)
"""
import argparse, collections, hashlib, io, json, os, re, subprocess, sys, tarfile, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import make_nb_s2 as S2NB
from make_nb_s2 import ULTRALYTICS_PIN, MD5_PRINTED, MD5_MNIST, IMG_EXT, PART_LIMIT, FROZEN_COMMIT, git, md5_of
DL = os.path.expanduser('~/Downloads'); DATA = f'{DL}/kepatihan_s3_data'
S2_ZIP = f'{ROOT}/incoming/results_s2.zip'; S2_BEST_MD5 = 'a909fc4c8226aa906633b39c1400089c'

def ids(writers): return [f'W{w}P{p}' for w in writers for p in (1, 2, 3)]
FOLDS = {'A': dict(train=range(1, 8), test=range(8, 14), drops=['W1P2', 'W3P2', 'W5P1', 'W5P2'], copies=12, tiles=990),
         'B': dict(train=range(8, 14), test=range(1, 8), drops=['W8P2', 'W10P3'], copies=18, tiles=1362)}   # AMENDMENT_CV-A1 section 6, CV-A3 rule 2
for F, d in FOLDS.items(): d['allowed'] = [i for i in ids(d['train']) if i not in d['drops']]; d['test_ids'] = ids(d['test'])
REAL_IMG = re.compile(r'^real_(W\d{1,2}P[1-3])_c(\d{2})_t(\d{2})\.jpg$'); REAL_LBL = re.compile(r'^real_(W\d{1,2}P[1-3])_c(\d{2})_t(\d{2})\.txt$')
SRC_PSEUDO = lambda F: f'{DATA}/fold{F}_cva3'


def check_fold(F):
    """The fold folder as the notebook will expect it. Returns (present IDs, md5 lines of images then labels, sha256 of those lines)."""
    d = FOLDS[F]; src = SRC_PSEUDO(F)
    if not os.path.isdir(src): sys.exit(f'{src} missing')
    imgs, lbls = sorted(os.listdir(f'{src}/images')), sorted(os.listdir(f'{src}/labels'))
    if len(imgs) != d['tiles']: sys.exit(f'fold {F}: {len(imgs)} real tiles, expected {d["tiles"]}')
    if [x[:-4] for x in imgs] != [x[:-4] for x in lbls]: sys.exit(f'fold {F}: images and labels do not pair up')
    per = collections.defaultdict(set)
    for x in imgs:
        m = REAL_IMG.match(x)
        if not m or m.group(1) not in d['allowed']: sys.exit(f'fold {F}: unexpected tile {x}')
        per[m.group(1)].add(int(m.group(2)))
    if any(c != set(range(d['copies'])) for c in per.values()): sys.exit(f'fold {F}: a photo does not have exactly {d["copies"]} copies')
    if not all(REAL_LBL.match(x) for x in lbls): sys.exit(f'fold {F}: unexpected label file')
    lines = [f'{md5_of(f"{src}/images/{x}")}  real/images/{x}' for x in imgs] + [f'{md5_of(f"{src}/labels/{x}")}  real/labels/{x}' for x in lbls]
    return sorted(per), lines, hashlib.sha256(('\n'.join(lines) + '\n').encode()).hexdigest()


# ======================================================================================== notebook cells
def cells(F):
    d = FOLDS[F]; present, _, sha = check_fold(F); C2 = S2NB.C
    sub = lambda s: s.replace('kepatihan_s2_kit', f'kepatihan_s3{F}_kit').replace('S2 training', f'S3-{F} training')
    out = []
    out.append(('markdown', f'''
# Kepatihan S3-{F}: S2 data + the pseudo-labelled real tiles of the training fold ({"W1-W7" if F == "A" else "W8-W13"})

Writer cross-validation, system **S3-{F}** (PREREG_cv.md, AMENDMENT_CV-A1 / A2 / A3). The S2 data is built exactly as in the S2 notebook (same code, seeds, counts);
the {d["tiles"]} real tiles of fold {F} ({len(present)} photos x {d["copies"]} copies, made by `cv/make_pseudo_labels.py`) are added to **train only**. Start weights: `best_printed.pt`.
Nothing is scored here.

**Before Run (right panel, Settings):**
1. **Accelerator = GPU T4** (the "T4 x2" option; one GPU is used)
2. **Internet = On** (pip installs `ultralytics=={ULTRALYTICS_PIN}` and `pypdfium2`; nothing else is downloaded)
3. **Add Input, Your Datasets:** the dataset of fold {F} only (the `kepatihan_s3{F}_kit_part*.zip` files). Do not attach the other fold's dataset or the S2 kit.

First run with `QUICK_TEST = True` (smoke run, about 10 minutes, output `results_s3{F}_quicktest.zip`). Then set `QUICK_TEST = False`
and click **Save Version, Save & Run All (Commit)**. Result: **Output tab, `results_s3{F}.zip`**.

What the notebook does:
1. Assembles the kit, prints its git commit, checks md5 of every kit file; compares this environment (torch, CUDA, cuDNN, device, ...) with the S2 run and prints every difference (the run goes on).
2. Guard: the only images in the kit are the real tiles `real_<ID>_c<NN>_t<NN>.jpg` of this fold's training photos; no other image, no photo-like name, no ID of the test writers; tile count, copies per photo and the md5 of every real tile are checked.
3. Builds the S2 data (printed seed 0, synthetic + show-through + scribbles + upside-down seed 1; train/val songs only) and compares the tile counts with the S2 run.
4. Adds the real tiles to train only (asserts none in val), trains with the exact `model.train` arguments of PREREG_cv.md from `best_printed.pt`.
5. Packs `best.pt`, `last.pt`, `results.csv`, `args.yaml`, tile counts (with the real tiles), md5, versions and their difference from the S2 run into the results zip.
'''))
    c1 = sub(C2[1][1]); assert f'kepatihan_s3{F}_kit' in c1 and 'kepatihan_s2_kit' not in c1 and f'full S3-{F} training' in c1
    lo = f"x.lower().startswith('kepatihan_s3{F}_kit')"; assert c1.count(lo) == 1   # the zip-name test lower-cases the file name, so the prefix must be lower case too
    c1 = c1.replace(lo, f"x.lower().startswith('kepatihan_s3{F.lower()}_kit')")
    c1 += r'''

# ---- environment against the S2 run (torch / CUDA may differ; the run goes on and the difference is recorded in the results zip)
import yaml
def env_lines():
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    return [f'ultralytics {ultralytics.__version__} (pin {ULTRALYTICS_PIN})', f'torch {torch.__version__}', f'cuda {torch.version.cuda}', f'cudnn {torch.backends.cudnn.version()}', f'device {dev}',
            f'python {sys.version.split()[0]}', f'numpy {np.__version__}', f'pandas {pd.__version__}', f'opencv {cv2.__version__}', f'pypdfium2 {im.version("pypdfium2")}', f'pyyaml {yaml.__version__}']
def parse_versions(lines):
    out = {}
    for l in lines:
        if l.strip() and not l.startswith('time_utc'): k, v = l.split(' ', 1); out[k] = re.sub(r' \(pin .*\)$', '', v.strip())
    return out
S2_ENV = parse_versions(open(f'{KIT}/reference/versions_S2.txt').read().splitlines()); ENV = parse_versions(env_lines())
ENV_DIFF = [f'{k}: S2 run {S2_ENV.get(k)!r}, this run {ENV.get(k)!r}' for k in sorted(set(S2_ENV) | set(ENV)) if S2_ENV.get(k) != ENV.get(k)]
print('environment differences from the S2 run (reference/versions_S2.txt):', ENV_DIFF or 'none')
if any(x.split(':')[0] in ('torch', 'cuda', 'cudnn', 'device') for x in ENV_DIFF):
    print('WARNING: torch / CUDA / cuDNN / device differ from the S2 run. The run goes on; the difference is recorded in the results zip (a limitation of the S3 vs S2 comparison).')
'''
    out.append(('code', c1))
    out.append(('markdown', '''
## 2. Guard: which images may be in the kit
The only images allowed are the real tiles `real/images/real_<ID>_c<NN>_t<NN>.jpg` (labels `real/labels/real_..._t<NN>.txt`) whose `<ID>` is a training photo of this fold that
is not dropped by AMENDMENT_CV-A3. Refused: any other image, any file named like a photo, any file name with an ID of the fold's test writers, a dropped photo's ID.
Also checked: tile count, copies per photo, the md5 of every real tile against `reference/real_tiles.md5` and a hash baked into this notebook, and the songs of the 39 photos are test songs.
'''))
    guard = r'''
FOLD = '__FOLD__'
ALLOWED_IDS = set(__ALLOWED__)       # training photos of this fold minus the CV-A3 drops
TEST_IDS = set(__TEST_IDS__)         # photos of the fold's test writers: no file may mention them
PRESENT_IDS = __PRESENT__            # the photos that give real tiles
EXPECT_REAL, COPIES, REAL_SET_SHA256 = __EXPECT_REAL__, __COPIES__, '__REAL_SHA__'
IMG_EXT = ('.jpg', '.jpeg', '.png', '.heic', '.heif', '.gif', '.bmp', '.tif', '.tiff', '.webp')
PHOTO_NAME = re.compile(r'(?<![A-Za-z0-9])W\d{1,2}P[1-3](?![0-9])', re.I)
REAL_IMG = re.compile(r'^real_(W\d{1,2}P[1-3])_c(\d{2})_t(\d{2})\.jpg$'); REAL_LBL = re.compile(r'^real_(W\d{1,2}P[1-3])_c(\d{2})_t(\d{2})\.txt$')
def scan(root):
    bad = []
    for r, d, f in os.walk(root, followlinks=True):
        parent, grand = os.path.basename(r), os.path.basename(os.path.dirname(r))
        for x in f + d:
            if x in f and grand == 'real' and parent in ('images', 'labels'):
                m = (REAL_IMG if parent == 'images' else REAL_LBL).match(x)
                if m and m.group(1) in ALLOWED_IDS: continue          # an allowed real tile
            if os.path.splitext(x)[1].lower() in IMG_EXT or PHOTO_NAME.search(x) or any(t in x for t in TEST_IDS): bad.append(os.path.join(r, x))
    return bad
hits = [h for root in (INPUT_ROOT, KIT, KIT_EXTRA) if os.path.isdir(root) for h in scan(root)]
assert not hits, f'files that may not be in the kit or inputs (only real tiles of this fold are allowed): {hits[:10]}'
REAL = f'{KIT}/real'
real_imgs, real_lbls = sorted(os.listdir(f'{REAL}/images')), sorted(os.listdir(f'{REAL}/labels'))
assert len(real_imgs) == EXPECT_REAL, f'{len(real_imgs)} real tiles, expected {EXPECT_REAL}'
assert [x[:-4] for x in real_imgs] == [x[:-4] for x in real_lbls], 'real images and labels do not pair up'
per = {}
for x in real_imgs: m = REAL_IMG.match(x); per.setdefault(m.group(1), set()).add(int(m.group(2)))
assert sorted(per) == sorted(PRESENT_IDS), (sorted(per), sorted(PRESENT_IDS))
assert all(c == set(range(COPIES)) for c in per.values()), f'every photo must have exactly {COPIES} copies'
real_lines = [f'{md5(f"{REAL}/images/{x}")}  real/images/{x}' for x in real_imgs] + [f'{md5(f"{REAL}/labels/{x}")}  real/labels/{x}' for x in real_lbls]
assert open(f'{KIT}/reference/real_tiles.md5').read() == '\n'.join(real_lines) + '\n', 'the md5 of the real tiles differs from reference/real_tiles.md5'
assert hashlib.sha256(('\n'.join(real_lines) + '\n').encode()).hexdigest() == REAL_SET_SHA256, 'the real tile set differs from the one this notebook was made for'
PDFS, MANIFEST, DIGITS, BASE = f'{KIT}/data/pdfs', f'{KIT}/data/manifest.csv', f'{KIT}/digits/digits_mnist.npz', f'{KIT}/weights/best_printed.pt'
man = pd.read_csv(MANIFEST); split_of = dict(zip(man.file, man.split))
photo_rows = pd.concat([pd.read_csv(f'{KIT}/data/daftar_tulisan_CORRECTED.csv'), pd.read_csv(f'{KIT}/data/assignment_new_writers.csv')])
PHOTO_IDS = set(photo_rows.ID); photo_songs = set(photo_rows.file)
assert len(PHOTO_IDS) == 39, len(PHOTO_IDS)
assert (ALLOWED_IDS | TEST_IDS) <= PHOTO_IDS and not ALLOWED_IDS & TEST_IDS
assert all(split_of.get(f) == 'test' for f in photo_songs), {f: split_of.get(f) for f in photo_songs if split_of.get(f) != 'test'}
print(f'guard 1 ok: no image except the real tiles of fold {FOLD}; no photo-like name, no ID of the test writers, no dropped photo, anywhere in the kit or the inputs')
print(f'guard 2 ok: {len(real_imgs)} real tiles of {len(per)} photos x {COPIES} copies, md5 of every real tile and the set hash match; the {len(photo_songs)} songs of the 39 photos are all test songs')
print('real tiles from photos:', sorted(per)); print('manifest:', dict(man.split.value_counts()), '| PDFs in kit:', len(os.listdir(PDFS)))
'''
    out.append(('code', guard.replace('__FOLD__', F).replace('__ALLOWED__', repr(d['allowed'])).replace('__TEST_IDS__', repr(d['test_ids'])).replace('__PRESENT__', repr(present))
                .replace('__EXPECT_REAL__', str(d['tiles'])).replace('__COPIES__', str(d['copies'])).replace('__REAL_SHA__', sha)))
    out.append(('markdown', C2[4][1])); out.append(('code', C2[5][1]))                               # the S2 data build, verbatim
    out.append(('markdown', '## 4. Tile counts per data type (compared with the S2 run), the real tiles, and the tile-name checks'))
    c7 = C2[7][1]; head, sep, _tail = c7.partition("\ny = open(f'{DS_P}/data.yaml')")
    assert sep, 'the S2 counts cell changed'
    c7 = head + r'''

# ---- against the counts of the S2 Kaggle run (reference/tile_counts_S2.json); differences are reported, never fatal
S2_COUNTS = json.load(open(f'{KIT}/reference/tile_counts_S2.json'))['tile_counts']
print('difference from the S2 run:', {k: counts[k] - S2_COUNTS[k] for k in S2_COUNTS if counts[k] != S2_COUNTS[k]} or 'none (all six counts equal)') if not QUICK_TEST else print('QUICK_TEST: not compared with the S2 run')

# ---- the real tiles of this fold: train only
n = lambda p: len(os.listdir(p)) if os.path.isdir(p) else 0
counts[f'real train (fold {FOLD})'] = n(f'{REAL}/images'); counts[f'S3-{FOLD} train total'] = counts['S2 train total'] + counts[f'real train (fold {FOLD})']
for ds in (DS_P, DS_H):
    assert not any(x.startswith('real_') for x in os.listdir(f'{ds}/val/images')), 'a real tile is in val'
    assert not any(x.startswith('real_') for x in os.listdir(f'{ds}/train/images')), 'a real tile name in a generated train dir'
print(f'real tiles: {counts[f"real train (fold {FOLD})"]} | S2 train tiles {counts["S2 train total"]} | S3-{FOLD} train tiles {counts[f"S3-{FOLD} train total"]} | '
      f'real share = real / (real + S2) = {counts[f"real train (fold {FOLD})"] / counts[f"S3-{FOLD} train total"]:.1%}' + (' (QUICK_TEST: the S2 part is a few songs)' if QUICK_TEST else ''))
print(f'guard 3 ok: no real tile in val; every real tile is in train only')

y = open(f'{DS_P}/data.yaml').read().split('\n'); names = y[y.index('names:'):]
mix = [f'path: {WORK}', f'train: [{DS_P}/train/images, {DS_H}/train/images, {DS_UD}/train/images, {REAL}/images]', f'val: [{DS_P}/val/images, {DS_H}/val/images]', 'nc: 28'] + names
open(f'{WORK}/mix.yaml', 'w').write('\n'.join(mix) + '\n')
assert REAL not in [l for l in open(f'{WORK}/mix.yaml').read().splitlines() if l.startswith('val:')][0], 'real tiles must not be in val'
if STOP_BEFORE_TRAIN: raise SystemExit('stopped before training (local dry run)')
'''
    out.append(('code', c7))
    out.append(('markdown', C2[8][1]))
    c9 = C2[9][1]; assert c9.count("name='s2_train'") == 1 and c9.count("RUN = f'{WORK}/runs/s2_train'") == 1
    out.append(('code', c9.replace("name='s2_train'", f"name='s3{F}_train'").replace("RUN = f'{WORK}/runs/s2_train'", f"RUN = f'{{WORK}}/runs/s3{F}_train'")))
    out.append(('markdown', f'## 6. Results zip (Output tab: `results_s3{F}.zip`; `results_s3{F}_quicktest.zip` for the smoke run)'))
    pkg = r'''
import yaml
RUN = f'{WORK}/runs/s3__F___train'; TAG = 's3__F___quicktest' if QUICK_TEST else 's3__F_'
R = f'{WORK}/results_{TAG}'; shutil.rmtree(R, ignore_errors=True); os.makedirs(R)
for src, dst in [(f'{RUN}/weights/best.pt', 'best.pt'), (f'{RUN}/weights/last.pt', 'last.pt'), (f'{RUN}/results.csv', 'results.csv'),
                 (f'{RUN}/args.yaml', 'args.yaml'), (f'{RUN}/results.png', 'results.png'), (f'{KIT}/KIT_COMMIT.txt', 'KIT_COMMIT.txt'), (f'{KIT}/PINS.txt', 'PINS.txt'),
                 (f'{KIT}/reference/real_tiles.md5', 'real_tiles.md5'), (f'{KIT}/reference/pseudo_stats_cva3.csv', 'pseudo_stats_cva3.csv')]:
    if os.path.exists(src): shutil.copy(src, f'{R}/{dst}')
    else: print('missing (not copied):', src)
# same settings as the October run? every difference of args.yaml against that run, apart from paths / names
ref = yaml.safe_load(open(f'{KIT}/reference/args_S1_kaggle_2026-10-25.yaml')); new = yaml.safe_load(open(f'{RUN}/args.yaml')) if os.path.exists(f'{RUN}/args.yaml') else {}
SKIP = {'model', 'data', 'project', 'name', 'save_dir'}
diff = [f'{k}: October run {ref.get(k)!r}, this run {new.get(k)!r}' for k in sorted(set(ref) | set(new)) if k not in SKIP and ref.get(k) != new.get(k)]
open(f'{R}/args_diff_vs_october_run.txt', 'w').write('\n'.join(diff) + ('\n' if diff else '(no differences apart from model / data / project / name / save_dir)\n'))
print('args.yaml differences against the October run:', diff or 'none')
open(f'{R}/versions_diff_vs_S2.txt', 'w').write('\n'.join(ENV_DIFF) + ('\n' if ENV_DIFF else '(no differences from the S2 run)\n'))
json.dump({'fold': FOLD, 'quick_test': QUICK_TEST, 'tile_counts': counts, 's2_run_counts': S2_COUNTS, 'difference_from_s2_run': {k: counts[k] - S2_COUNTS[k] for k in S2_COUNTS},
           'real_tiles': counts[f'real train (fold {FOLD})'], 'real_photos': PRESENT_IDS, 'copies_per_photo': COPIES, 'real_share': counts[f'real train (fold {FOLD})'] / counts[f'S3-{FOLD} train total'],
           'real_set_sha256': REAL_SET_SHA256, 'augmented_pages': synth_res['augmented'], 'upside_down': synth_res.get('upside_down'), 'A1': S2.A1, 'kit_commit': KIT_COMMIT,
           'environment_differences_from_s2': ENV_DIFF}, open(f'{R}/tile_counts.json', 'w'), indent=1)
lines = [f'{md5(f"{R}/{x}")}  {x}' for x in ('best.pt', 'last.pt') if os.path.exists(f'{R}/{x}')]
lines += [f'{md5(BASE)}  best_printed.pt (start weights)', f'{md5(DIGITS)}  digits_mnist.npz', f'{REAL_SET_SHA256}  real tile set (sha256 of reference/real_tiles.md5)']
open(f'{R}/md5.txt', 'w').write('\n'.join(lines) + '\n')
open(f'{R}/versions.txt', 'w').write('\n'.join(env_lines() + [f'time_utc {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S}']) + '\n')
open(f'{R}/settings.txt', 'w').write(f'fold: {FOLD}\nquick_test: {QUICK_TEST}\nkit_commit: {KIT_COMMIT}\nultralytics_pin: {ULTRALYTICS_PIN}\n')
shutil.make_archive(f'{WORK}/results_{TAG}', 'zip', R)
for d in [DS_P, DS_H, DS_UD, KIT, KIT_EXTRA]: shutil.rmtree(d, ignore_errors=True)  # keep the output small
print(open(f'{R}/versions.txt').read()); print(open(f'{R}/md5.txt').read()); print(sorted(os.listdir(R)))
'''
    out.append(('code', pkg.replace('__F___', f'{F}_').replace('__F_', F)))
    return out


def nb_json(F):
    cs = []
    for kind, src in cells(F):
        src = src.strip().replace('__PIN__', ULTRALYTICS_PIN).replace('__MD5_PRINTED__', MD5_PRINTED).replace('__MD5_MNIST__', MD5_MNIST)
        src = src.replace('__LOCAL_COUNTS__', repr(S2NB.LOCAL_COUNTS)).replace('__LOCAL_AUG__', repr(S2NB.LOCAL_AUG))
        assert not re.search(r'__(PIN|MD5_PRINTED|MD5_MNIST|LOCAL_COUNTS|LOCAL_AUG|FOLD|ALLOWED|TEST_IDS|PRESENT|EXPECT_REAL|COPIES|REAL_SHA|F_)', src), f'placeholder left in a {kind} cell'
        c = {'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True)}
        if kind == 'code': c.update(execution_count=None, outputs=[])
        cs.append(c)
    return {'cells': cs, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}


def cmd_nb(a):
    for F in 'AB':
        out = f'{HERE}/kepatihan_s3{F}.ipynb'
        with open(out, 'w') as f: json.dump(nb_json(F), f, indent=1, sort_keys=True, ensure_ascii=False); f.write('\n')
        print('written', out)


# ======================================================================================== kits
def instructions(F, parts):
    n = len(parts)
    return f"""# S3-{F} on Kaggle: what to upload and how to run (one dataset per fold)

Files in this folder ({n} zips + this file):
""" + '\n'.join(f'- {p}' for p in parts) + f"""
- INSTRUCTIONS.md (this file; do not upload)

This kit holds only the real tiles of fold {F} (training writers {"W1-W7" if F == "A" else "W8-W13"} minus the CV-A3 drops); it never contains the other fold's tiles.
ultralytics is pinned to {ULTRALYTICS_PIN} (as for S2). The kit commit is in KIT_COMMIT.txt; the notebook prints it.

## One-time: the Kaggle dataset
1. kaggle.com, Datasets, New Dataset. Name: kepatihan-s3{F.lower()}-kit.
2. Upload ALL {n} zip files of this folder (not INSTRUCTIONS.md). Create (private).

## Notebook
3. New Notebook, File, Import Notebook, choose cv/kepatihan_s3{F}.ipynb from the repository (the matching fold).
4. Settings: Accelerator = GPU T4 (the "GPU T4 x2" option; one GPU is used). Internet = On (pip only).
5. Add Input, Your Datasets, kepatihan-s3{F.lower()}-kit. Do not add any other input (the guard refuses extra images).

## Smoke run first
6. Keep QUICK_TEST = True in the first code cell. Run All (about 10 minutes). Expect: environment differences from the S2 run, "kit commit",
   "guard 1 ok / guard 2 ok / guard 3 ok", the counts table, one epoch, and results_s3{F}_quicktest.zip in the Output tab.
   A stop at "Kit problems" or an assertion in the guard means a part is missing or damaged: re-upload (Dataset, New Version).

## Full run
7. Set QUICK_TEST = False. Save Version, Save & Run All (Commit). About 1 to 2 hours; it runs without the browser.
8. Download results_s3{F}.zip from the Output tab: best.pt, last.pt, results.csv, args.yaml, tile_counts.json, md5.txt, versions.txt,
   versions_diff_vs_S2.txt, args_diff_vs_october_run.txt, KIT_COMMIT.txt, PINS.txt, real_tiles.md5.
9. Run S3-A and S3-B on the same day. Any difference in torch / CUDA / device from the S2 run is recorded and does not stop the run.
"""


def cmd_kit(a):
    F = a.fold; d = FOLDS[F]; out = os.path.expanduser(a.out or f'{DL}/kepatihan_s3{F}_kit'); kit = f'kepatihan_s3{F}_kit'
    if os.path.exists(out): sys.exit(f'{out} exists: not overwriting.')
    dirty = git('status', '--porcelain', '--', 'pipeline', 'cv').decode().strip()
    if dirty and not a.worktree: sys.exit(f'pipeline/ or cv/ differ from HEAD (commit first, the kit is built from HEAD):\n{dirty}')
    changed = git('diff', '--name-only', FROZEN_COMMIT, '--', 'pipeline').decode().split()
    if changed: sys.exit(f'pipeline/ differs from the frozen S1 commit {FROZEN_COMMIT[:7]}: {changed}')
    head = git('rev-parse', 'HEAD').decode().strip()
    if a.worktree: head = f'DRY-RUN from the uncommitted worktree on top of {head}'
    if md5_of(f'{ROOT}/best_printed.pt') != MD5_PRINTED: sys.exit('best_printed.pt: wrong md5')
    if md5_of(S2NB.SRC_MNIST) != MD5_MNIST: sys.exit('MNIST file: wrong md5')
    import csv
    man = list(csv.DictReader(open(S2NB.SRC_MANIFEST))); pdfs = sorted(os.listdir(S2NB.SRC_PDFS))
    if len(man) != 373 or sorted(r['file'] for r in man) != pdfs: sys.exit('manifest and PDF folder do not agree (373 expected)')
    present, real_lines, sha = check_fold(F)
    nbp = f'{HERE}/kepatihan_s3{F}.ipynb'
    nb_text = open(nbp).read() if a.worktree else git('show', f'HEAD:cv/kepatihan_s3{F}.ipynb').decode()
    if sha not in nb_text: sys.exit(f'the real tile set of fold {F} differs from the one the notebook was made for (sha256 {sha[:12]}...)')
    P = {1: {}, 2: {}, 3: {}}; excluded = []
    if a.worktree: members = [(os.path.relpath(os.path.join(r, f), ROOT), None) for dd in ('pipeline', 'cv') for r, _, fs in os.walk(f'{ROOT}/{dd}') for f in fs]
    else:
        with tarfile.open(fileobj=io.BytesIO(git('archive', '--format=tar', 'HEAD', 'pipeline', 'cv')), mode='r') as t:
            members = [(m.name, t.extractfile(m).read()) for m in t.getmembers() if m.isfile()]
    for name, data in members:
        if name.lower().endswith(IMG_EXT) or name.endswith('.pyc') or '__pycache__' in name: excluded.append(name); continue
        P[1][name] = data if data is not None else open(f'{ROOT}/{name}', 'rb').read()
    for rel in ('data/daftar_tulisan_CORRECTED.csv', 'assignment_new_writers.csv'):
        P[1]['data/' + os.path.basename(rel)] = git('show', f'HEAD:{rel}')
    z = zipfile.ZipFile(S2_ZIP)
    if hashlib_md5(z.read('results_s2/best.pt')) != S2_BEST_MD5: sys.exit('results_s2.zip: best.pt md5 differs from cv/S2_WEIGHTS.md')
    P[1]['reference/args_S1_kaggle_2026-10-25.yaml'] = open(S2NB.SRC_ARGS, 'rb').read()
    P[1]['reference/versions_S2.txt'] = z.read('results_s2/versions.txt'); P[1]['reference/tile_counts_S2.json'] = z.read('results_s2/tile_counts.json')
    P[1]['reference/real_tiles.md5'] = ('\n'.join(real_lines) + '\n').encode(); P[1]['reference/pseudo_stats_cva3.csv'] = open(f'{SRC_PSEUDO(F)}/pseudo_stats.csv', 'rb').read()
    P[1]['reference/SOURCES.txt'] = (f'S2 run reference files from incoming/results_s2.zip (sha256 {sha256_file(S2_ZIP)}); best.pt md5 {S2_BEST_MD5} (cv/S2_WEIGHTS.md)\n'
                                      f'real tiles from {SRC_PSEUDO(F)} made by cv/make_pseudo_labels.py under AMENDMENT_CV-A3.md; real-set sha256 {sha}\n').encode()
    P[1]['KIT_COMMIT.txt'] = (head + '\n').encode()
    P[1]['PINS.txt'] = f'ultralytics=={ULTRALYTICS_PIN}\nsource: version recorded inside results_hw/best.pt (October S1 Kaggle run); the same pin for S2, S3-A, S3-B\n'.encode()
    for f in pdfs: P[2]['data/pdfs/' + f] = os.path.join(S2NB.SRC_PDFS, f)
    P[2]['data/manifest.csv'] = S2NB.SRC_MANIFEST; P[2]['digits/digits_mnist.npz'] = S2NB.SRC_MNIST; P[3]['weights/best_printed.pt'] = f'{ROOT}/best_printed.pt'
    real_files = [(f'real/images/{x}', f'{SRC_PSEUDO(F)}/images/{x}') for x in sorted(os.listdir(f'{SRC_PSEUDO(F)}/images'))] + [(f'real/labels/{x}', f'{SRC_PSEUDO(F)}/labels/{x}') for x in sorted(os.listdir(f'{SRC_PSEUDO(F)}/labels'))]
    k, cur, size = 4, {}, 0
    for arc, path in real_files:       # chunks below 40 MB
        s = os.path.getsize(path)
        if cur and size + s > 40 * 1024 * 1024: P[k] = cur; k += 1; cur, size = {}, 0
        cur[arc] = path; size += s
    P[k] = cur
    sums = [(arc, hashlib_md5(v) if isinstance(v, bytes) else md5_of(v)) for part in P.values() for arc, v in part.items()]
    P[1]['md5sums.txt'] = ''.join(f'{m}  {arc}\n' for arc, m in sorted(sums)).encode()
    # the kit must hold nothing but the real tiles as images, and nothing of the test writers
    for part in P.values():
        for arc in part:
            if arc.lower().endswith(IMG_EXT) and not (arc.startswith('real/images/') and REAL_IMG.match(os.path.basename(arc))): sys.exit(f'image in the kit that is not a real tile: {arc}')
            if any(t in arc for t in d['test_ids']) or (re.search(r'(?<![A-Za-z0-9])W\d{1,2}P[1-3](?![0-9])', arc) and not arc.startswith('real/')): sys.exit(f'photo-like or test-writer name in the kit: {arc}')
    os.makedirs(out); names = {1: 'part1_code', 2: 'part2_data', 3: 'part3_model'}; report = []
    for i in sorted(P):
        zp = f'{out}/kepatihan_s3{F}_kit_{names.get(i, f"part{i}_real" + ("" if len(P) == 4 else str(i - 3)))}.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for arc in sorted(P[i]):
                v = P[i][arc]
                if isinstance(v, bytes): zf.writestr(f'{kit}/{arc}', v)
                else: zf.write(v, f'{kit}/{arc}')
        size = os.path.getsize(zp); report.append((os.path.basename(zp), len(P[i]), size))
        if size >= PART_LIMIT: sys.exit(f'{zp} is {size} bytes, over the 45 MB limit')
    open(f'{out}/INSTRUCTIONS.md', 'w').write(instructions(F, [r[0] for r in report])); open(f'{out}/KIT_COMMIT.txt', 'w').write(head + '\n')
    print('kit commit:', head); print('left out of the kit (images under cv/):', len(excluded), 'files')
    for n, c, s in report: print(f'  {n}: {c} files, {s / 1e6:.2f} MB')
    print('written', out)


def hashlib_md5(b): return hashlib.md5(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('nb')
    k = sub.add_parser('kit'); k.add_argument('--fold', required=True, choices=['A', 'B']); k.add_argument('--out', default=None)
    k.add_argument('--worktree', action='store_true', help='LOCAL DRY RUN ONLY: take pipeline/ and cv/ from the worktree, stamp KIT_COMMIT as DRY-RUN')
    a = ap.parse_args(); {'nb': cmd_nb, 'kit': cmd_kit}[a.cmd](a)


if __name__ == '__main__':
    main()
