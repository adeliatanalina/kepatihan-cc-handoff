"""Kaggle notebook and kit for training S2 (PREREG_cv.md, AMENDMENT_CV-A1.md). Based on scripts/make_nb.py; nothing under
pipeline/ or in scripts/make_nb.py is changed.

  nb   [--out cv/kepatihan_s2.ipynb]      write the notebook (plain nbformat-4 JSON, no nbformat dependency)
  kit  [--out ~/Downloads/kepatihan_s2_kit]  build the Kaggle kit: three zips (each < 45 MB), each holding a folder
                                          kepatihan_s2_kit/, plus INSTRUCTIONS.md. Code comes from `git archive HEAD`
                                          (refuses if pipeline/ or cv/ differ from HEAD, or pipeline/ from the frozen S1 commit),
                                          KIT_COMMIT.txt holds `git rev-parse HEAD`. Image files are never put in the kit
                                          (cv/preview_cv_a1.jpg is left out); the notebook refuses to run if it finds any.

Kit layout (folder kepatihan_s2_kit/, merged from the parts in any order):
  part1_code   pipeline/  cv/  KIT_COMMIT.txt  PINS.txt  md5sums.txt  data/daftar_tulisan_CORRECTED.csv  data/assignment_new_writers.csv
               reference/args_S1_kaggle_2026-10-25.yaml
  part2_data   data/pdfs/ (373 PDFs)  data/manifest.csv  digits/digits_mnist.npz   (the MNIST file of the local count run)
  part3_model  weights/best_printed.pt  (md5 a07065a5448976291b77d40f4d91a6a7)

The same ULTRALYTICS_PIN is used for S2, S3-A and S3-B (import it from here when the S3 notebooks are made).
"""
import argparse, hashlib, io, json, os, subprocess, sys, tarfile, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DL = os.path.expanduser('~/Downloads')

# Version recorded inside the October S1 checkpoint (Kaggle run of 25 Oct 2026): torch.load(results_hw/best.pt)['version'].
ULTRALYTICS_PIN = '8.4.189'
FROZEN_COMMIT = '76230cbab2778794c285d834860b59ffa8b18706'
MD5_PRINTED, MD5_MNIST = 'a07065a5448976291b77d40f4d91a6a7', '37502edc69b7a123569afd51eed2b912'
LOCAL_COUNTS = {'printed train': 2971, 'printed val': 772, 'synthetic hw train (S2)': 6074, 'synthetic hw val (S2)': 350,
                'upside-down train': 617, 'S2 train total': 9662}  # AMENDMENT_CV-A1.md, section 7
LOCAL_AUG = {'train': {'pages': 594, 'show': 170, 'scrib_pages': 152}, 'val': {'pages': 37, 'show': 17, 'scrib_pages': 11}, 'upside_down_pages': 45}
SRC_PDFS, SRC_MANIFEST = f'{DL}/kepatihan_finetune_files/kepatihan_kit/data/pdfs', f'{DL}/kepatihan_finetune_files/kepatihan_kit/data/manifest.csv'
SRC_MNIST, SRC_ARGS = f'{DL}/results/digits_mnist.npz', f'{DL}/results/runs/hw_finetune/args.yaml'
IMG_EXT = ('.jpg', '.jpeg', '.png', '.heic', '.heif', '.gif', '.bmp', '.tif', '.tiff', '.webp')
PART_LIMIT = 45 * 1024 * 1024

# ======================================================================================== notebook
C = []
md = lambda s: C.append(('markdown', s))
code = lambda s: C.append(('code', s))

md(r'''
# Kepatihan S2: fine-tune on printed + synthetic handwriting with show-through, scribbles and upside-down pages

Writer cross-validation, system **S2** (PREREG_cv.md, AMENDMENT_CV-A1.md). S2 never sees a real photo, and nothing is scored here.

**Before Run (right panel, Settings):**
1. **Accelerator = GPU T4** (the "T4 x2" option; one GPU is used, as in the October run)
2. **Internet = On** (pip installs `ultralytics==''' + ULTRALYTICS_PIN + r'''` and `pypdfium2`; MNIST comes from the kit, nothing else is downloaded)
3. **Add Input, Your Datasets:** the dataset holding the three `kepatihan_s2_kit_part*.zip` files

First run with `QUICK_TEST = True` (smoke run, about 10 minutes, output `results_s2_quicktest.zip`). Then set `QUICK_TEST = False`
and click **Save Version, Save & Run All (Commit)**. The full run keeps going if the browser is closed. Result: **Output tab, `results_s2.zip`**.

What the notebook does:
1. Assembles the kit, prints its git commit, checks md5 of `best_printed.pt`, MNIST and every kit file.
2. Checks that no real photo can be in the data.
3. Builds the data exactly as AMENDMENT_CV-A1: printed (`generate_dataset.py --variants 1`, seed 0), synthetic handwriting with
   show-through and scribbles, and upside-down pages (`cv/synth_s2.py`, seed 1); train and val songs only.
4. Prints tile counts per data type and compares them with the local counts of the amendment (differences are reported, never fatal).
5. Trains with the exact `model.train` arguments of PREREG_cv.md, starting from `best_printed.pt`.
6. Packs `best.pt`, `last.pt`, `results.csv`, `args.yaml`, tile counts, md5 and versions into the results zip.
''')

code(r'''
QUICK_TEST = False         # True = smoke run (a few songs, 1 epoch). False = the full S2 training.
STOP_BEFORE_TRAIN = False  # only for the local dry run; leave False on Kaggle
ULTRALYTICS_PIN = '__PIN__'  # version recorded in the October S1 checkpoint; the SAME pin for S2, S3-A and S3-B

import datetime, glob, hashlib, importlib.metadata as im, json, os, re, shutil, subprocess, sys, zipfile
ON_KAGGLE = os.path.isdir('/kaggle/working')
if ON_KAGGLE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'ultralytics=={ULTRALYTICS_PIN}', 'pypdfium2'], check=True)
import numpy as np, pandas as pd, torch, cv2, ultralytics
if ultralytics.__version__ != ULTRALYTICS_PIN:
    msg = f'ultralytics {ultralytics.__version__} is installed, the pin is {ULTRALYTICS_PIN}'
    if ON_KAGGLE: raise SystemExit(msg)
    print('WARNING (not on Kaggle):', msg)
WORK = '/kaggle/working' if ON_KAGGLE else os.path.abspath('work')
INPUT_ROOT = '/kaggle/input'
os.makedirs(WORK, exist_ok=True)
KIT, KIT_EXTRA = f'{WORK}/kit', f'{WORK}/kit_unzipped'
EXPECT_MD5 = {'weights/best_printed.pt': '__MD5_PRINTED__', 'digits/digits_mnist.npz': '__MD5_MNIST__'}

def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def assemble_kit(root, dest):
    # The kit may arrive as one zip or as several parts (kepatihan_s2_kit_part*.zip), extracted by Kaggle or not, at any depth.
    # Every folder named kepatihan_s2_kit is merged into one working copy.
    os.makedirs(dest, exist_ok=True)
    for r, d, f in os.walk(root, followlinks=True):
        for x in f:
            if x.endswith('.zip') and x.lower().startswith('kepatihan_s2_kit'):
                print('unzipping', x); zipfile.ZipFile(os.path.join(r, x)).extractall(KIT_EXTRA)
    n = 0
    for base in [root, KIT_EXTRA]:
        for r, d, f in os.walk(base, followlinks=True):
            if os.path.basename(r) == 'kepatihan_s2_kit' and not (r + '/').startswith(dest + '/'):
                shutil.copytree(r, dest, dirs_exist_ok=True); n += 1
    print('kit parts merged:', n)

assemble_kit(INPUT_ROOT, KIT)
problems = []
if not os.path.exists(f'{KIT}/md5sums.txt'): problems.append('md5sums.txt missing: part1_code is not in the input')
else:
    for line in open(f'{KIT}/md5sums.txt').read().splitlines():
        if not line.strip(): continue
        want, rel = line.split('  ', 1)
        if not os.path.exists(f'{KIT}/{rel}'): problems.append(f'missing: {rel}')
        elif md5(f'{KIT}/{rel}') != want: problems.append(f'md5 differs: {rel}')
for rel, want in EXPECT_MD5.items():
    got = md5(f'{KIT}/{rel}') if os.path.exists(f'{KIT}/{rel}') else None
    if got != want: problems.append(f'{rel}: md5 {got}, expected {want}')
if problems:
    print('Kit problems:'); [print('  -', p) for p in problems[:30]]
    raise SystemExit('The kit is incomplete or damaged. Upload the missing / damaged part to the dataset (New Version) and reconnect the input.')
KIT_COMMIT = open(f'{KIT}/KIT_COMMIT.txt').read().strip()
print('kit commit:', KIT_COMMIT)
print('best_printed.pt md5:', md5(f'{KIT}/weights/best_printed.pt'), '(expected __MD5_PRINTED__)')
print('MNIST file md5:', md5(f'{KIT}/digits/digits_mnist.npz'), '(expected __MD5_MNIST__)')
print('kit files verified against md5sums.txt:', sum(1 for l in open(f'{KIT}/md5sums.txt') if l.strip()))
''')

md(r'''
## 2. No real photo can be in the data
S2 never sees a real photo. Tiles are rendered from the source PDFs by code, so the guard is on the inputs and on the output:
(1) the kit and every Kaggle input contain **no image file at all** and nothing named like a photo (`W<n>P<n>`); (2) the songs of all 39
photos are **test** songs in the manifest, and test songs are never rendered for training. The same guard checks the tile names after the build.
''')

code(r'''
IMG_EXT = ('.jpg', '.jpeg', '.png', '.heic', '.heif', '.gif', '.bmp', '.tif', '.tiff', '.webp')
PHOTO_NAME = re.compile(r'(?<![A-Za-z0-9])W\d{1,2}P[1-3](?![0-9])', re.I)
def scan_images(root):
    hits = []
    for r, d, f in os.walk(root, followlinks=True):
        for x in f + d:
            if os.path.splitext(x)[1].lower() in IMG_EXT or PHOTO_NAME.search(x): hits.append(os.path.join(r, x))
    return hits
hits = [h for root in (INPUT_ROOT, KIT, KIT_EXTRA) if os.path.isdir(root) for h in scan_images(root)]
assert not hits, f'image files or photo-like names found in the kit or inputs (S2 must not see a real photo): {hits[:10]}'
PDFS, MANIFEST, DIGITS, BASE = f'{KIT}/data/pdfs', f'{KIT}/data/manifest.csv', f'{KIT}/digits/digits_mnist.npz', f'{KIT}/weights/best_printed.pt'
man = pd.read_csv(MANIFEST); split_of = dict(zip(man.file, man.split))
photo_rows = pd.concat([pd.read_csv(f'{KIT}/data/daftar_tulisan_CORRECTED.csv'), pd.read_csv(f'{KIT}/data/assignment_new_writers.csv')])
PHOTO_IDS = set(photo_rows.ID); photo_songs = set(photo_rows.file)
assert len(PHOTO_IDS) == 39, len(PHOTO_IDS)
assert all(split_of.get(f) == 'test' for f in photo_songs), {f: split_of.get(f) for f in photo_songs if split_of.get(f) != 'test'}
print(f'guard 1 ok: no image file and no photo-like name in the kit or the inputs; guard 2 ok: the {len(photo_songs)} songs of the 39 photos are all test songs')
print('manifest:', dict(man.split.value_counts()), '| PDFs in kit:', len(os.listdir(PDFS)))
''')

md(r'''
## 3. Data, exactly as AMENDMENT_CV-A1
Printed data: `generate_dataset.py --variants 1` (seed 0 by default, as in the October run); its test renders are deleted at once (never used).
Synthetic handwriting + show-through + scribbles + upside-down pages: `cv/synth_s2.py` (base seed 1, new additions on independent child streams of seed 1).
''')

code(r'''
PIPE = f'{KIT}/pipeline'; sys.path.insert(0, PIPE); sys.path.insert(0, f'{KIT}/cv')
DS_P, DS_H, DS_UD = f'{WORK}/ds_print', f'{WORK}/ds_hw_s2', f'{WORK}/ds_ud'
LIMIT = 6 if QUICK_TEST else 0
cmd = [sys.executable, f'{PIPE}/generate_dataset.py', '--pdf_dir', PDFS, '--manifest', MANIFEST, '--out', DS_P, '--variants', '1'] + (['--limit', str(LIMIT)] if LIMIT else [])
print(' '.join(cmd)); subprocess.run(cmd, check=True)
for d in glob.glob(f'{DS_P}/test*'): shutil.rmtree(d)   # test renders are written by generate_dataset.py; S2 never uses them
import synth_s2 as S2
print('A1 values:', json.dumps(S2.A1))
synth_res = S2.run_synth(DS_H, DS_UD, pdf_dir=PDFS, manifest=MANIFEST, digits_path=DIGITS, limit=LIMIT)
''')

md("## 4. Tile counts per data type, and the check that nothing but train / val songs is in the data")
code(r'''
n = lambda p: len(os.listdir(p)) if os.path.isdir(p) else 0
counts = {'printed train': n(f'{DS_P}/train/images'), 'printed val': n(f'{DS_P}/val/images'),
          'synthetic hw train (S2)': n(f'{DS_H}/train/images'), 'synthetic hw val (S2)': n(f'{DS_H}/val/images'),
          'upside-down train': n(f'{DS_UD}/train/images')}
counts['S2 train total'] = counts['printed train'] + counts['synthetic hw train (S2)'] + counts['upside-down train']
LOCAL = __LOCAL_COUNTS__
LOCAL_AUG = __LOCAL_AUG__
print(f'{"data type":<28}{"this run":>10}{"local":>10}{"difference":>12}')
for k, v in counts.items(): print(f'{k:<28}{v:>10}{LOCAL[k]:>10}{v - LOCAL[k]:>+12}')
print(f'upside-down share of S2 train tiles: {counts["upside-down train"] / counts["S2 train total"]:.1%}')
aug = synth_res['augmented']; ud = synth_res.get('upside_down', {})
print('augmented synthetic pages (this run / local): ' + ', '.join(f'{s}: show-through {aug[s]["show"]}/{LOCAL_AUG[s]["show"]} of {aug[s]["pages"]}/{LOCAL_AUG[s]["pages"]}, scribbles {aug[s]["scrib_pages"]}/{LOCAL_AUG[s]["scrib_pages"]}' for s in ('train', 'val')) + f'; upside-down pages {ud.get("pages")}/{LOCAL_AUG["upside_down_pages"]}')
if QUICK_TEST: print('QUICK_TEST: the counts are not comparable with the local full run')
elif counts != LOCAL: print('NOTE: small differences from the local counts are expected and acceptable (AMENDMENT_CV-A1.md, section 8); the S3 copy counts stay fixed')

# the output guard: every tile belongs to a train / val song of the right split, no test song, no photo id; upside-down labels are empty
stem = lambda f: os.path.splitext(f)[0].replace(' ', '_')
allowed = {s: {stem(f) for f in man[man.split == s].file} for s in ('train', 'val')}
test_stems = {stem(f) for f in man[man.split == 'test'].file}
pat = re.compile(r'^(?:hw_|ud_printed_|ud_synthetic_)?(.+)_p(\d+)_(?:v\d+_)?t\d+\.jpg$')
bad, seen = [], 0
for ds, s in [(DS_P, 'train'), (DS_P, 'val'), (DS_H, 'train'), (DS_H, 'val'), (DS_UD, 'train')]:
    for x in os.listdir(f'{ds}/{s}/images'):
        seen += 1; m = pat.match(x)
        if not m or m.group(1) not in allowed[s] or m.group(1) in test_stems or any(i in x for i in PHOTO_IDS): bad.append(f'{ds}/{s}/{x}')
assert not bad, f'{len(bad)} tiles are not from train / val songs of their split: {bad[:5]}'
assert not glob.glob(f'{DS_P}/test*') and not os.path.exists(f'{DS_UD}/val') and not os.path.exists(f'{DS_H}/test')
assert all(os.path.getsize(f'{DS_UD}/train/labels/{x}') == 0 for x in os.listdir(f'{DS_UD}/train/labels')), 'upside-down labels must be empty'
print(f'guard 3 ok: all {seen} tiles come from train / val songs of their own split (no test song, no photo id); upside-down label files are empty')

y = open(f'{DS_P}/data.yaml').read().split('\n'); names = y[y.index('names:'):]
mix = [f'path: {WORK}', f'train: [{DS_P}/train/images, {DS_H}/train/images, {DS_UD}/train/images]', f'val: [{DS_P}/val/images, {DS_H}/val/images]', 'nc: 28'] + names
open(f'{WORK}/mix.yaml', 'w').write('\n'.join(mix) + '\n')
if STOP_BEFORE_TRAIN: raise SystemExit('stopped before training (local dry run)')
''')

md(r'''
## 5. Train: the exact `model.train` arguments of PREREG_cv.md, from `best_printed.pt`
(not from S1, not from COCO). Validation = printed val + synthetic val tiles; no real photo is used. The best epoch is chosen on val.
QUICK_TEST changes only `epochs` and `fraction`.
''')
code(r'''
from ultralytics import YOLO
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
if not QUICK_TEST and DEVICE != 0: raise SystemExit('The full run needs a GPU: set the Accelerator to GPU T4 (Settings).')
model = YOLO(BASE)
model.train(data=f'{WORK}/mix.yaml', imgsz=640, epochs=1 if QUICK_TEST else 25, patience=8,
            batch=32 if DEVICE == 0 else 4, device=DEVICE, workers=4, fraction=0.05 if QUICK_TEST else 1.0,
            optimizer='AdamW', lr0=0.0005, warmup_epochs=1, cos_lr=True,
            fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.3,
            mosaic=1.0, close_mosaic=5, project=f'{WORK}/runs', name='s2_train', exist_ok=True, plots=True)
RUN = f'{WORK}/runs/s2_train'
''')

md("## 6. Results zip (Output tab: `results_s2.zip`; `results_s2_quicktest.zip` for the smoke run)")
code(r'''
import yaml
RUN = f'{WORK}/runs/s2_train'; TAG = 's2_quicktest' if QUICK_TEST else 's2'
R = f'{WORK}/results_{TAG}'; shutil.rmtree(R, ignore_errors=True); os.makedirs(R)
for src, dst in [(f'{RUN}/weights/best.pt', 'best.pt'), (f'{RUN}/weights/last.pt', 'last.pt'), (f'{RUN}/results.csv', 'results.csv'),
                 (f'{RUN}/args.yaml', 'args.yaml'), (f'{RUN}/results.png', 'results.png'), (f'{KIT}/KIT_COMMIT.txt', 'KIT_COMMIT.txt'), (f'{KIT}/PINS.txt', 'PINS.txt')]:
    if os.path.exists(src): shutil.copy(src, f'{R}/{dst}')
    else: print('missing (not copied):', src)
# same settings as the October run? every difference of args.yaml against that run, apart from paths / names
ref = yaml.safe_load(open(f'{KIT}/reference/args_S1_kaggle_2026-10-25.yaml')); new = yaml.safe_load(open(f'{RUN}/args.yaml')) if os.path.exists(f'{RUN}/args.yaml') else {}
SKIP = {'model', 'data', 'project', 'name', 'save_dir'}
diff = [f'{k}: October run {ref.get(k)!r}, this run {new.get(k)!r}' for k in sorted(set(ref) | set(new)) if k not in SKIP and ref.get(k) != new.get(k)]
open(f'{R}/args_diff_vs_october_run.txt', 'w').write('\n'.join(diff) + ('\n' if diff else '(no differences apart from model / data / project / name / save_dir)\n'))
print('args.yaml differences against the October run:', diff or 'none')
json.dump({'quick_test': QUICK_TEST, 'tile_counts': counts, 'local_counts': LOCAL, 'difference': {k: counts[k] - LOCAL[k] for k in counts},
           'augmented_pages': synth_res['augmented'], 'upside_down': synth_res.get('upside_down'), 'A1': S2.A1, 'kit_commit': KIT_COMMIT},
          open(f'{R}/tile_counts.json', 'w'), indent=1)
lines = [f'{md5(f"{R}/{x}")}  {x}' for x in ('best.pt', 'last.pt') if os.path.exists(f'{R}/{x}')]
lines += [f'{md5(BASE)}  best_printed.pt (start weights)', f'{md5(DIGITS)}  digits_mnist.npz']
open(f'{R}/md5.txt', 'w').write('\n'.join(lines) + '\n')
dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
open(f'{R}/versions.txt', 'w').write('\n'.join([f'ultralytics {ultralytics.__version__} (pin {ULTRALYTICS_PIN})', f'torch {torch.__version__}', f'cuda {torch.version.cuda}',
    f'cudnn {torch.backends.cudnn.version()}', f'device {dev}', f'python {sys.version.split()[0]}', f'numpy {np.__version__}', f'pandas {pd.__version__}', f'opencv {cv2.__version__}',
    f'pypdfium2 {im.version("pypdfium2")}', f'pyyaml {yaml.__version__}', f'time_utc {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S}']) + '\n')
open(f'{R}/settings.txt', 'w').write(f'quick_test: {QUICK_TEST}\nkit_commit: {KIT_COMMIT}\nultralytics_pin: {ULTRALYTICS_PIN}\n')
shutil.make_archive(f'{WORK}/results_{TAG}', 'zip', R)
for d in [DS_P, DS_H, DS_UD, KIT, KIT_EXTRA]: shutil.rmtree(d, ignore_errors=True)  # keep the output small
print(open(f'{R}/versions.txt').read()); print(open(f'{R}/md5.txt').read()); print(sorted(os.listdir(R)))
''')


def nb_json():
    cells = []
    for kind, src in C:
        src = src.strip().replace('__PIN__', ULTRALYTICS_PIN).replace('__MD5_PRINTED__', MD5_PRINTED).replace('__MD5_MNIST__', MD5_MNIST)
        src = src.replace('__LOCAL_COUNTS__', repr(LOCAL_COUNTS)).replace('__LOCAL_AUG__', repr(LOCAL_AUG))
        c = {'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True)}
        if kind == 'code': c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                         'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}


def cmd_nb(a):
    nb = nb_json()
    with open(a.out, 'w') as f: json.dump(nb, f, indent=1, sort_keys=True, ensure_ascii=False); f.write('\n')
    print('written', a.out, f'({sum(c["cell_type"] == "code" for c in nb["cells"])} code cells)')


# ======================================================================================== kit
INSTRUCTIONS = f"""# S2 on Kaggle: what to upload and how to run

Files in this folder:
- kepatihan_s2_kit_part1_code.zip   (code, md5 list, commit, pin)
- kepatihan_s2_kit_part2_data.zip   (373 PDFs, manifest, MNIST)
- kepatihan_s2_kit_part3_model.zip  (best_printed.pt)
- INSTRUCTIONS.md (this file; do not upload)

Kit commit: see KIT_COMMIT.txt inside part 1; the notebook prints it. ultralytics is pinned to {ULTRALYTICS_PIN}
(the version recorded in the October S1 checkpoint); use the same pin for S3-A and S3-B.

## One-time: the Kaggle dataset
1. kaggle.com, Datasets, New Dataset. Name: kepatihan-s2-kit.
2. Upload the THREE zip files (not INSTRUCTIONS.md). Create (private).

## Notebook
3. New Notebook, File, Import Notebook, choose cv/kepatihan_s2.ipynb from the repository.
4. Right panel, Settings: Accelerator = GPU T4 (the "GPU T4 x2" option; one GPU is used). Internet = On (pip only).
5. Add Input, Your Datasets, kepatihan-s2-kit.

## Smoke run first
6. In the first code cell keep QUICK_TEST = True. Run All (about 10 minutes).
   Expect: "kit commit: ...", md5 lines, "guard 1 ok ... guard 2 ok ... guard 3 ok", a counts table, one epoch of training,
   and results_s2_quicktest.zip in the Output tab. The counts differ from the local ones in a smoke run; that is normal.
   If a cell stops with "Kit problems", upload the missing or damaged part (Dataset, New Version) and reconnect the input.

## Full run
7. Set QUICK_TEST = False. Save Version, Save & Run All (Commit). Leave it; it runs without the browser (about 1 to 2 hours).
8. When it is finished: Output tab, download results_s2.zip. It holds best.pt, last.pt, results.csv, args.yaml, tile_counts.json,
   md5.txt, versions.txt (ultralytics, torch, CUDA), args_diff_vs_october_run.txt, KIT_COMMIT.txt.
9. Give results_s2.zip back; the md5 of best.pt is recorded in the repository before S2 reads any photo.
"""


def git(*args, **kw):
    r = subprocess.run(['git', '-C', ROOT, *args], capture_output=True, **kw)
    if r.returncode: sys.exit(f'git {" ".join(args)} failed: {r.stderr.decode()[:300]}')
    return r.stdout


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def cmd_kit(a):
    out = os.path.expanduser(a.out)
    if os.path.exists(out): sys.exit(f'{out} exists: not overwriting.')
    dirty = git('status', '--porcelain', '--', 'pipeline', 'cv').decode().strip()
    if dirty and not a.worktree: sys.exit(f'pipeline/ or cv/ differ from HEAD (commit first, the kit is built from HEAD):\n{dirty}')
    changed = git('diff', '--name-only', FROZEN_COMMIT, '--', 'pipeline').decode().split()
    if changed: sys.exit(f'pipeline/ differs from the frozen S1 commit {FROZEN_COMMIT[:7]}: {changed}')
    head = git('rev-parse', 'HEAD').decode().strip()
    if a.worktree: head = f'DRY-RUN from the uncommitted worktree on top of {head}'  # local dry-run kit only, never the real kit
    if md5_of(f'{ROOT}/best_printed.pt') != MD5_PRINTED: sys.exit('best_printed.pt: wrong md5')
    if md5_of(SRC_MNIST) != MD5_MNIST: sys.exit('MNIST file: wrong md5')
    import csv
    man = list(csv.DictReader(open(SRC_MANIFEST))); pdfs = sorted(os.listdir(SRC_PDFS))
    if len(man) != 373 or sorted(r['file'] for r in man) != pdfs: sys.exit('manifest and PDF folder do not agree (373 expected)')
    # file lists: arcname -> bytes | path
    P = {1: {}, 2: {}, 3: {}}; excluded = []
    if a.worktree: members = [(os.path.relpath(os.path.join(r, f), ROOT), None) for d in ('pipeline', 'cv') for r, _, fs in os.walk(f'{ROOT}/{d}') for f in fs]
    else:
        with tarfile.open(fileobj=io.BytesIO(git('archive', '--format=tar', 'HEAD', 'pipeline', 'cv')), mode='r') as t:
            members = [(m.name, t.extractfile(m).read()) for m in t.getmembers() if m.isfile()]
    for name, data in members:
        if name.lower().endswith(IMG_EXT) or name.endswith('.pyc') or '__pycache__' in name: excluded.append(name); continue
        P[1][name] = data if data is not None else open(f'{ROOT}/{name}', 'rb').read()
    for rel in ('data/daftar_tulisan_CORRECTED.csv', 'assignment_new_writers.csv'):
        P[1]['data/' + os.path.basename(rel)] = git('show', f'HEAD:{rel}')
    P[1]['reference/args_S1_kaggle_2026-10-25.yaml'] = open(SRC_ARGS, 'rb').read()
    P[1]['KIT_COMMIT.txt'] = (head + '\n').encode()
    P[1]['PINS.txt'] = f'ultralytics=={ULTRALYTICS_PIN}\nsource: version recorded inside results_hw/best.pt (October S1 Kaggle run)\nuse the same pin for S2, S3-A, S3-B\n'.encode()
    for f in pdfs: P[2]['data/pdfs/' + f] = os.path.join(SRC_PDFS, f)
    P[2]['data/manifest.csv'] = SRC_MANIFEST; P[2]['digits/digits_mnist.npz'] = SRC_MNIST; P[3]['weights/best_printed.pt'] = f'{ROOT}/best_printed.pt'
    sums = []
    for part in P.values():
        for arc, v in part.items(): sums.append((arc, hashlib.md5(v).hexdigest() if isinstance(v, bytes) else md5_of(v)))
    P[1]['md5sums.txt'] = ''.join(f'{m}  {arc}\n' for arc, m in sorted(sums)).encode()
    bad_img = [arc for part in P.values() for arc in part if arc.lower().endswith(IMG_EXT)]
    if bad_img: sys.exit(f'image files in the kit: {bad_img}')
    os.makedirs(out); names = {1: 'part1_code', 2: 'part2_data', 3: 'part3_model'}; report = []
    for k, part in P.items():
        zp = f'{out}/kepatihan_s2_kit_{names[k]}.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for arc in sorted(part):
                v = part[arc]
                if isinstance(v, bytes): z.writestr(f'kepatihan_s2_kit/{arc}', v)
                else: z.write(v, f'kepatihan_s2_kit/{arc}')
        size = os.path.getsize(zp); report.append((os.path.basename(zp), len(part), size))
        if size >= PART_LIMIT: sys.exit(f'{zp} is {size} bytes, over the 45 MB limit')
    open(f'{out}/INSTRUCTIONS.md', 'w').write(INSTRUCTIONS); open(f'{out}/KIT_COMMIT.txt', 'w').write(head + '\n')
    print('kit commit:', head); print('left out of the kit (never images):', excluded or 'nothing')
    for n, c, s in report: print(f'  {n}: {c} files, {s / 1e6:.2f} MB')
    print('written', out)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('nb'); n.add_argument('--out', default=f'{HERE}/kepatihan_s2.ipynb')
    k = sub.add_parser('kit'); k.add_argument('--out', default=f'{DL}/kepatihan_s2_kit')
    k.add_argument('--worktree', action='store_true', help='LOCAL DRY RUN ONLY: take pipeline/ and cv/ from the worktree (uncommitted), stamp KIT_COMMIT as DRY-RUN')
    a = ap.parse_args(); {'nb': cmd_nb, 'kit': cmd_kit}[a.cmd](a)


if __name__ == '__main__':
    main()
