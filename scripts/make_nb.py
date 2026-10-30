import nbformat as nbf, sys
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Kepatihan: fine-tune pada tulisan tangan sintetis

**Sebelum Run (panel kanan → Settings):**
1. **Accelerator = GPU T4 x2** (atau P100)
2. **Internet = On** (untuk mengunduh MNIST)
3. **Add Input → Your Datasets →** dataset berisi `kepatihan_hw_kit.zip`

Lalu klik **Save Version → Save & Run All (Commit)**. Notebook tetap jalan walau browser ditutup (sekitar 2 jam).
Hasil ada di tab **Output → `results_hw.zip`**.

Apa yang dilakukan notebook ini:
1. Membuat data cetak (seperti training awal, 1 variasi per halaman) supaya model tidak lupa notasi cetak.
2. Membuat data **tulisan tangan sintetis** dari PDF yang sama: setiap simbol digambar ulang seperti tulisan tangan
   (angka MNIST, titik, lingkaran dan lengkung buatan). Label tetap otomatis.
3. Fine-tune `best_printed.pt` (model lama) pada campuran keduanya.
4. Menguji model lama dan baru pada **21 foto tulisan tangan asli** (tidak pernah dipakai training) dan pada notasi cetak.
""")

code("""
QUICK_TEST = False   # True = uji coba kecil (~10 menit) untuk memastikan semua jalan. False = fine-tune penuh.

!pip install -q ultralytics pypdfium2
import glob, os, sys, json, shutil
import numpy as np, pandas as pd, torch
from IPython.display import Image, display
WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('work')
os.makedirs(WORK, exist_ok=True)

def assemble_kit(root, dest):
    # The kit may arrive as one zip or as several parts (kepatihan_hw_kit_part*.zip), extracted by Kaggle or not,
    # at any depth. Every folder named kepatihan_hw_kit is merged into one working copy.
    import zipfile, hashlib
    os.makedirs(dest, exist_ok=True)
    for r, d, f in os.walk(root, followlinks=True):
        for x in f:
            if x.endswith('.zip') and x.lower().startswith('kepatihan_hw_kit'):
                print('unzipping', x); zipfile.ZipFile(os.path.join(r, x)).extractall(f'{WORK}/kit_unzipped')
    n = 0
    for base in [root, f'{WORK}/kit_unzipped']:
        for r, d, f in os.walk(base, followlinks=True):
            if os.path.basename(r) == 'kepatihan_hw_kit' and not (r + '/').startswith(dest + '/'):
                shutil.copytree(r, dest, dirs_exist_ok=True); n += 1
    print('kit parts merged:', n)
    # the printed model may come from Alam's upload instead (same file, checked by md5)
    w = f'{dest}/weights/best_printed.pt'
    if not os.path.exists(w):
        for r, d, f in os.walk(root, followlinks=True):
            if 'best.pt' in f and hashlib.md5(open(os.path.join(r, 'best.pt'), 'rb').read()).hexdigest() == 'a07065a5448976291b77d40f4d91a6a7':
                os.makedirs(f'{dest}/weights', exist_ok=True); shutil.copy(os.path.join(r, 'best.pt'), w)
                print('printed model taken from', r); break
    need = {'pipeline/synth_handwriting.py': 'part1', 'data/pdfs': 'part1', 'handwriting/daftar_tulisan.csv': 'part1',
            'weights/best_printed.pt': 'part4 (atau best.pt asli dari Alam)'}
    missing = [f'{p}  -> ada di {z}' for p, z in need.items() if not os.path.exists(f'{dest}/{p}')]
    photos = len(glob.glob(f'{dest}/handwriting/photos_jpg/*.jpg'))
    if photos < 21: missing.append(f'{21 - photos} foto tulisan tangan -> ada di part2 dan part3')
    return missing

KIT = os.environ.get('KIT_DIR') or f'{WORK}/kit'
missing = [] if 'KIT_DIR' in os.environ else assemble_kit('/kaggle/input', KIT)
if missing:
    print('Isi /kaggle/input:')
    for r, d, f in list(os.walk('/kaggle/input', followlinks=True))[:15]: print('  ', r, f[:5])
    print('\\nYANG BELUM ADA:'); [print('  -', m) for m in missing]
    raise SystemExit('Kit belum lengkap. Upload file yang kurang ke dataset kepatihan-hw-kit (New Version), '
                     'lalu sambungkan ulang input notebook.')
PIPE = f'{KIT}/pipeline'; sys.path.insert(0, PIPE)
PDFS, MANIFEST = f'{KIT}/data/pdfs', f'{KIT}/data/manifest.csv'
HW, BASE = f'{KIT}/handwriting', f'{KIT}/weights/best_printed.pt'
DS_P, DS_H = f'{WORK}/ds_print', f'{WORK}/ds_hw'
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
LIMIT = '--limit 6' if QUICK_TEST else ''
print('kit:', KIT, '| pdfs:', len(os.listdir(PDFS)), '| device:', DEVICE, '| quick test:', QUICK_TEST)
""")

md("## 1. Angka tulisan tangan dari MNIST (angka 1 sampai 7)")
code("""
DIGITS = f'{WORK}/digits_mnist.npz'
try:
    import torchvision
    ds = torchvision.datasets.MNIST(f'{WORK}/mnist', train=True, download=True)
    x, y = ds.data.numpy(), ds.targets.numpy(); m = (y >= 1) & (y <= 7)
    np.savez_compressed(DIGITS, x=x[m].astype(np.uint8), y=y[m].astype(np.uint8)); SRC = 'MNIST (60k, digits 1-7)'
except Exception as e:
    print('MNIST download failed, using the 5k copy in the kit:', e)
    DIGITS, SRC = f'{KIT}/digits/digits_mlxtend_5k.npz', 'MNIST 5k subset (mlxtend)'
z = np.load(DIGITS); print(SRC, z['x'].shape, 'per digit:', np.bincount(z['y'])[1:8])
""")

md("## 2. Data cetak (1 variasi per halaman, split per lagu sama seperti training awal)")
code("!python {PIPE}/generate_dataset.py --pdf_dir {PDFS} --manifest {MANIFEST} --out {DS_P} --variants 1 {LIMIT}")

md("## 3. Data tulisan tangan sintetis (hanya lagu train dan val; lagu test tidak disentuh)")
code("!python {PIPE}/synth_handwriting.py --pdf_dir {PDFS} --manifest {MANIFEST} --digits {DIGITS} --out {DS_H} --variants 2 {LIMIT} --preview {WORK}/hw_preview")

md("## 4. Cek: kotak label harus pas di atas simbol tulisan tangan")
code("""
!python {PIPE}/check_labels.py {DS_H}/train {WORK}/check_hw.png 6 _v0_
display(Image(f'{WORK}/check_hw.png', width=1100))
prev = sorted(glob.glob(f'{WORK}/hw_preview/*.png'))
if prev: display(Image(prev[0], width=700))
""")

md("## 5. Gabungkan data cetak + tulisan tangan")
code("""
y = open(f'{DS_P}/data.yaml').read().split('\\n')
names = y[y.index('names:'):]
mix = [f'path: {WORK}', f'train: [{DS_P}/train/images, {DS_H}/train/images]', f'val: [{DS_P}/val/images, {DS_H}/val/images]',
       'nc: 28'] + names
open(f'{WORK}/mix.yaml', 'w').write('\\n'.join(mix) + '\\n')
n = lambda p: len(os.listdir(p))
print('train tiles: printed', n(f'{DS_P}/train/images'), '+ handwriting', n(f'{DS_H}/train/images'))
print('val tiles:   printed', n(f'{DS_P}/val/images'), '+ handwriting', n(f'{DS_H}/val/images'))
""")

md("""
## 6. Fine-tune dari model lama
Mulai dari `best_printed.pt`, bukan dari COCO. Learning rate kecil supaya pengetahuan cetak tidak rusak.
`fliplr=0`: angka yang dicerminkan bukan simbol yang valid. Model terbaik dipilih dengan data **val** (cetak + sintetis),
bukan dengan foto tulisan tangan asli, supaya hasil tes tetap jujur.
""")
code("""
from ultralytics import YOLO
model = YOLO(BASE)
model.train(data=f'{WORK}/mix.yaml', imgsz=640, epochs=1 if QUICK_TEST else 25, patience=8,
            batch=32 if DEVICE == 0 else 4, device=DEVICE, workers=4, fraction=0.05 if QUICK_TEST else 1.0,
            optimizer='AdamW', lr0=0.0005, warmup_epochs=1, cos_lr=True,
            fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, degrees=0.0, translate=0.1, scale=0.3,
            mosaic=1.0, close_mosaic=5, project=f'{WORK}/runs', name='hw_finetune', exist_ok=True, plots=True)
NEW = f'{WORK}/runs/hw_finetune/weights/best.pt'
""")

md("""
## 7. Tes pada 21 foto tulisan tangan ASLI
Dinilai dengan kode yang sama seperti perbandingan ChatGPT. Ditampilkan untuk semua 21 foto dan untuk penulis 5 sampai 7
saja (9 foto), supaya bisa dibandingkan dengan fine-tune pada foto asli penulis 1 sampai 4 nanti.
""")
code("""
from hw_eval import read_photos, score_folder
LIST = f'{HW}/daftar_tulisan.csv'
ids = list(pd.read_csv(LIST).ID); run_ids = ids[:3] if QUICK_TEST else ids
read_photos(BASE, f'{HW}/photos_jpg', run_ids, f'{WORK}/hw_txt_before')
read_photos(NEW, f'{HW}/photos_jpg', run_ids, f'{WORK}/hw_txt_after')
same = sum(open(f'{WORK}/hw_txt_before/{i}.txt').read() == open(f'{HW}/old_model_txt/{i}.txt').read() for i in run_ids)
print(f'check: old model reproduces the earlier outputs on {same} of {len(run_ids)} photos (expect all or nearly all)')
W57 = [i for i in ids if int(i[1]) >= 5]
rows, per = [], []
for name, folder in [('before: printed-only model', f'{WORK}/hw_txt_before'), ('after: + synthetic handwriting', f'{WORK}/hw_txt_after'),
                     ('ChatGPT (GPT-6 medium)', f'{HW}/chatgpt_answers')]:
    for subset, sel in [('all 21', None), ('writers 5-7', W57)]:
        d, s = score_folder(folder, LIST, PDFS, sel); rows.append({'system': name, 'photos': subset, **s})
        if sel is None and len(d): per.append(d.set_index('ID').SER.rename(name))
hw = pd.DataFrame(rows); hw.to_csv(f'{WORK}/hw_results.csv', index=False); display(hw.round(3))
pp = pd.concat(per, axis=1); pp.to_csv(f'{WORK}/hw_per_photo.csv'); display((pp * 100).round(1))
""")

md("## 8. Cek notasi CETAK: model baru tidak boleh jadi lebih buruk")
code("""
rows = []
for name, w in [('before', BASE), ('after', NEW)]:
    m = YOLO(w)
    for split in ['test_clean', 'test_degraded']:
        y = open(f'{DS_P}/data.yaml').read().replace('val: val/images', f'val: {split}/images')
        open(f'{WORK}/{split}.yaml', 'w').write(y)
        r = m.val(data=f'{WORK}/{split}.yaml', split='val', imgsz=640, batch=32 if DEVICE == 0 else 4, device=DEVICE, plots=False, verbose=False)
        rows.append({'model': name, 'split': split, 'mAP50': r.box.map50, 'mAP50-95': r.box.map})
tile = pd.DataFrame(rows); tile.to_csv(f'{WORK}/printed_tile_results.csv', index=False); display(tile.round(3))
""")
code("""
for name, w in [('before', BASE), ('after', NEW)]:
    !python {PIPE}/eval_sequence.py --weights {w} --gt {DS_P}/ground_truth.json --pdf_dirs {PDFS} --out {WORK}/printed_pages_{name}.csv
pg = pd.concat([pd.read_csv(f'{WORK}/printed_pages_{n}.csv').assign(model=n) for n in ['before', 'after']])
display(pg.groupby(['model', 'condition'])[['SER', 'pitch_acc', 'octave_acc', 'exact_gatra']].mean().round(4))
""")

md("## 9. Bungkus hasil (tab Output → `results_hw.zip`)")
code("""
R = f'{WORK}/results_hw'; os.makedirs(R, exist_ok=True)
for p in [NEW, f'{WORK}/runs/hw_finetune/results.csv', f'{WORK}/runs/hw_finetune/results.png', f'{WORK}/check_hw.png',
          f'{WORK}/hw_results.csv', f'{WORK}/hw_per_photo.csv', f'{WORK}/printed_tile_results.csv',
          f'{WORK}/printed_pages_before.csv', f'{WORK}/printed_pages_after.csv']:
    if os.path.exists(p): shutil.copy(p, R)
for d in ['hw_txt_before', 'hw_txt_after', 'hw_preview']:
    if os.path.isdir(f'{WORK}/{d}'): shutil.copytree(f'{WORK}/{d}', f'{R}/{d}', dirs_exist_ok=True)
open(f'{R}/settings.txt', 'w').write(f'digits: {SRC}\\nquick_test: {QUICK_TEST}\\n')
shutil.make_archive(f'{WORK}/results_hw', 'zip', R)
for d in [DS_P, DS_H, f'{WORK}/mnist', f'{WORK}/kit_unzipped', f'{WORK}/kit']: shutil.rmtree(d, ignore_errors=True)  # keep the output small
print(sorted(os.listdir(R)))
""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, sys.argv[1])
print('written', sys.argv[1])
