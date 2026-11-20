"""S2 training data for the writer cross-validation (PREREG_cv.md, values fixed in AMENDMENT_CV-A1.md).

Wraps pipeline/synth_handwriting.py WITHOUT changing anything under pipeline/ (S1 stays frozen at 76230cb):
  - the page loop is the loop of synth_handwriting.main, and the base random stream (seed 1) is consumed in exactly
    the same order, so with the additions switched off the output is byte-identical to pipeline/synth_handwriting.py
    (selftest), i.e. the synthetic data S1 was trained on;
  - two hooks sit between synth_page() and the photo degradation (geometric / photometric), on train AND val pages:
      show-through  another page of the SAME split (printed render or synthetic handwriting, 50 / 50), resized to the
                    page, mirrored horizontally, Gaussian-blurred, multiplied faintly into the page; no labels
      scribbles     1-4 unlabelled pen strokes / cross-outs (a pen digit struck through) / eraser smudges, placed near
                    the notation; the INK box plus a margin of 0.25 x median digit height never touches a label box
  - upside-down pages (train only): notation pages, printed (clean, as the Kaggle printed train data) and synthetic
    handwriting (degraded like the rest), rotated 180 degrees, every 640 px tile kept with an EMPTY label file
    (write_tiles would keep only 10% of label-less tiles).
New randomness: seed 1, as independent child streams (SeedSequence(1).spawn): show-through, scribbles, upside-down,
real-photo copies (S3, used by cv/make_pseudo_labels.py), preview. Base data keeps its Kaggle seeds (printed:
generate_dataset seed 0; synthetic handwriting: seed 1).

Commands:
  synth     --out DS_HW_S2 [--ud_out DS_UD] [--limit N]      the S2 synthetic handwriting (+ upside-down) data
  count     --out DIR                                         full local run: printed (pipeline/generate_dataset.py,
                                                              unchanged, --variants 1, seed 0) + synth + upside-down,
                                                              tile counts per data type, S3 copy count per fold
  preview   --out IMAGE.jpg [--pages DIR]                     contact sheet: 12 augmented synthetic pages + 3 upside-down
  selftest                                                    mechanics checks
"""
import argparse, csv, json, math, os, shutil, subprocess, sys, tempfile
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))  # import only; nothing under pipeline/ is edited
import synth_handwriting as SH
from synth_handwriting import synth_page, NOTE_DIGITS
from generate_dataset import render, geometric, photometric, write_tiles, tiles_for
from extract import extract_pdf

DL = os.path.expanduser('~/Downloads')
KIT = f'{DL}/kepatihan_finetune_files/kepatihan_kit/data'
PDFS, MANIFEST, DIGITS = f'{KIT}/pdfs', f'{KIT}/manifest.csv', f'{DL}/results/digits_mnist.npz'

# ------------------------------------------------------------------ AMENDMENT CV-A1 values (one place)
A1 = dict(p_show=0.30, show_alpha=(0.08, 0.25), show_sigma=(1.0, 3.0), show_printed=0.5,
          p_scrib=0.30, scrib_n=(1, 4), scrib_margin=0.25, scrib_region=2.0, scrib_tries=50,
          scrib_kinds=('stroke', 'crossout', 'smudge'), scrib_p=(0.5, 0.3, 0.2), stroke_w=(2.5, 5.0), stroke_h=(0.2, 1.0), smudge_opacity=(0.15, 0.4), smudge_sigma=(2.0, 5.0),
          ud_share=0.05, ud_printed=1 / 3,
          real_share=0.15, real_digit_px=20.0, real_scale=(0.8, 1.2), real_rot=(-2.0, 2.0), real_brightness=(-0.10, 0.10), real_contrast=(0.8, 1.2),
          seed=1)
STREAMS = ('show', 'scrib', 'ud', 'real', 'preview')


def streams(seed=A1['seed']):
    """Independent generators derived from one seed (separate default_rng(1) generators would draw the same numbers)."""
    return {k: np.random.default_rng(s) for k, s in zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS)))}


class Pages:
    """extract_pdf once per file."""
    def __init__(self, pdf_dir): self.pdf_dir, self.c = pdf_dir, {}
    def __call__(self, f):
        if f not in self.c: self.c[f] = extract_pdf(os.path.join(self.pdf_dir, f))[0]
        return self.c[f]


# ------------------------------------------------------------------ show-through
def show_through(page, src, rng):
    """page, src: uint8 grey, white paper. src is resized to the page, mirrored, blurred and multiplied in faintly."""
    src = cv2.resize(src, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_AREA)[:, ::-1]
    ink = 1 - cv2.GaussianBlur(src.astype(np.float32) / 255, (0, 0), rng.uniform(*A1['show_sigma']))
    return np.clip(page.astype(np.float32) * (1 - rng.uniform(*A1['show_alpha']) * ink), 0, 255).astype(np.uint8)


def source_page(files, cur, pages, pdf_dir, rng, digits):
    """A random other page of the same split: printed render or synthetic handwriting (50 / 50)."""
    others = [f for f in files if f != cur] or files
    for _ in range(20):
        f = others[rng.integers(len(others))]; ps = [p for p in pages(f) if p['symbols']]
        if ps: break
    p = ps[rng.integers(len(ps))]; dpi = float(rng.uniform(130, 230)); pdf = os.path.join(pdf_dir, f)
    if rng.random() < A1['show_printed']: return render(pdf, p['page'], dpi)
    return synth_page(pdf, p, dpi, rng, digits)[0]


# ------------------------------------------------------------------ scribbles
def _smooth(p, it=2):
    for _ in range(it):
        q, r = 0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], np.stack([q, r], 1).reshape(-1, 2), p[-1:]])
    return p


def _wobbly(rng, x0, x1, ymin, ymax, n):
    xs = np.linspace(x0, x1, n) + rng.normal(0, 0.05 * (x1 - x0), n)
    return _smooth(np.stack([xs, rng.uniform(ymin, ymax, n)], 1))


def draw_stroke(rng, hd, th):
    """A long, flat, wavy pen line: 2.5-5 digit heights wide, at most 1 high, 4-7 control points, never vertical.
    (Short strokes, vertical strokes and single humps look like a handwritten 1, a garis or a kenong / kempul arc,
    and an unlabelled look-alike would teach the model to miss the real symbol.)"""
    w, h, pad = rng.uniform(*A1['stroke_w']) * hd, rng.uniform(*A1['stroke_h']) * hd, 2 * th
    W, H = w + 2 * pad, h + 2 * pad; c = SH._blank(W, H)
    SH._poly(c, _wobbly(rng, pad, pad + w, pad, pad + h, int(rng.integers(4, 8))), th)
    return SH._down(c, W, H)


def draw_crossout(rng, hd, th, wr):
    """A pen digit 2-7 obliterated by 2-3 strike lines or a zigzag. Never a 1: a struck-through 1 is a '+', which is
    how a kethuk is drawn."""
    d = int(rng.choice([k for k in sorted(wr.samples) if k >= 2])); g = SH.mnist_glyph(rng, wr, d, th)
    gh = hd * wr.size * rng.uniform(0.92, 1.08); gw = max(2.0, gh * g.shape[1] / max(1, g.shape[0]) * rng.uniform(0.85, 1.2))
    W, H = max(gw, 0.6 * gh) * 1.8 + 2 * th, gh * 1.6
    a = SH.place_glyph(rng, g, W, H, W / 2, H / 2, gh, gw, wr.slant, rng.uniform(-6, 6))
    c = SH._blank(W, H)
    if rng.random() < 0.5:  # 2-3 strike lines across the digit
        for _ in range(int(rng.integers(2, 4))):
            y0 = rng.uniform(0.25, 0.75) * H; y1 = np.clip(y0 + rng.uniform(-0.3, 0.3) * H, th, H - th)
            SH._poly(c, [(rng.uniform(0, 0.15) * W + th, y0), (rng.uniform(0.85, 1.0) * W - th, y1)], th)
    else:  # zigzag over the digit
        k = int(rng.integers(5, 10)); xs = np.linspace(0.12 * W, 0.88 * W, k) + rng.normal(0, 0.02 * W, k)
        ys = np.where(np.arange(k) % 2 == 0, rng.uniform(0.12, 0.3, k), rng.uniform(0.7, 0.88, k)) * H
        SH._poly(c, np.stack([xs, ys], 1), th)
    return np.maximum(a, SH._down(c, W, H))


def draw_smudge(rng, hd, th):
    w, h, sig = rng.uniform(1, 3) * hd, rng.uniform(0.4, 1.2) * hd, rng.uniform(*A1['smudge_sigma'])
    thick = th * rng.uniform(2, 4); pad = 3 * sig + thick
    W, H = w + 2 * pad, h + 2 * pad; c = SH._blank(W, H)
    SH._poly(c, _wobbly(rng, pad, pad + w, pad, pad + h, int(rng.integers(2, 5))), thick)
    a = cv2.GaussianBlur(SH._down(c, W, H), (0, 0), sig)
    return a / max(float(a.max()), 1e-6) * rng.uniform(*A1['smudge_opacity'])


def digit_height(boxes, cls, default=20.0):
    hs = [b[3] - b[1] for b, c in zip(boxes, cls) if c in NOTE_DIGITS]
    return float(np.median(hs)) if hs else default


def scribbles(page, boxes, cls, rng, digits, n=None):
    """Draw 1-4 unlabelled scribbles. Returns (page, ink boxes placed, number that found no free spot)."""
    if not boxes: return page, [], 0
    H, W = page.shape; hd = digit_height(boxes, cls); m = A1['scrib_margin'] * hd
    B = np.array([[b[0] - m, b[1] - m, b[2] + m, b[3] + m] for b in boxes], np.float64)
    r = A1['scrib_region'] * hd; tb = np.array(boxes, np.float64)
    rx0, ry0 = max(0.0, tb[:, 0].min() - r), max(0.0, tb[:, 1].min() - r)
    rx1, ry1 = min(float(W), tb[:, 2].max() + r), min(float(H), tb[:, 3].max() + r)
    th = max(1.0, rng.uniform(0.07, 0.13) * hd * rng.uniform(0.95, 1.35)); ink = rng.uniform(0.0, 0.25)
    wr = None; f = page.astype(np.float32) / 255; placed, skipped = [], 0
    for _ in range(n if n is not None else int(rng.integers(A1['scrib_n'][0], A1['scrib_n'][1] + 1))):
        kind = A1['scrib_kinds'][rng.choice(3, p=A1['scrib_p'])]
        if kind == 'crossout' and wr is None: wr = SH.Writer(rng, digits)
        a = draw_stroke(rng, hd, th) if kind == 'stroke' else draw_crossout(rng, hd, th, wr) if kind == 'crossout' else draw_smudge(rng, hd, th)
        ys, xs = np.where(a > 0.02)
        if not len(ys): skipped += 1; continue
        ok = False
        for _t in range(A1['scrib_tries']):
            if rx1 - a.shape[1] <= rx0 or ry1 - a.shape[0] <= ry0: break
            x, y = int(rng.uniform(rx0, rx1 - a.shape[1])), int(rng.uniform(ry0, ry1 - a.shape[0]))
            bx0, by0, bx1, by1 = x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1
            if not ((B[:, 0] < bx1) & (B[:, 2] > bx0) & (B[:, 1] < by1) & (B[:, 3] > by0)).any(): ok = True; break
        if not ok: skipped += 1; continue
        reg = f[y:y + a.shape[0], x:x + a.shape[1]]; aa = a[:reg.shape[0], :reg.shape[1]]
        f[y:y + a.shape[0], x:x + a.shape[1]] = np.minimum(reg, 1 - aa * (1 - ink)); placed.append((bx0, by0, bx1, by1))
    return (np.clip(f, 0, 1) * 255).astype(np.uint8), placed, skipped


# ------------------------------------------------------------------ upside-down pages
def ud_page(kind, pdf, p, rng, digits):
    """A notation page rotated 180 degrees: printed = clean render; synthetic = synth_page + the usual degradation."""
    dpi = float(rng.uniform(130, 230))
    if kind == 'printed': img = render(pdf, p['page'], dpi)
    else:
        img, boxes, _ = synth_page(pdf, p, dpi, rng, digits); s = float(rng.uniform(0.3, 1.0))
        img, _ = geometric(img, boxes, rng, s); img = photometric(img, rng, s)
    return np.ascontiguousarray(img[::-1, ::-1])


def write_all_tiles(img, out_img, out_lbl, stem, T):
    """Every tile, each with an EMPTY label file."""
    h, w = img.shape
    if h < T or w < T:
        pad = np.full((max(h, T), max(w, T)), 255, np.uint8); pad[:h, :w] = img; img = pad; h, w = img.shape
    for n, (tx, ty) in enumerate(tiles_for(h, w, T, int(T * 0.8))):
        cv2.imwrite(os.path.join(out_img, f'{stem}_t{n:02d}.jpg'), img[ty:ty + T, tx:tx + T], [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(os.path.join(out_lbl, f'{stem}_t{n:02d}.txt'), 'w').close()
    return n + 1


# ------------------------------------------------------------------ the S2 synthetic handwriting data
def run_synth(out, ud_out=None, pdf_dir=PDFS, manifest=MANIFEST, digits_path=DIGITS, variants=2, val_variants=1, tile=640,
              seed=1, limit=0, p_show=A1['p_show'], p_scrib=A1['p_scrib'], ud_share=A1['ud_share'], log=print):
    rng = np.random.default_rng(seed)  # base stream: consumed exactly as in synth_handwriting.main
    S = streams(); z = np.load(digits_path); digits = (z['x'], z['y'])
    man = list(csv.DictReader(open(manifest)))
    split = {s: [r['file'] for r in man if r['split'] == s] for s in ('train', 'val')}
    if limit: split = {k: v[:limit] for k, v in split.items()}
    for s in split:
        os.makedirs(os.path.join(out, s, 'images'), exist_ok=True); os.makedirs(os.path.join(out, s, 'labels'), exist_ok=True)
    pages = Pages(pdf_dir); stats = {}
    aug = {s: dict(pages=0, show=0, scrib_pages=0, scrib_placed=0, scrib_skipped=0) for s in split}
    for s, files in split.items():
        for i, f in enumerate(files):
            pdf = os.path.join(pdf_dir, f); stem0 = os.path.splitext(f)[0].replace(' ', '_')
            for p in pages(f):
                if not p['symbols']: continue
                for v in range(variants if s == 'train' else val_variants):
                    dpi = float(rng.uniform(130, 230))
                    img, boxes, cls = synth_page(pdf, p, dpi, rng, digits); aug[s]['pages'] += 1
                    if S['show'].random() < p_show:  # NEW: show-through (own stream; the decision is drawn for every page)
                        img = show_through(img, source_page(files, f, pages, pdf_dir, S['show'], digits), S['show']); aug[s]['show'] += 1
                    if S['scrib'].random() < p_scrib:  # NEW: scribbles (own stream)
                        img, placed, skipped = scribbles(img, boxes, cls, S['scrib'], digits)
                        aug[s]['scrib_pages'] += 1; aug[s]['scrib_placed'] += len(placed); aug[s]['scrib_skipped'] += skipped
                    strength = float(rng.uniform(0.3, 1.0))
                    img, boxes = geometric(img, boxes, rng, strength)
                    img = photometric(img, rng, strength)
                    stats[s] = stats.get(s, 0) + write_tiles(img, boxes, cls, os.path.join(out, s, 'images'),
                                                             os.path.join(out, s, 'labels'), f'hw_{stem0}_p{p["page"]}_v{v}', tile, rng)
            if (i + 1) % 25 == 0: log(f'{s}: {i + 1}/{len(files)} songs')
    res = {'tiles': stats, 'augmented': aug}
    if ud_out:  # upside-down pages: train only
        tr = split['train']; all_p = [(f, p) for f in tr for p in pages(f)]; sym_p = [(f, p) for f, p in all_p if p['symbols']]
        n_base = len(all_p) * 1 + len(sym_p) * variants  # printed train pages (--variants 1) + synthetic train pages
        n = int(round(ud_share * n_base)); n_pr = int(round(n * A1['ud_printed'])); n_sy = n - n_pr
        os.makedirs(os.path.join(ud_out, 'train', 'images'), exist_ok=True); os.makedirs(os.path.join(ud_out, 'train', 'labels'), exist_ok=True)
        U = S['ud']; nt = 0
        for kind, k in (('printed', n_pr), ('synthetic', n_sy)):
            pool = all_p if kind == 'printed' else sym_p
            for j in U.choice(len(pool), size=min(k, len(pool)), replace=False):
                f, p = pool[j]; img = ud_page(kind, os.path.join(pdf_dir, f), p, U, digits)
                nt += write_all_tiles(img, os.path.join(ud_out, 'train', 'images'), os.path.join(ud_out, 'train', 'labels'),
                                      f'ud_{kind}_{os.path.splitext(f)[0].replace(" ", "_")}_p{p["page"]}', tile)
        res['upside_down'] = {'base_train_pages': n_base, 'pages': n, 'printed': n_pr, 'synthetic': n_sy, 'tiles': nt}
    log('S2 synthetic handwriting: ' + json.dumps(res))
    return res


# ------------------------------------------------------------------ S3 copy count (estimate from the S1 detections)
def photo_list():
    rows = []
    for lst, pdir, fold_train in ((f'{ROOT}/data/daftar_tulisan_CORRECTED.csv', f'{DL}/kepatihan_handoff/photos_jpg', 'A'),
                                  (f'{ROOT}/assignment_new_writers.csv', f'{ROOT}/data/new_writers/photos_jpg', 'B')):
        rows += [{'ID': r['ID'], 'photo': os.path.join(pdir, r['ID'] + '.jpg'), 'fold_train': fold_train} for r in csv.DictReader(open(lst))]
    return rows  # fold_train = the fold whose S3 trains on this photo (A: W1-W7, B: W8-W13)


def tiles_per_copy(photo, det_json, T=640):
    """Tiles of one pseudo-labelled copy at the S3 scale (median digit height 20 px): tiles holding >= 60% of a detection
    box count 1 (stand-in for the kept row bands), the others 0.1 (write_tiles keeps 10% of empty tiles)."""
    from PIL import Image
    w, h = Image.open(photo).size; d = json.load(open(det_json))
    if d['orient_k'] % 2: w, h = h, w
    if d['redetected']:
        a = math.radians(d['skew_deg']); w, h = int(h * abs(math.sin(a)) + w * abs(math.cos(a))), int(h * abs(math.cos(a)) + w * abs(math.sin(a)))
    hs = [b['box'][3] - b['box'][1] for b in d['dets'] if b['cls'] in [str(i) for i in range(1, 8)]]
    s = A1['real_digit_px'] / float(np.median(hs)); W, H = max(T, int(w * s)), max(T, int(h * s))
    boxes = np.array([b['box'] for b in d['dets']], np.float64) * s; full = 0; empty = 0
    for tx, ty in tiles_for(H, W, T, int(T * 0.8)):
        cx0, cy0 = np.maximum(boxes[:, 0], tx), np.maximum(boxes[:, 1], ty); cx1, cy1 = np.minimum(boxes[:, 2], tx + T), np.minimum(boxes[:, 3], ty + T)
        inside = (cx1 > cx0) & (cy1 > cy0) & ((cx1 - cx0) * (cy1 - cy0) >= 0.6 * (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        full += bool(inside.any()); empty += not inside.any()
    return full + 0.1 * empty


def estimate_copies(s2_train_tiles):
    rows = photo_list(); out = {}
    for fold in ('A', 'B'):
        per = {r['ID']: tiles_per_copy(r['photo'], f'{ROOT}/cache/detections/cv_S1/{r["ID"]}.json') for r in rows if r['fold_train'] == fold}
        per_copy = sum(per.values()); target = A1['real_share'] / (1 - A1['real_share']) * s2_train_tiles
        k = max(1, int(round(target / per_copy))); real = k * per_copy
        out[fold] = {'photos': len(per), 'tiles_per_copy_all_photos': round(per_copy, 1), 'copies': k,
                     'real_tiles_expected': round(real, 1), 'real_share_expected': round(real / (real + s2_train_tiles), 4)}
    return out


# ------------------------------------------------------------------ count run
def count_files(d): return len(os.listdir(d)) if os.path.isdir(d) else 0


def cmd_count(a):
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); log_f = open(f'{out}/count.log', 'a')
    def log(m): print(m, flush=True); log_f.write(m + '\n'); log_f.flush()
    if not os.path.exists(f'{out}/ds_print/data.yaml'):
        log('printed: pipeline/generate_dataset.py --variants 1 (seed 0), as in the Kaggle notebook')
        subprocess.run([sys.executable, f'{ROOT}/pipeline/generate_dataset.py', '--pdf_dir', PDFS, '--manifest', MANIFEST,
                        '--out', f'{out}/ds_print', '--variants', '1'], check=True)
    res = run_synth(f'{out}/ds_hw_s2', f'{out}/ds_ud', log=log)
    t = {'printed train': count_files(f'{out}/ds_print/train/images'), 'printed val': count_files(f'{out}/ds_print/val/images'),
         'synthetic hw train (S2)': count_files(f'{out}/ds_hw_s2/train/images'), 'synthetic hw val (S2)': count_files(f'{out}/ds_hw_s2/val/images'),
         'upside-down train': count_files(f'{out}/ds_ud/train/images')}
    s2_train = t['printed train'] + t['synthetic hw train (S2)'] + t['upside-down train']
    res.update(tile_counts=t, s2_train_tiles=s2_train, s3_copies=estimate_copies(s2_train))
    json.dump(res, open(f'{out}/counts.json', 'w'), indent=1)
    log('\nTILES PER DATA TYPE'); [log(f'   {k:<26} {v:6d}') for k, v in t.items()]
    log(f'   {"S2 train total":<26} {s2_train:6d}   (upside-down share {t["upside-down train"] / s2_train:.1%})')
    log('S3 copies per pseudo-labelled photo: ' + json.dumps(res['s3_copies']))


# ------------------------------------------------------------------ preview
def cmd_preview(a):
    S = streams(); P = S['preview']; z = np.load(DIGITS); digits = (z['x'], z['y'])
    man = list(csv.DictReader(open(MANIFEST))); tr = [r['file'] for r in man if r['split'] == 'train']; pages = Pages(PDFS)
    def pick():
        while True:
            f = tr[P.integers(len(tr))]; ps = [p for p in pages(f) if p['symbols']]
            if ps: return f, ps[P.integers(len(ps))]
    cells = []
    for row, (show, scrib, ud) in enumerate(((True, False, 'printed'), (False, True, 'synthetic'), (True, True, 'synthetic'))):
        for _ in range(4):
            f, p = pick(); pdf = os.path.join(PDFS, f); img, boxes, cls = synth_page(pdf, p, float(P.uniform(130, 230)), P, digits); tag = []
            if show: img = show_through(img, source_page(tr, f, pages, PDFS, P, digits), P); tag.append('show-through')
            if scrib: img, placed, _ = scribbles(img, boxes, cls, P, digits); tag.append(f'scribbles ({len(placed)})')
            s = float(P.uniform(0.3, 1.0)); img, _ = geometric(img, boxes, P, s); img = photometric(img, P, s)
            cells.append((img, ' + '.join(tag) + f' | {os.path.splitext(f)[0][:28]}'))
        f, p = pick(); cells.append((ud_page(ud, os.path.join(PDFS, f), p, P, digits), f'upside-down {ud} | {os.path.splitext(f)[0][:24]}'))
    if a.pages:
        os.makedirs(a.pages, exist_ok=True)
        for k, (img, _) in enumerate(cells): cv2.imwrite(f'{a.pages}/cell{k:02d}.png', img)
    CH, CW, HD = 900, 640, 34; sheet = np.full((3 * (CH + HD), 5 * CW), 255, np.uint8)
    for k, (img, label) in enumerate(cells):
        r, c = divmod(k, 5); sc = min(CH / img.shape[0], (CW - 8) / img.shape[1])
        im = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); y0, x0 = r * (CH + HD), c * CW
        cv2.putText(sheet, label, (x0 + 6, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        sheet[y0 + HD:y0 + HD + im.shape[0], x0 + 4:x0 + 4 + im.shape[1]] = im
        cv2.rectangle(sheet, (x0 + 3, y0 + HD - 1), (x0 + 4 + im.shape[1], y0 + HD + im.shape[0]), 160, 1)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print('preview written:', a.out, sheet.shape)


# ------------------------------------------------------------------ selftest
def selftest():
    ok = True
    def check(name, cond):
        nonlocal ok; ok &= bool(cond); print(f'  {"ok  " if cond else "FAIL"} {name}', flush=True)
    tmp = tempfile.mkdtemp(prefix='synth_s2_selftest_')
    try:
        ref, off, on, ud = (os.path.join(tmp, x) for x in ('ref', 'off', 'on', 'ud'))
        subprocess.run([sys.executable, f'{ROOT}/pipeline/synth_handwriting.py', '--pdf_dir', PDFS, '--manifest', MANIFEST, '--digits', DIGITS,
                        '--out', ref, '--variants', '2', '--limit', '2'], check=True, capture_output=True)
        run_synth(off, limit=2, p_show=0.0, p_scrib=0.0, log=lambda m: None)
        files = lambda d: sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)
        same = files(ref) == files(off) and all(open(os.path.join(ref, x), 'rb').read() == open(os.path.join(off, x), 'rb').read() for x in files(ref))
        check(f'additions off: byte-identical to pipeline/synth_handwriting.py ({len(files(ref))} files, --limit 2)', same and len(files(ref)) > 0)
        res = run_synth(on, ud, limit=2, p_show=1.0, p_scrib=1.0, ud_share=0.5, log=lambda m: None)  # 5% of 6 pages rounds to 0
        lbl = [x for x in files(off) if x.endswith('.txt')]
        check('additions on: same tiles and byte-identical label files (the additions add no labels)',
              files(on) == files(off) and all(open(os.path.join(on, x)).read() == open(os.path.join(off, x)).read() for x in lbl))
        imgs = [x for x in files(off) if x.endswith('.jpg')]
        check('additions on: images do change', sum(open(os.path.join(on, x), 'rb').read() != open(os.path.join(off, x), 'rb').read() for x in imgs) > 0.5 * len(imgs))
        check(f'every page got show-through and scribbles (p = 1): {res["augmented"]}', all(v['show'] == v['pages'] == v['scrib_pages'] > 0 for v in res['augmented'].values()))
        ud_files = files(ud)
        check(f'upside-down: train only, every label file empty ({res["upside_down"]})', res['upside_down']['pages'] > 0 and all(x.startswith('train' + os.sep) for x in ud_files)
              and all(os.path.getsize(os.path.join(ud, x)) == 0 for x in ud_files if x.endswith('.txt')) and res['upside_down']['tiles'] == len(ud_files) // 2)
        # scribbles never touch a label box, also without the margin
        z = np.load(DIGITS); digits = (z['x'], z['y']); rng = np.random.default_rng(7); pages = Pages(PDFS)
        man = list(csv.DictReader(open(MANIFEST))); tr = [r['file'] for r in man if r['split'] == 'train'][:6]; n_pl = 0; touch = 0
        for f in tr:
            for p in [q for q in pages(f) if q['symbols']][:1]:
                img, boxes, cls = synth_page(os.path.join(PDFS, f), p, 180.0, rng, digits)
                out, placed, _ = scribbles(img, boxes, cls, rng, digits, n=4); n_pl += len(placed)
                for bx in placed: touch += sum(bx[0] < b[2] and bx[2] > b[0] and bx[1] < b[3] and bx[3] > b[1] for b in boxes)
        check(f'scribble ink boxes intersect no label box ({n_pl} scribbles on 6 pages)', n_pl > 0 and touch == 0)
        s1, s2 = streams(), streams()
        check('child streams are reproducible and independent', s1['show'].random() == s2['show'].random() and streams()['show'].random() != streams()['scrib'].random())
    finally: shutil.rmtree(tmp)
    print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('synth'); s.add_argument('--out', required=True); s.add_argument('--ud_out', default=None); s.add_argument('--limit', type=int, default=0)
    s.add_argument('--pdf_dir', default=PDFS); s.add_argument('--manifest', default=MANIFEST); s.add_argument('--digits', default=DIGITS)
    c = sub.add_parser('count'); c.add_argument('--out', required=True)
    p = sub.add_parser('preview'); p.add_argument('--out', required=True); p.add_argument('--pages', default=None)
    sub.add_parser('selftest'); a = ap.parse_args()
    if a.cmd == 'synth': run_synth(a.out, a.ud_out, a.pdf_dir, a.manifest, a.digits, limit=a.limit)
    elif a.cmd == 'count': cmd_count(a)
    elif a.cmd == 'preview': cmd_preview(a)
    else: selftest()


if __name__ == '__main__':
    main()
