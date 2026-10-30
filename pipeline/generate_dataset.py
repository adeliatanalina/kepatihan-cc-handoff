"""Build a YOLO dataset of kepatihan notation from gamelanbvg PDFs.

Every label comes from the PDF text layer (exact glyph boxes from pdfium), so no manual labelling.
Pages are rendered at random resolutions, degraded to look like scans/phone photos, and cut into tiles.
Split is by SONG, so test songs are never seen in training.

Usage:
  python generate_dataset.py --pdf_dir PDFS --out DATASET [--extra_test_dir SLENDRO_PDFS]
         [--variants 3] [--tile 640] [--seed 0]
"""
import argparse, json, math, os, random, sys
import numpy as np, cv2
import pypdfium2 as pdfium

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES, CID
from extract import extract_pdf


# ---------------------------------------------------------------- rendering
def render(pdf_path, page_idx, dpi):
    page = pdfium.PdfDocument(pdf_path)[page_idx]
    img = page.render(scale=dpi / 72, grayscale=True).to_numpy()
    if img.ndim == 3: img = img[..., 0]
    return img  # uint8 HxW, white background


# ---------------------------------------------------------------- augmentation
def corners(b):
    x0, y0, x1, y1 = b
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def geometric(img, boxes, rng, strength):
    """Small rotation + perspective, as from a hand-held phone or a crooked scan."""
    h, w = img.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = strength * 0.035 * min(w, h)
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    ang = math.radians(rng.uniform(-3, 3) * strength)
    c = np.array([w / 2, h / 2], np.float32)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], np.float32)
    dst = (dst - c) @ R.T + c
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    nb = []
    for b in boxes:
        p = cv2.perspectiveTransform(corners(b)[None], M)[0]
        nb.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    return out, nb


def photometric(img, rng, strength):
    f = img.astype(np.float32) / 255.0
    h, w = f.shape
    # ink thickness (thin/fat print, photocopy)
    if rng.random() < 0.5 * strength:
        k = np.ones((2, 2), np.uint8)
        f = (cv2.erode if rng.random() < 0.5 else cv2.dilate)((f * 255).astype(np.uint8), k).astype(np.float32) / 255
    # paper colour + ink colour (not pure black on white)
    paper = rng.uniform(0.80, 1.0) if strength > 0 else 1.0
    ink = rng.uniform(0.0, 0.30) * strength
    f = ink + f * (paper - ink)
    # uneven light / shadow gradient
    if rng.random() < 0.7 * strength:
        gx, gy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        a, b = rng.uniform(-1, 1, 2)
        grad = a * gx + b * gy
        grad = (grad - grad.min()) / (np.ptp(grad) + 1e-6)
        f = f * (1 - rng.uniform(0.1, 0.45) * strength * grad)
    # soft shadow blob (finger/phone shadow)
    if rng.random() < 0.3 * strength:
        mask = np.zeros((h, w), np.float32)
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(w * rng.uniform(.15, .4)), int(h * rng.uniform(.1, .3))),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), w * 0.05)
        f = f * (1 - rng.uniform(0.15, 0.4) * mask)
    # blur (focus / motion)
    r = rng.random()
    if r < 0.35 * strength:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.1))
    elif r < 0.5 * strength:
        k = int(rng.integers(3, 5)); ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k
        M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1)
        f = cv2.filter2D(f, -1, cv2.warpAffine(ker, M, (k, k)))
    # resolution loss
    if rng.random() < 0.3 * strength and w > 1500:
        s = rng.uniform(0.65, 0.9)
        f = cv2.resize(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    # sensor noise + photocopy speckle
    if strength > 0:
        f = f + rng.normal(0, rng.uniform(0.0, 0.04) * strength, f.shape)
        if rng.random() < 0.25 * strength:
            sp = rng.random(f.shape) < rng.uniform(0.0005, 0.003)
            f[sp] = rng.uniform(0, 0.4)
    f = np.clip(f * 255, 0, 255).astype(np.uint8)
    # JPEG artefacts
    if rng.random() < 0.6 * strength:
        ok, enc = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 90))])
        f = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return f


# ---------------------------------------------------------------- tiling + export
def tiles_for(h, w, T, stride):
    ys = list(range(0, max(h - T, 0) + 1, stride)); xs = list(range(0, max(w - T, 0) + 1, stride))
    if ys[-1] + T < h: ys.append(h - T)
    if xs[-1] + T < w: xs.append(w - T)
    return [(x, y) for y in ys for x in xs]


def write_tiles(img, boxes, classes, out_img, out_lbl, stem, T, rng, keep_empty=0.1):
    h, w = img.shape
    if h < T or w < T:  # pad small pages
        pad = np.full((max(h, T), max(w, T)), 255, np.uint8); pad[:h, :w] = img; img = pad; h, w = img.shape
    n = 0
    for (tx, ty) in tiles_for(h, w, T, int(T * 0.8)):
        lines = []
        for (x0, y0, x1, y1), c in zip(boxes, classes):
            cx0, cy0, cx1, cy1 = max(x0, tx), max(y0, ty), min(x1, tx + T), min(y1, ty + T)
            if cx1 <= cx0 or cy1 <= cy0: continue
            if (cx1 - cx0) * (cy1 - cy0) < 0.6 * (x1 - x0) * (y1 - y0): continue  # mostly cut off -> drop
            lines.append(f"{CID[c]} {((cx0 + cx1) / 2 - tx) / T:.6f} {((cy0 + cy1) / 2 - ty) / T:.6f} "
                         f"{(cx1 - cx0) / T:.6f} {(cy1 - cy0) / T:.6f}")
        if not lines and rng.random() > keep_empty: continue
        name = f"{stem}_t{n:02d}"
        cv2.imwrite(os.path.join(out_img, name + '.jpg'), img[ty:ty + T, tx:tx + T], [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(os.path.join(out_lbl, name + '.txt'), 'w').write('\n'.join(lines))
        n += 1
    return n


def process_page(pdf_path, page_ann, stem, out_split, variants, T, rng, clean_only=False, degraded_only=False):
    nt = 0
    for v in range(variants):
        if clean_only: strength = 0.0
        elif degraded_only: strength = 1.0
        else: strength = 0.0 if v == 0 else float(rng.uniform(0.5, 1.0))  # one clean + degraded copies
        dpi = float(rng.uniform(130, 230))
        img = render(pdf_path, page_ann['page'], dpi)
        s = dpi / 72
        boxes = [tuple(np.array(sym['box']) * s) for sym in page_ann['symbols']]
        classes = [sym['cls'] for sym in page_ann['symbols']]
        # pad 1px so very thin marks (garis, pin) are not zero-height
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in boxes]
        if strength > 0:
            img, boxes = geometric(img, boxes, rng, strength)
            img = photometric(img, rng, strength)
        nt += write_tiles(img, boxes, classes, os.path.join(out_split, 'images'), os.path.join(out_split, 'labels'),
                          f"{stem}_v{v}", T, rng)
    return nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf_dir', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--extra_test_dir', default=None, help='extra held-out PDFs, e.g. slendro songs')
    ap.add_argument('--variants', type=int, default=3); ap.add_argument('--tile', type=int, default=640)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--manifest', default=None, help='manifest.csv from prepare_data.py (fixes the split)')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.manifest:  # split decided in prepare_data.py (by song, stratified by laras)
        import csv
        man = list(csv.DictReader(open(a.manifest)))
        if a.limit: man = [r for s in ('train', 'val', 'test') for r in [m for m in man if m['split'] == s][:max(1, a.limit // 3)]]
        split = {s: [r['file'] for r in man if r['split'] == s] for s in ('train', 'val', 'test')}
    else:
        files = sorted(f for f in os.listdir(a.pdf_dir) if f.lower().endswith('.pdf'))
        random.Random(a.seed).shuffle(files)
        if a.limit: files = files[:a.limit]
        n = len(files); n_val = max(1, round(n * 0.1)); n_test = max(1, round(n * 0.1))
        split = {'test': files[:n_test], 'val': files[n_test:n_test + n_val], 'train': files[n_test + n_val:]}
    jobs = [(s, a.pdf_dir, f) for s, fs in split.items() for f in fs]
    if a.extra_test_dir:
        extra = sorted(f for f in os.listdir(a.extra_test_dir) if f.lower().endswith('.pdf'))
        split['test_extra'] = extra; jobs += [('test_extra', a.extra_test_dir, f) for f in extra]
    # test sets are written twice: clean renders and degraded renders, so the gap can be measured
    out_splits = {'train': ['train'], 'val': ['val'], 'test': ['test_clean', 'test_degraded'],
                  'test_extra': ['test_extra_clean', 'test_extra_degraded']}
    for subs in out_splits.values():
        for s in subs:
            os.makedirs(os.path.join(a.out, s, 'images'), exist_ok=True); os.makedirs(os.path.join(a.out, s, 'labels'), exist_ok=True)
    gt = {}; stats = {}
    for i, (s, d, f) in enumerate(jobs):
        pages, _ = extract_pdf(os.path.join(d, f)); gt[f] = {'split': s, 'pages': pages}
        stem0 = os.path.splitext(f)[0].replace(' ', '_')
        for p in pages:
            stem = f"{stem0}_p{p['page']}"
            if s == 'train':
                k = process_page(os.path.join(d, f), p, stem, os.path.join(a.out, 'train'), a.variants, a.tile, rng)
                stats['train'] = stats.get('train', 0) + k
            elif s == 'val':
                k = process_page(os.path.join(d, f), p, stem, os.path.join(a.out, 'val'), 2, a.tile, rng)
                stats['val'] = stats.get('val', 0) + k
            else:
                c, g = out_splits[s]
                stats[c] = stats.get(c, 0) + process_page(os.path.join(d, f), p, stem, os.path.join(a.out, c), 1, a.tile, rng, clean_only=True)
                stats[g] = stats.get(g, 0) + process_page(os.path.join(d, f), p, stem, os.path.join(a.out, g), 1, a.tile, rng, degraded_only=True)
        if (i + 1) % 20 == 0: print(f'{i + 1}/{len(jobs)} pdfs done', flush=True)
    yaml = [f"path: {os.path.abspath(a.out)}", "train: train/images", "val: val/images", "test: test_degraded/images",
            f"nc: {len(CLASSES)}", "names:"] + [f"  {i}: '{c}'" for i, c in enumerate(CLASSES)]
    open(os.path.join(a.out, 'data.yaml'), 'w').write('\n'.join(yaml) + '\n')
    json.dump({k: v for k, v in split.items()}, open(os.path.join(a.out, 'split.json'), 'w'), indent=1)
    json.dump(gt, open(os.path.join(a.out, 'ground_truth.json'), 'w'))  # full symbol list per page, for sequence-level eval
    print('tiles per split:', stats)


if __name__ == '__main__':
    main()
