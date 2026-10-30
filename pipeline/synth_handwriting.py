"""Synthetic HANDWRITTEN kepatihan pages with automatic labels.

Each page of a gamelanbvg PDF is rendered, every notation symbol is erased, and a hand-drawn version is drawn at
the same place:
  digits        a real handwritten digit from MNIST (or, sometimes, the font digit bent with an elastic warp)
  octave / pin  a hand-made dot of random size and offset
  gong          a wobbly hand-drawn ellipse around the note
  kenong/kempul a hand-drawn frown / smile arc
  kethuk        two short strokes (+)
  other marks   the font glyph bent with an elastic warp
Each page gets one random "writer" (stroke width, slant, size, ink colour, a small set of MNIST samples per digit),
and the whole layout is pushed around by a smooth random field, so rows wave and spacing is uneven but a mark stays
with its note. The label box of each symbol is the tight box of the ink actually drawn for it.
Then the same photo degradation and 640 px tiling as generate_dataset.py are applied.

Only TRAIN and VAL songs are used (split from manifest.csv); test songs are never touched.

Usage:
  python synth_handwriting.py --pdf_dir PDFS --manifest manifest.csv --digits digits.npz --out DS_HW [--variants 2]
  digits.npz: x (N,28,28) uint8 white-on-black like MNIST, y (N,) digit labels; only 1-7 are used.
"""
import argparse, json, math, os, sys
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES
from extract import extract_pdf
from generate_dataset import render, geometric, photometric, write_tiles

NOTE_DIGITS = {c: int(c[0]) for c in CLASSES if c[0].isdigit()}
SS = 3  # supersampling for anti-aliased strokes


# ------------------------------------------------------------------ writer style
class Writer:
    def __init__(self, rng, digits):
        self.rng = rng
        self.size = rng.uniform(0.95, 1.35)        # handwriting is usually a bit larger than the font
        self.slant = rng.uniform(-0.25, 0.15)      # shear
        self.stroke = rng.uniform(0.07, 0.13)      # pen width, as a fraction of digit height
        self.ink = rng.uniform(0.0, 0.25)          # 0 = black
        self.dot = rng.uniform(0.07, 0.13)         # dot radius / digit height
        self.p_font = rng.uniform(0.1, 0.35)       # share of digits drawn as bent font glyphs
        # a small personal set of samples per digit, so one page looks like one person
        x, y = digits
        self.samples = {d: x[rng.choice(np.where(y == d)[0], size=min(12, int((y == d).sum())), replace=False)]
                        for d in range(1, 8) if (y == d).any()}


# ------------------------------------------------------------------ drawing helpers (patch alpha in [0,1])
def _blank(w, h):
    return np.zeros((int(math.ceil(h * SS)), int(math.ceil(w * SS))), np.uint8)


def _down(c, w, h):
    return cv2.resize(c, (int(math.ceil(w)), int(math.ceil(h))), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _poly(c, pts, th):
    cv2.polylines(c, [np.round(np.array(pts) * SS).astype(np.int32)], False, 255, max(1, int(round(th * SS))), cv2.LINE_AA)


def draw_dot(rng, r, w, h, cx, cy):
    c = _blank(w, h)
    ax, ay = r * rng.uniform(0.8, 1.3), r * rng.uniform(0.7, 1.1)
    cv2.ellipse(c, (int(cx * SS), int(cy * SS)), (max(1, int(ax * SS)), max(1, int(ay * SS))), rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA)
    return _down(c, w, h)


def draw_ellipse(rng, th, w, h, cx, cy, ax, ay):
    c = _blank(w, h); t0 = rng.uniform(0, 2 * math.pi); sweep = rng.uniform(1.85, 2.1) * math.pi
    t = np.linspace(t0, t0 + sweep, 60)
    wob = 1 + 0.06 * np.sin(t * rng.integers(2, 4) + rng.uniform(0, 6)) + rng.normal(0, 0.01, t.size)
    pts = np.stack([cx + ax * wob * np.cos(t), cy + ay * wob * np.sin(t)], 1)
    _poly(c, pts, th); return _down(c, w, h)


def draw_arc(rng, th, w, h, x0, x1, ybase, depth, frown):
    c = _blank(w, h); t = np.linspace(rng.uniform(0, 0.15) * math.pi, rng.uniform(0.85, 1.0) * math.pi, 30)
    xs = x0 + (x1 - x0) * (1 - np.cos(t)) / 2
    ys = ybase - depth * np.sin(t) if frown else ybase + depth * np.sin(t)
    ys = ys + rng.normal(0, 0.02 * depth + 0.01, t.size).cumsum() * 0.3
    _poly(c, np.stack([xs, ys], 1), th); return _down(c, w, h)


def draw_plus(rng, th, w, h, cx, cy, s):
    c = _blank(w, h); a = rng.uniform(-0.2, 0.2)
    for ang in (a, a + math.pi / 2 + rng.uniform(-0.15, 0.15)):
        dx, dy = math.cos(ang) * s, math.sin(ang) * s
        _poly(c, [(cx - dx, cy - dy), (cx + dx, cy + dy)], th)
    return _down(c, w, h)


def place_glyph(rng, glyph, w, h, cx, cy, gh, gw, slant, rot):
    """Put a white-on-black glyph image (float 0..1) into a w x h patch, height gh, width gw, centred at (cx, cy)."""
    g = cv2.resize(glyph, (max(2, int(gw)), max(2, int(gh))), interpolation=cv2.INTER_AREA if gh < glyph.shape[0] else cv2.INTER_LINEAR)
    pad = int(max(gh, gw) * 0.6) + 2
    g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    gc = (g.shape[1] / 2, g.shape[0] / 2)
    M = cv2.getRotationMatrix2D(gc, rot, 1.0); M[0, 1] += slant; M[0, 2] -= slant * gc[1]
    g = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    out = np.zeros((int(math.ceil(h)), int(math.ceil(w))), np.float32)
    x0, y0 = int(round(cx - gc[0])), int(round(cy - gc[1]))
    sx0, sy0 = max(0, -x0), max(0, -y0); dx0, dy0 = max(0, x0), max(0, y0)
    ww = min(g.shape[1] - sx0, out.shape[1] - dx0); hh = min(g.shape[0] - sy0, out.shape[0] - dy0)
    if ww > 0 and hh > 0: out[dy0:dy0 + hh, dx0:dx0 + ww] = g[sy0:sy0 + hh, sx0:sx0 + ww]
    return out


def mnist_glyph(rng, wr, d, stroke_px):
    x = wr.samples[d][rng.integers(len(wr.samples[d]))].astype(np.float32) / 255
    ys, xs = np.where(x > 0.15)
    g = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # MNIST strokes are ~15% of the digit height; thin them toward the writer's pen width
    t = float(np.clip(0.55 - stroke_px * 0.04, 0.1, 0.5))
    return np.clip((g - t) / (1 - t) * 2.0, 0, 1)  # x2: a pen line is solid, not grey like some MNIST strokes


def elastic(rng, g, amount):
    h, w = g.shape
    if h < 4 or w < 4: return g
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), max(1.0, min(h, w) / 4)) * amount * h
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), max(1.0, min(h, w) / 4)) * amount * h
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(g, mx + dx, my + dy, cv2.INTER_LINEAR, borderValue=0)


# ------------------------------------------------------------------ one page
def components(ink):
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0.5).astype(np.uint8), 8)
    return [tuple(st[i]) for i in range(1, n)]  # x, y, w, h, area


def synth_page(pdf_path, page_ann, dpi, rng, digits):
    img = render(pdf_path, page_ann['page'], dpi).astype(np.float32) / 255
    H, W = img.shape; s = dpi / 72; wr = Writer(rng, digits)
    syms = page_ann['symbols']
    boxes = [np.array(sy['box']) * s for sy in syms]
    ink0 = 1 - img
    # typical digit height on this page
    dh = [b[3] - b[1] for b, sy in zip(boxes, syms) if sy['cls'] in NOTE_DIGITS and '_' not in sy['cls']]
    Hd = float(np.median(dh)) if dh else 0.11 * s * 72 / 2.5
    # smooth displacement field: rows wave, spacing drifts, marks stay with their notes
    fx, fy = rng.uniform(0.5, 2.5, 2); ph = rng.uniform(0, 2 * math.pi, 4)
    ax_, ay_ = rng.uniform(0.05, 0.3) * Hd, rng.uniform(0.05, 0.25) * Hd
    def disp(x, y):
        return (ax_ * math.sin(2 * math.pi * fy * y / H + ph[0]) + ax_ * 0.5 * math.sin(2 * math.pi * fx * x / W + ph[1]),
                ay_ * math.sin(2 * math.pi * fx * x / W + ph[2]) + ay_ * 0.5 * math.sin(2 * math.pi * fy * y / H + ph[3]))
    # erase all notation symbols (keep titles, lyrics, brackets: they are not labelled)
    page = img.copy()
    for b in boxes:
        x0, y0, x1, y1 = int(b[0]) - 1, int(b[1]) - 1, int(math.ceil(b[2])) + 2, int(math.ceil(b[3])) + 2
        page[max(0, y0):y1, max(0, x0):x1] = 1.0
    out_boxes, out_cls = [], []
    th = max(1.0, wr.stroke * Hd * wr.size)
    for b, sy in zip(boxes, syms):
        c = sy['cls']; x0, y0, x1, y1 = b; bw, bh = x1 - x0, y1 - y0
        ddx, ddy = disp((x0 + x1) / 2, (y0 + y1) / 2)
        jit = rng.normal(0, 0.04 * Hd, 2)
        # patch around the symbol, big enough for a larger hand-drawn version
        m = 1.2 * Hd * wr.size
        px0, py0 = int(x0 + ddx - m), int(y0 + ddy - m)
        pw, ph_ = int(bw + 2 * m) + 1, int(bh + 2 * m) + 1
        lc = lambda X, Y: (X - px0 + ddx + jit[0], Y - py0 + ddy + jit[1])  # page coords -> patch coords
        alpha = None
        if c in NOTE_DIGITS or c == 'pin':
            crop = ink0[int(y0):int(math.ceil(y1)) + 1, int(x0):int(math.ceil(x1)) + 1]
            comps = sorted(components(crop), key=lambda t: -t[4])
            if c == 'pin':
                cx, cy = lc((x0 + x1) / 2, (y0 + y1) / 2)
                alpha = draw_dot(rng, wr.dot * Hd * wr.size, pw, ph_, cx, cy)
            else:
                d = NOTE_DIGITS[c]
                if comps: gx, gy, gw, gh, _ = comps[0]; gx += x0; gy += y0
                else: gx, gy, gw, gh = x0, y0, bw, bh
                cx, cy = lc(gx + gw / 2, gy + gh / 2)
                tgt_h = gh * wr.size * rng.uniform(0.92, 1.08)
                if rng.random() < wr.p_font or d not in wr.samples:
                    g = crop[int(gy - y0):int(gy - y0 + gh), int(gx - x0):int(gx - x0 + gw)]
                    g = elastic(rng, g.astype(np.float32), 0.08)
                    if rng.random() < 0.5: g = cv2.dilate(g, np.ones((2, 2), np.uint8))
                    aspect = g.shape[1] / max(1, g.shape[0])
                else:
                    g = mnist_glyph(rng, wr, d, th); aspect = g.shape[1] / max(1, g.shape[0])
                aspect *= rng.uniform(0.85, 1.2)
                alpha = place_glyph(rng, g, pw, ph_, cx, cy, tgt_h, max(2, tgt_h * aspect), wr.slant, rng.uniform(-6, 6))
                if '_' in c:  # octave dot below (low) or above (high)
                    gap = rng.uniform(0.15, 0.4) * tgt_h; r = wr.dot * Hd * wr.size
                    dy_ = (tgt_h / 2 + gap + r) * (1 if c.endswith('low') else -1)
                    alpha = np.maximum(alpha, draw_dot(rng, r, pw, ph_, cx + rng.normal(0, 0.08) * tgt_h, cy + dy_))
        elif c == 'gong':
            cx, cy = lc((x0 + x1) / 2, (y0 + y1) / 2)
            alpha = draw_ellipse(rng, th * 0.8, pw, ph_, cx, cy, bw / 2 * wr.size * rng.uniform(0.95, 1.15), bh / 2 * wr.size * rng.uniform(0.9, 1.1))
        elif c in ('kenong', 'kempul'):
            ax0, _ = lc(x0, y0); ax1, _ = lc(x1, y0)
            wext = (ax1 - ax0) * (wr.size * rng.uniform(0.85, 1.15) - 1) / 2
            _, yb = lc(x0, y1 if c == 'kenong' else y0)
            depth = max(2.0, bh * rng.uniform(0.6, 1.3))
            alpha = draw_arc(rng, th * 0.75, pw, ph_, ax0 - wext, ax1 + wext, yb, depth, frown=(c == 'kenong'))
        elif c == 'kethuk':
            cx, cy = lc((x0 + x1) / 2, (y0 + y1) / 2)
            alpha = draw_plus(rng, th * 0.75, pw, ph_, cx, cy, max(bw, bh) / 2 * wr.size)
        else:  # gong_suwuk, garis and anything rare: bend the font glyph
            g = ink0[int(y0):int(math.ceil(y1)) + 1, int(x0):int(math.ceil(x1)) + 1].astype(np.float32)
            g = elastic(rng, g, 0.1)
            cx, cy = lc((x0 + x1) / 2, (y0 + y1) / 2)
            alpha = place_glyph(rng, g, pw, ph_, cx, cy, max(2, bh * wr.size), max(2, bw * wr.size), wr.slant * 0.5, rng.uniform(-4, 4))
        # paste into the page (clip at the page border) and label with the tight ink box
        qy0, qx0 = max(0, py0), max(0, px0)
        qy1, qx1 = min(H, py0 + alpha.shape[0]), min(W, px0 + alpha.shape[1])
        if qy1 <= qy0 or qx1 <= qx0: continue
        a = alpha[qy0 - py0:qy1 - py0, qx0 - px0:qx1 - px0]
        ys, xs = np.where(a > 0.3)
        if len(ys) == 0: continue
        page[qy0:qy1, qx0:qx1] = np.minimum(page[qy0:qy1, qx0:qx1], 1 - a * (1 - wr.ink))
        out_boxes.append((qx0 + xs.min(), qy0 + ys.min(), qx0 + xs.max() + 1, qy0 + ys.max() + 1)); out_cls.append(c)
    return (np.clip(page, 0, 1) * 255).astype(np.uint8), out_boxes, out_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf_dir', required=True); ap.add_argument('--manifest', required=True)
    ap.add_argument('--digits', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--variants', type=int, default=2); ap.add_argument('--val_variants', type=int, default=1)
    ap.add_argument('--tile', type=int, default=640); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N songs per split (quick test)')
    ap.add_argument('--preview', default=None, help='also save the first N full synthetic pages as PNG here')
    a = ap.parse_args()
    import csv
    rng = np.random.default_rng(a.seed)
    z = np.load(a.digits); digits = (z['x'], z['y'])
    man = list(csv.DictReader(open(a.manifest)))
    split = {s: [r['file'] for r in man if r['split'] == s] for s in ('train', 'val')}
    if a.limit: split = {k: v[:a.limit] for k, v in split.items()}
    for s in split:
        os.makedirs(os.path.join(a.out, s, 'images'), exist_ok=True); os.makedirs(os.path.join(a.out, s, 'labels'), exist_ok=True)
    if a.preview: os.makedirs(a.preview, exist_ok=True)
    stats, n_prev = {}, 0
    for s, files in split.items():
        for i, f in enumerate(files):
            pages, _ = extract_pdf(os.path.join(a.pdf_dir, f)); stem0 = os.path.splitext(f)[0].replace(' ', '_')
            for p in pages:
                if not p['symbols']: continue
                for v in range(a.variants if s == 'train' else a.val_variants):
                    dpi = float(rng.uniform(130, 230))
                    img, boxes, cls = synth_page(os.path.join(a.pdf_dir, f), p, dpi, rng, digits)
                    if a.preview and n_prev < 6:
                        cv2.imwrite(os.path.join(a.preview, f'{stem0}_p{p["page"]}_v{v}.png'), img); n_prev += 1
                    strength = float(rng.uniform(0.3, 1.0))
                    img, boxes = geometric(img, boxes, rng, strength)
                    img = photometric(img, rng, strength)
                    stats[s] = stats.get(s, 0) + write_tiles(img, boxes, cls, os.path.join(a.out, s, 'images'),
                                                             os.path.join(a.out, s, 'labels'), f'hw_{stem0}_p{p["page"]}_v{v}', a.tile, rng)
            if (i + 1) % 25 == 0: print(f'{s}: {i + 1}/{len(files)} songs', flush=True)
    print('synthetic handwriting tiles per split:', stats)


if __name__ == '__main__':
    main()
