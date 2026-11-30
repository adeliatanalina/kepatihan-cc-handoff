"""Audit of the automatic labels (PDF text layer -> boxes, pipeline/extract.py). No training; nothing under pipeline/ is changed.

Commands (run with .venv/bin/python cv/audit_labels.py <command>):
  sample    audit/sample.csv: 30 pages, random.Random(1), strata sampak 3 / ayak 3 / long gendhing 3 + 21 pelog/slendro
  pages     overlays in audit/pages/ (full page) and audit/pages/tiles/<page>/ (screen-sized pieces) + audit/sheet.csv
            (reference list of boxes, with the tile of each box) + blank audit/errors.csv and missing.csv
            pages --preview P01 P07   images of these pages only, no CSV
  deletion  blind spot of check (b): remove labels on pages outside the sample, count what (b) finds -> audit/b_deletion.csv
  flags     automatic checks over ALL labels -> audit/auto_flags_{a..e}.csv + audit/flags_thumbs/  (flags --checks abcd)
  score     after marking -> audit/score.md
  selftest  mechanics, on synthetic data
No command overwrites sample.csv, sheet.csv, errors.csv, missing.csv or a flags CSV.

HOW TO MARK (go through every tile of a page; the box number "0123" on page P07 is box_id P07-b0123; a label without a
line belongs to the box directly above it, every other label has a line ending in a dot on its box):
  audit/errors.csv   one row per WRONG box:  page_key, box_id, error, correct_class, comment
      error = box    the box does not tightly cover exactly one real symbol (empty, shifted, too big, duplicate, or on
                     something that should not have a label)
      error = class  the box is fine but the class is wrong; write the right class in correct_class
  audit/missing.csv  one row per real symbol with NO box:  page_key, near_box_id (closest box), class, comment
  audit/sample.csv   put 1 in `done` when a page is finished. On a done page every box not in errors.csv counts as correct.
Mark the sample BEFORE opening any auto_flags file, otherwise the flags steer where you look.

Boxes are drawn and checked as training used them: rendered with generate_dataset.render, 200 dpi, label box + 1 px.
"""
import argparse, collections, csv, ctypes, io, json, math, os, random, re, subprocess, sys, tempfile
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))  # import only; nothing under pipeline/ is edited
import pypdfium2 as pdfium, pypdfium2.raw as R
from classes import CLASSES, class_of
from extract import extract_pdf, to_display
from generate_dataset import render
from assemble import assemble, split_note, MARK_CLASSES
from eval_sequence import reference, reference_text_order, align

KIT = os.path.expanduser('~/Downloads/kepatihan_finetune_files/kepatihan_kit/data')
PDFS, MANIFEST = f'{KIT}/pdfs', f'{KIT}/manifest.csv'
AUDIT = f'{ROOT}/audit'
PRINTED_W = f'{ROOT}/best_printed.pt'
DET_CACHE = f'{ROOT}/cache/detections/audit_printed_train'

DPI = 200
SC = DPI / 72
PAD = 1.0            # px added around every label box, as in generate_dataset.process_page
DARK = 128           # "dark" pixel: grey < DARK
SEED, N_PAGES = 1, 30
LONG_GENDHING = 450  # labelled symbols on a gendhing page
QUOTA = {'sampak': 3, 'ayak': 3, 'long_gendhing': 3}
STRATA = ['sampak', 'ayak', 'long_gendhing', 'other_pelog', 'other_slendro']
Z = 1.96
BOOT = 10000

SAMPLE_COLS = ['page_key', 'file', 'page', 'split', 'laras', 'pathet', 'form', 'stratum', 'n_symbols', 'stratum_pages', 'stratum_symbols', 'stratum_n', 'done']
SHEET_COLS = ['page_key', 'file', 'page', 'box_id', 'class', 'type', 'x0_pt', 'y0_pt', 'x1_pt', 'y1_pt', 'x0_px', 'y0_px', 'x1_px', 'y1_px', 'overlay', 'tile']
DELETION_COLS = ['symbols', 'removed', 'found']
ERROR_COLS = ['page_key', 'box_id', 'error', 'correct_class', 'comment']
MISSING_COLS = ['page_key', 'near_box_id', 'class', 'comment']
FLAG_COLS = ['flag_id', 'file', 'page', 'split', 'kind', 'sym_index', 'class', 'other', 'value', 'x0_px', 'y0_px', 'x1_px', 'y1_px', 'thumb', 'confirmed']


# ---------------------------------------------------------------- small helpers
def write_new(path, cols, rows):
    """Write a CSV that must not exist yet (marks are never overwritten)."""
    if os.path.exists(path): sys.exit(f'{path} exists; not overwritten')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n'); w.writeheader(); w.writerows(rows)


def parse_csv(text, cols, name):
    """Rows as dicts; accepts ',' or ';' (spreadsheet apps with an Indonesian locale), ignores empty rows."""
    text = text.lstrip('﻿'); head = text.split('\n', 1)[0]
    rd = csv.DictReader(io.StringIO(text), delimiter=';' if head.count(';') > head.count(',') else ',')
    got = [c.strip() for c in (rd.fieldnames or [])]
    if any(c not in got for c in cols): sys.exit(f'{name}: columns {got}, expected {cols}')
    rd.fieldnames = got
    rows = [{c: (r.get(c) or '').strip() for c in cols} for r in rd]
    return [r for r in rows if any(r.values())]


def read_csv(path, cols):
    return parse_csv(open(path, encoding='utf-8-sig', newline='').read(), cols, path)


def box_type(cls):
    if cls in MARK_CLASSES: return 'mark'
    return 'octave' if cls.endswith(('_low', '_high')) else 'note'


def px_box(sym, pad=PAD):
    x0, y0, x1, y1 = (v * SC for v in sym['box'])
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def digit_height(symbols):
    """Median height (px at DPI) of the mid-octave digits; all digits, then 20, as fall-backs."""
    mid = [s for s in symbols if s['cls'] in '1234567' and len(s['cls']) == 1]
    use = mid or [s for s in symbols if s['cls'][0].isdigit()]
    return float(np.median([(s['box'][3] - s['box'][1]) * SC for s in use])) if use else 20.0


def int_box(b, shape):
    H, W = shape[:2]
    return (min(max(int(math.floor(b[0])), 0), W), min(max(int(math.floor(b[1])), 0), H),
            min(max(int(math.ceil(b[2])), 0), W), min(max(int(math.ceil(b[3])), 0), H))


def load_pages():
    """Every (file, page) of the manifest with its labelled symbols, sorted."""
    man = sorted(csv.DictReader(open(MANIFEST)), key=lambda m: m['file']); out = []
    for m in man:
        for p in extract_pdf(os.path.join(PDFS, m['file']))[0]:
            out.append({'file': m['file'], 'page': p['page'], 'split': m['split'], 'laras': m['laras'], 'pathet': m['pathet'],
                        'form': m['form'], 'symbols': p['symbols']})
    return out


# ---------------------------------------------------------------- 1. sample
def stratum_of(p):
    if p['form'] == 'sampak': return 'sampak'
    if p['form'] == 'ayak': return 'ayak'
    if p['form'] == 'gendhing' and len(p['symbols']) >= LONG_GENDHING: return 'long_gendhing'
    return f"other_{p['laras']}"


def draw_sample(pages):
    pool = collections.defaultdict(list)
    for p in sorted(pages, key=lambda p: (p['file'], p['page'])): pool[stratum_of(p)].append(p)
    unknown = set(pool) - set(STRATA)
    if unknown: sys.exit(f'pages in unexpected strata {unknown}')
    quota = dict(QUOTA); rest = N_PAGES - sum(QUOTA.values())
    others = ['other_pelog', 'other_slendro']; tot = sum(len(pool[s]) for s in others)
    exact = {s: rest * len(pool[s]) / tot for s in others}
    for s in others: quota[s] = int(exact[s])
    for s in sorted(others, key=lambda s: -(exact[s] - int(exact[s])))[:rest - sum(quota[s] for s in others)]: quota[s] += 1  # largest remainder
    rng = random.Random(SEED); rows = []
    for s in STRATA:
        if len(pool[s]) < quota[s]: sys.exit(f'stratum {s}: {len(pool[s])} pages, quota {quota[s]}')
        for p in sorted(rng.sample(pool[s], quota[s]), key=lambda p: (p['file'], p['page'])):
            rows.append({'page_key': f'P{len(rows) + 1:02d}', 'file': p['file'], 'page': p['page'], 'split': p['split'], 'laras': p['laras'],
                         'pathet': p['pathet'], 'form': p['form'], 'stratum': s, 'n_symbols': len(p['symbols']), 'stratum_pages': len(pool[s]),
                         'stratum_symbols': sum(len(q['symbols']) for q in pool[s]), 'stratum_n': quota[s], 'done': ''})
    return rows


def cmd_sample(a):
    pages = load_pages(); rows = draw_sample(pages)
    write_new(f'{AUDIT}/sample.csv', SAMPLE_COLS, rows)
    print(f'{len(pages)} pages, {sum(len(p["symbols"]) for p in pages)} labelled symbols; sampled {len(rows)}')
    print(f'{"stratum":<15}{"pages":>6}{"sampled":>9}{"boxes":>7}')
    for s in STRATA:
        r = [x for x in rows if x['stratum'] == s]
        print(f'{s:<15}{r[0]["stratum_pages"]:>6}{len(r):>9}{sum(x["n_symbols"] for x in r):>7}')
    for k in ('laras', 'split', 'form'): print(k, dict(collections.Counter(x[k] for x in rows)))
    need = {'pelog': any(x['laras'] == 'pelog' for x in rows), 'slendro': any(x['laras'] == 'slendro' for x in rows),
            **{s: any(x['stratum'] == s for x in rows) for s in QUOTA}}
    print('present:', need)
    for x in rows: print(f'  {x["page_key"]} {x["stratum"]:<14} {x["split"]:<5} {x["n_symbols"]:>5}  {x["file"]} p{x["page"]}')


# ---------------------------------------------------------------- 2. overlays
ZOOM = 3
COLOURS = {'note': (200, 80, 0), 'octave': (0, 110, 230), 'mark': (40, 140, 0)}   # BGR: blue / orange / green
FONT, FS = cv2.FONT_HERSHEY_SIMPLEX, 0.42
HEAD = 90            # header height of a full-page overlay
TILE_W, TILE_H, TILE_HEAD, TILE_M = 1400, 820, 38, 12   # tile canvas: fits a 1512 x 982 pt screen at 100%
TILE_PAD = 16        # white rim (render pixels) around a tile's piece of the page, room for labels
FOREIGN = (170, 170, 170)
LEGEND = (('note', 'note (1-7, pin)'), ('octave', 'octave (_low, _high)'), ('mark', 'mark (gong, kenong, ...)'))


def label_image(lines, col):
    """Small white tile with the text lines in colour."""
    sizes = [cv2.getTextSize(t, FONT, FS, 1)[0] for t in lines]
    lh = max(s[1] for s in sizes) + 4
    img = np.full((lh * len(lines) + 2, max(s[0] for s in sizes) + 3, 3), 255, np.uint8)
    for i, t in enumerate(lines): cv2.putText(img, t, (1, lh * (i + 1) - 2), FONT, FS, col, 1, cv2.LINE_AA)
    return img


def free_spots(busy, x0, y0, w, h, rad):
    """All top-left corners (lx, ly) within rad of the point (x0, y0) where a w x h label touches nothing."""
    H, W = busy.shape
    ax, ay = max(x0 - rad, 0), max(y0 - rad, 0); bx, by = min(x0 + rad + w, W), min(y0 + rad + h, H)
    if bx - ax < w or by - ay < h: return np.empty(0, int), np.empty(0, int)
    S = cv2.integral(busy[ay:by, ax:bx])
    used = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]
    ys, xs = np.nonzero(used == 0)
    return xs + ax, ys + ay


def anchor(i, boxes, lx, ly, w, h):
    """End of the leader line: a corner or edge middle of box i, if possible one that lies in no other box."""
    x0, y0, x1, y1 = boxes[i]; xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
    pts = [(x, y) for x in (x0, xm, x1 - 1) for y in (y0, ym, y1 - 1) if (x, y) != (xm, ym)]
    own = [p for p in pts if not any(j != i and a - 2 <= p[0] <= c + 2 and b - 2 <= p[1] <= d + 2 for j, (a, b, c, d) in enumerate(boxes))]
    near = lambda p: (min(max(p[0], lx), lx + w - 1), min(max(p[1], ly), ly + h - 1))
    b = min(own or pts, key=lambda p: math.dist(p, near(p)))
    return near(b), b


def annotate(grey, symbols, boxes_px, ids, foreign=()):
    """A piece of the render enlarged ZOOM x (nearest neighbour: the same pixels), every box with its number and class.
    A label never covers ink, a box or another label. Rule for reading it: a label WITHOUT a line sits directly below its
    box; every other label has a line ending in a dot on its box. boxes_px / foreign: boxes in the pixels of `grey`;
    foreign boxes (listed in a neighbouring tile) are drawn in grey without a label. Returns (image, stats)."""
    big = cv2.resize(grey, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    H, W = big.shape
    busy = cv2.dilate((big < 200).astype(np.uint8), np.ones((5, 5), np.uint8))
    boxes = [int_box(tuple(v * ZOOM for v in b), big.shape) for b in boxes_px]
    others = [int_box(tuple(v * ZOOM for v in b), big.shape) for b in foreign]
    for x0, y0, x1, y1 in boxes + others: busy[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3] = 1
    labels = [[label_image([f'{n:04d}', s['cls']], COLOURS[box_type(s['cls'])]), label_image([f'{n:04d} {s["cls"]}'], COLOURS[box_type(s['cls'])])]
              for n, s in zip(ids, symbols)]
    placed, stats = {}, collections.Counter()

    def put(i, lx, ly, lab, line):
        h, w = lab.shape[:2]; busy[max(ly - 1, 0):ly + h + 1, max(lx - 1, 0):lx + w + 1] = 1
        placed[i] = (lx, ly, lab, line); stats['with line' if line else 'directly below'] += 1

    for i, (x0, y0, x1, y1) in enumerate(boxes):           # pass 1: directly below, centred (no line)
        lab = labels[i][0]; h, w = lab.shape[:2]; lx = (x0 + x1 - w) // 2
        for ly in range(y1 + 3, y1 + 8):
            if lx >= 0 and lx + w <= W and ly + h <= H and not busy[ly:ly + h, lx:lx + w].any(): put(i, lx, ly, lab, False); break
    for i, (x0, y0, x1, y1) in enumerate(boxes):           # pass 2: the nearest other free spot, joined by a line
        if i in placed: continue
        best = None
        for k, lab in enumerate(labels[i]):
            h, w = lab.shape[:2]; cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            xs, ys = free_spots(busy, cx - w // 2, cy - h // 2, w, h, 330)
            gx = np.maximum(np.maximum(x0 - (xs + w), xs - x1), 0); gy = np.maximum(np.maximum(y0 - (ys + h), ys - y1), 0)
            gap = np.hypot(gx, gy); ok = gap >= 8              # far enough for the line to be seen
            if not ok.any(): continue
            cost = np.where(ok, gap + 0.15 * np.abs(xs + w / 2 - cx) + 3 * k, np.inf); j = int(np.argmin(cost))
            if best is None or cost[j] < best[0]: best = (cost[j], int(xs[j]), int(ys[j]), lab)
        if best is None:                                       # nowhere free: put it under the box and count it
            lab = labels[i][0]; h, w = lab.shape[:2]; stats['overlapping'] += 1
            best = (0, min(max((x0 + x1 - w) // 2, 0), W - w), min(y1 + 1, H - h), lab)
        put(i, best[1], best[2], best[3], True)
    out = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    cols = [COLOURS[box_type(s['cls'])] for s in symbols]
    for x0, y0, x1, y1 in others: cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), FOREIGN, 1)
    for i, (x0, y0, x1, y1) in enumerate(boxes): cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), cols[i], 1)
    for i, (lx, ly, lab, line) in placed.items():
        if line:
            h, w = lab.shape[:2]; a_, b_ = anchor(i, boxes, lx, ly, w, h)
            cv2.line(out, a_, b_, cols[i], 1, cv2.LINE_AA); cv2.circle(out, b_, 3, cols[i], -1, cv2.LINE_AA)
    for lx, ly, lab, _ in placed.values():
        h, w = lab.shape[:2]; out[ly:ly + h, lx:lx + w] = lab
    return out, stats


def overlay(grey, symbols, title):
    """The full page with a header and legend."""
    out, stats = annotate(grey, symbols, [px_box(s) for s in symbols], range(len(symbols)))
    W = out.shape[1]; head = np.full((HEAD, W, 3), 255, np.uint8)
    cv2.putText(head, title, (20, 35), FONT, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    x = 20
    for name, text in LEGEND:
        cv2.rectangle(head, (x, 55), (x + 30, 75), COLOURS[name], 3); cv2.putText(head, text, (x + 40, 73), FONT, 0.7, COLOURS[name], 2, cv2.LINE_AA)
        x += 450
    cv2.line(head, (0, HEAD - 2), (W, HEAD - 2), (0, 0, 0), 2)
    return np.vstack([head, out]), stats


def cut_points(occ, size):
    """Cut positions along an axis (occ = occupied pixels per line), pieces at most `size` long. Minimises, in this order
    of weight: cuts through occupied lines, the number of pieces, narrow cutting gaps and unequal pieces."""
    n = len(occ)
    if n <= size: return [0, n]
    gap = np.zeros(n)                                  # distance to the nearest occupied line (0 on occupied lines)
    for order in (range(n), range(n - 1, -1, -1)):
        run = 0
        for j in order:
            run = 0 if occ[j] else run + 1
            gap[j] = run if order.step == 1 else min(gap[j], run)
    cut = np.where(occ > 0, 10000.0 + 100 * occ, -np.minimum(gap, 30))   # a long rule costs little, a symbol much
    best = np.full(n + 1, np.inf); best[0] = 0; back = np.zeros(n + 1, int)
    for j in range(1, n + 1):
        i = np.arange(max(0, j - size), j)
        v = best[i] + 100 + 40 * ((size - (j - i)) / size) ** 2
        k = int(np.argmin(v)); best[j] = v[k] + (cut[j] if j < n else 0); back[j] = i[k]
    out = [n]
    while out[-1]: out.append(int(back[out[-1]]))
    return out[::-1]


def tiles(grey, symbols):
    """Cut the render by rows, then each row band by columns, so that an enlarged piece fits the screen at 100%. Cuts go
    through blank lines. All ink of the page is in some tile; a box belongs to the tile holding its centre.
    Returns ([(row, col, n_rows, n_cols, rectangle in render pixels, own box indices, foreign box indices)], stats)."""
    boxes = [px_box(s) for s in symbols]; ink = grey < 235
    for b in boxes:
        x0, y0, x1, y1 = int_box(b, grey.shape); ink[y0:y1, x0:x1] = True      # a box counts as occupied
    ys, xs = np.nonzero(ink); X0, Y0, X1, Y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    ink = ink[Y0:Y1, X0:X1]
    cw = (TILE_W - 2 * TILE_M) // ZOOM - 2 * TILE_PAD; ch = (TILE_H - TILE_HEAD - 2 * TILE_M) // ZOOM - 2 * TILE_PAD
    centre = [((b[0] + b[2]) / 2 - X0, (b[1] + b[3]) / 2 - Y0) for b in boxes]
    rows = cut_points(ink.sum(1), ch); out = []; stats = collections.Counter()
    stats['cuts through ink'] += sum(bool(ink[y].any()) for y in rows[1:-1])
    bands = [(a, b) for a, b in zip(rows, rows[1:]) if ink[a:b].any()]
    for r, (a, b) in enumerate(bands, 1):
        band = ink[a:b]; cols = cut_points(band.sum(0), cw)
        stats['cuts through ink'] += sum(bool(band[:, x].any()) for x in cols[1:-1])
        cells = [(c, d) for c, d in zip(cols, cols[1:]) if band[:, c:d].any()]
        for k, (c, d) in enumerate(cells, 1):
            own = [i for i, (cx, cy) in enumerate(centre) if c <= cx < d and a <= cy < b]
            yy, xx = np.nonzero(band[:, c:d])          # shrink the cell to its ink
            q = [(X0 + c + xx.min(), Y0 + a + yy.min(), X0 + c + xx.max() + 1, Y0 + a + yy.max() + 1)]
            q = np.array(q + [int_box(boxes[i], grey.shape) for i in own])   # an own box is always whole
            rect = (int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 2].max()), int(q[:, 3].max()))
            out.append((r, k, len(bands), len(cells), rect, own, (X0 + c, Y0 + a, X0 + d, Y0 + b)))
    # a symbol that a cut went through (no blank line there) is shown whole by widening the tile that holds its centre
    n, _, st, _ = cv2.connectedComponentsWithStats((grey < 235).astype(np.uint8), connectivity=8)
    for x, y, w, h in st[1:n, :4]:
        if w > cw or h > ch or any(t[4][0] <= x and t[4][1] <= y and t[4][2] >= x + w and t[4][3] >= y + h for t in out): continue
        for j, (r, k, nr, nc, q, own, cell) in enumerate(out):
            if cell[0] <= x + w / 2 < cell[2] and cell[1] <= y + h / 2 < cell[3]:
                out[j] = (r, k, nr, nc, (min(q[0], int(x)), min(q[1], int(y)), max(q[2], int(x + w)), max(q[3], int(y + h))), own, cell)
    for j, (r, k, nr, nc, q, own, _) in enumerate(out):
        seen = [i for i, b in enumerate(boxes) if i not in own and b[0] < q[2] and b[2] > q[0] and b[1] < q[3] and b[3] > q[1]]
        stats['neighbour boxes in view'] += len(seen); out[j] = (r, k, nr, nc, q, own, seen)
    stats['tiles'] = len(out)
    return out, stats


def tile_image(grey, symbols, rect, own, foreign, title):
    """One tile: the piece of the render with a white rim for the labels, annotated, on a TILE_W x TILE_H canvas (the same
    size for all, so a viewer shows them at one scale). Returns (image, label stats)."""
    P = TILE_PAD; x0, y0, x1, y1 = rect
    piece = cv2.copyMakeBorder(grey[y0:y1, x0:x1], P, P, P, P, cv2.BORDER_CONSTANT, value=255)
    shift = lambda i: tuple(v - o + P for v, o in zip(px_box(symbols[i]), (x0, y0, x0, y0)))
    body, st = annotate(piece, [symbols[i] for i in own], [shift(i) for i in own], own, [shift(i) for i in foreign])
    can = np.full((max(TILE_H, body.shape[0] + TILE_HEAD + 2 * TILE_M), max(TILE_W, body.shape[1] + 2 * TILE_M), 3), 255, np.uint8)
    can[TILE_HEAD + TILE_M:TILE_HEAD + TILE_M + body.shape[0], TILE_M:TILE_M + body.shape[1]] = body
    cv2.putText(can, title + ('   grey box: listed in a neighbouring tile' if foreign else ''), (10, 24), FONT, 0.5 if foreign else 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    x = can.shape[1] - 560
    for name, text in LEGEND:
        cv2.putText(can, text, (x, 24), FONT, 0.45, COLOURS[name], 1, cv2.LINE_AA); x += cv2.getTextSize(text, FONT, 0.45, 1)[0][0] + 20
    cv2.line(can, (0, TILE_HEAD - 2), (can.shape[1], TILE_HEAD - 2), (0, 0, 0), 1)
    return can, st


def overlay_name(x):
    return f"pages/{x['page_key']}_{os.path.splitext(x['file'])[0]}_p{x['page']}.jpg"


def tile_name(key, r, c):
    return f'pages/tiles/{key}/{key}_r{r:02d}c{c:02d}.jpg'


def write_page(x, grey, syms):
    """Full-page overlay + tiles of one sampled page; returns the tile file of every box."""
    key = x['page_key']
    img, st = overlay(grey, syms, f"{key}  {x['file']} page {x['page']}   box_id = {key}-b<number>   ({len(syms)} boxes)")
    cv2.imwrite(f'{AUDIT}/{overlay_name(x)}', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    d = f'{AUDIT}/pages/tiles/{key}'; os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if re.fullmatch(rf'{key}_r\d\dc\d\d\.jpg', f): os.remove(f'{d}/{f}')   # tiles of an earlier run
    T, ts = tiles(grey, syms); where = {}
    for r, c, nr, nc, rect, own, foreign in T:
        name = tile_name(key, r, c)
        im, tst = tile_image(grey, syms, rect, own, foreign, f'{key}  row {r} of {nr}, column {c} of {nc}   box_id = {key}-b<number>')
        cv2.imwrite(f'{AUDIT}/{name}', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        ts['tile labels overlapping'] += tst['overlapping']; ts['larger than the screen size'] += im.shape[:2] != (TILE_H, TILE_W)
        where.update({i: name for i in own})
    assert sorted(where) == list(range(len(syms))), f'{key}: a box is in no tile'
    print(f"{key} {x['file']} p{x['page']}: {len(syms)} boxes, image {img.shape[1]}x{img.shape[0]}, labels {dict(st)}, {dict(ts)}", flush=True)
    return where


def cmd_pages(a):
    sample = read_csv(f'{AUDIT}/sample.csv', SAMPLE_COLS)
    if a.preview:
        todo = [x for x in sample if x['page_key'] in a.preview]
        if len(todo) != len(set(a.preview)): sys.exit('unknown page key in --preview')
    else:
        for n in ('sheet', 'errors', 'missing'):
            if os.path.exists(f'{AUDIT}/{n}.csv'): sys.exit(f'{AUDIT}/{n}.csv exists; not overwritten')
        todo = sample
    os.makedirs(f'{AUDIT}/pages', exist_ok=True); sheet = []
    for x in todo:
        pi = int(x['page']); pdf = os.path.join(PDFS, x['file'])
        syms = extract_pdf(pdf)[0][pi]['symbols']
        assert len(syms) == int(x['n_symbols']), f'{x["file"]}: symbol count changed'
        where = write_page(x, render(pdf, pi, DPI), syms)
        for i, s in enumerate(syms):
            raw = px_box(s, 0)
            sheet.append({'page_key': x['page_key'], 'file': x['file'], 'page': pi, 'box_id': f"{x['page_key']}-b{i:04d}", 'class': s['cls'],
                          'type': box_type(s['cls']), **{f'{k}_pt': v for k, v in zip(('x0', 'y0', 'x1', 'y1'), s['box'])},
                          **{f'{k}_px': round(v, 2) for k, v in zip(('x0', 'y0', 'x1', 'y1'), raw)}, 'overlay': overlay_name(x), 'tile': where[i]})
    if a.preview: return
    write_new(f'{AUDIT}/sheet.csv', SHEET_COLS, sheet)
    write_new(f'{AUDIT}/errors.csv', ERROR_COLS, [])
    write_new(f'{AUDIT}/missing.csv', MISSING_COLS, [])
    print(f'sheet.csv: {len(sheet)} boxes (sum of n_symbols: {sum(int(x["n_symbols"]) for x in sample)})')


# ---------------------------------------------------------------- 3. automatic checks
def check_empty(img, boxes):
    """(a) indices of boxes without a single dark pixel, with the darkest grey value inside."""
    out = []
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = int_box(b, img.shape); crop = img[y0:y1, x0:x1]
        if crop.size == 0 or not (crop < DARK).any(): out.append((i, int(crop.min()) if crop.size else 255))
    return out


def check_uncovered(img, label_boxes, text_boxes, hdig):
    """(b) note- or mark-sized ink components (largest side 0.25 - 2.5 digit heights) outside the unlabelled text, with
    less than half of their ink inside label boxes. Returns [(box, share of ink inside labels)]."""
    ink = (img < DARK).astype(np.uint8)
    for b in text_boxes:
        x0, y0, x1, y1 = int_box((b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), img.shape); ink[y0:y1, x0:x1] = 0
    lab = np.zeros(img.shape, bool)
    for b in label_boxes:
        x0, y0, x1, y1 = int_box(b, img.shape); lab[y0:y1, x0:x1] = True
    n, comp, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    total = np.bincount(comp.ravel(), minlength=n); inside = np.bincount(comp[lab], minlength=n); out = []
    for k in range(1, n):
        x, y, w, h = st[k, :4]; share = inside[k] / total[k]
        if 0.25 * hdig <= max(w, h) <= 2.5 * hdig and share < 0.5: out.append(((x, y, x + w, y + h), float(share)))
    return out


def cmd_deletion(a):
    """Blind spot of check (b): on 60 pages outside the sample (random.Random(0)), remove 20 labels per page and count how
    many of the removed symbols (b) then flags. -> audit/b_deletion.csv"""
    sampled = {(x['file'], int(x['page'])) for x in read_csv(f'{AUDIT}/sample.csv', SAMPLE_COLS)}
    pool = [p for p in load_pages() if (p['file'], p['page']) not in sampled]; rng = random.Random(0)
    removed, found = collections.Counter(), collections.Counter()
    for p in rng.sample(pool, 60):
        pdf = os.path.join(PDFS, p['file']); img = render(pdf, p['page'], DPI); syms = p['symbols']
        text = [tuple(v * SC for v in b) for b in text_layer(pdf)[p['page']][1]]; boxes = [px_box(s) for s in syms]
        drop = set(rng.sample(range(len(syms)), min(20, len(syms))))
        got = check_uncovered(img, [b for i, b in enumerate(boxes) if i not in drop], text, digit_height(syms))
        for i in drop:
            c = syms[i]['cls']; k = c if c == 'pin' or c in MARK_CLASSES else f'{box_type(c)} (digits)'
            removed[k] += 1; found[k] += any(iou(boxes[i], g[0]) > 0 for g in got)
    rows = [{'symbols': k, 'removed': removed[k], 'found': found[k]} for k in sorted(removed, key=lambda k: -removed[k])]
    write_new(f'{AUDIT}/b_deletion.csv', DELETION_COLS, rows)
    for r in rows: print(f'{r["symbols"]:<16}{r["found"]:>4} / {r["removed"]} found')


def text_layer(pdf_path):
    """Per page: (labelled chars as extract_pdf sees them, boxes of every other character, codes of unlabelled notation chars)."""
    pdf = pdfium.PdfDocument(pdf_path); buf = ctypes.create_string_buffer(256); flags = ctypes.c_int(); out = []
    for pi in range(len(pdf)):
        page = pdf[pi]; W, H = page.get_size(); rot = page.get_rotation(); tp = page.get_textpage()
        uw, uh = (H, W) if rot in (90, 270) else (W, H); cx0, cy0 = page.get_cropbox()[:2]
        lab, other, codes = [], [], collections.Counter()
        for i in range(tp.count_chars()):
            R.FPDFText_GetFontInfo(tp, i, buf, 256, ctypes.byref(flags)); fn = buf.value
            notation = b'Balungan' in fn or bool(re.match(rb'^(?:[A-Z]{6}\+)?TT[0-9A-Fa-f]+o00$', fn))
            code = chr(R.FPDFText_GetUnicode(tp, i))
            if code.isspace(): continue
            l, b, r, t = tp.get_charbox(i)
            box = [round(v, 2) for v in to_display(l - cx0, b - cy0, r - cx0, t - cy0, rot, uw, uh)]
            if notation and class_of(code) is not None and r - l >= 0.3 and t - b >= 0.3: lab.append({'code': code, 'box': box})
            else:
                other.append(box)
                if notation: codes[code] += 1
        out.append((lab, other, codes))
    return out


def size_outliers(items, floor=0.02, limit=3.5):
    """(c) items = [(class, log width / hdig, log height / hdig)]. Robust z = |x - median| / (1.4826 MAD), per class, the
    scale never below `floor` (identical font glyphs give MAD = 0). Returns {index: (z_w, z_h)} with max z > limit."""
    by = collections.defaultdict(list)
    for i, (c, _, _) in enumerate(items): by[c].append(i)
    out = {}
    for c, idx in by.items():
        V = np.array([items[i][1:] for i in idx]); med = np.median(V, 0)
        scale = np.maximum(1.4826 * np.median(np.abs(V - med), 0), floor); z = np.abs(V - med) / scale
        for i, zz in zip(idx, z):
            if zz.max() > limit: out[i] = (float(zz[0]), float(zz[1]))
    return out


def order_check(symbols):
    """(d) notes: PDF text order vs the layout reading order of the true boxes; marks: attached by position vs by text order."""
    notes = [i for i, s in enumerate(symbols) if s['cls'] not in MARK_CLASSES]
    if not notes: return []
    tok = lambda n, o: n + o
    text = [tok(r['note'], r['octave']) for r in reference_text_order(symbols)]
    where = {tuple(symbols[i]['box']): i for i in notes}
    layout_n = [n for row in assemble([{'cls': s['cls'], 'box': tuple(s['box'])} for s in symbols]) for n in row]
    layout = [tok(n['note'], n['octave']) for n in layout_n]
    out = []
    d, _ = align(text, layout)
    if d:
        k = next((j for j, (x, y) in enumerate(zip(text, layout)) if x != y), min(len(text), len(layout)) - 1)
        out.append({'kind': 'note order', 'sym_index': notes[k], 'class': symbols[notes[k]]['cls'], 'other': f'layout reads {layout[k]} (box {where.get(tuple(layout_n[k]["box"]), "?")})',
                    'value': f'edit distance {d} of {len(text)}; first difference at note {k}'})
    by_pos, by_text = reference(symbols), reference_text_order(symbols)
    diff = [j for j, (p, t) in enumerate(zip(by_pos, by_text)) if set(p['marks']) != set(t['marks'])]
    if diff:
        j = diff[0]
        out.append({'kind': 'mark order', 'sym_index': notes[j], 'class': symbols[notes[j]]['cls'], 'other': f'by position {by_pos[j]["marks"]} / by text {by_text[j]["marks"]}',
                    'value': f'{len(diff)} of {len(by_pos)} notes differ; first at note {j}'})
    return out


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0: return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def disagreements(symbols, boxes, dets, hi=0.8):
    """(e) greedy one-to-one match by IoU >= 0.5. e1: confident, matched, other class. e2: confident, no label with IoU >= 0.3."""
    pairs = sorted(((iou(b, d['box']), i, j) for i, b in enumerate(boxes) for j, d in enumerate(dets)), reverse=True)
    li, dj, match = set(), set(), {}
    for v, i, j in pairs:
        if v < 0.5: break
        if i in li or j in dj: continue
        li.add(i); dj.add(j); match[j] = i
    out = []
    for j, d in enumerate(dets):
        if d['conf'] < hi: continue
        if j in match:
            i = match[j]
            if d['cls'] != symbols[i]['cls']: out.append(('e1 other class', i, d, boxes[i]))
        elif max((iou(b, d['box']) for b in boxes), default=0.0) < 0.3: out.append(('e2 no label', None, d, d['box']))
    return out


def printed_dets(page, img, model_box):
    """Printed-only model on the clean render; cached once, never overwritten."""
    path = f"{DET_CACHE}/{os.path.splitext(page['file'])[0]}_p{page['page']}.json"
    if not os.path.exists(path):
        from reader_r7 import set_deterministic, _load, MD5, THREADS
        from predict_page import read_page
        if model_box[0] is None:
            set_deterministic(THREADS); model_box[0] = _load(PRINTED_W, MD5['old'])
        dets = read_page(model_box[0], cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0.25, normalise=False)
        meta = {'file': page['file'], 'page': page['page'], 'dpi': DPI, 'conf': 0.25, 'threads': THREADS, 'weights_md5': MD5['old'], 'dets': dets}
        os.makedirs(DET_CACHE, exist_ok=True)
        with open(path + '.tmp', 'w') as f: json.dump(meta, f)
        os.replace(path + '.tmp', path)
    return json.load(open(path))['dets']


def thumb(img, box, hdig, path):
    m = 3 * hdig
    x0, y0, x1, y1 = int_box((box[0] - m, box[1] - m, box[2] + m, box[3] + m), img.shape)
    crop = cv2.cvtColor(cv2.resize(img[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(crop, (int((box[0] - x0) * ZOOM) - 2, int((box[1] - y0) * ZOOM) - 2), (int((box[2] - x0) * ZOOM) + 2, int((box[3] - y0) * ZOOM) + 2), (0, 0, 255), 1)
    cv2.imwrite(path, crop)


def cmd_flags(a):
    checks = [c for c in 'abcde' if c in a.checks]
    for c in checks:
        if os.path.exists(f'{AUDIT}/auto_flags_{c}.csv'): sys.exit(f'{AUDIT}/auto_flags_{c}.csv exists; not overwritten')
        os.makedirs(f'{AUDIT}/flags_thumbs/{c}', exist_ok=True)
    pages = load_pages(); rows = {c: [] for c in checks}; codes = collections.Counter(); model = [None]; n_e = 0

    def add(c, page, img, hdig, box, **kw):
        fid = f'{c}{len(rows[c]) + 1:05d}'; t = f'flags_thumbs/{c}/{fid}.jpg'; thumb(img, box, hdig, f'{AUDIT}/{t}')
        rows[c].append({'flag_id': fid, 'file': page['file'], 'page': page['page'], 'split': page['split'], 'sym_index': '', 'class': '', 'other': '',
                        **{f'{k}_px': round(float(v), 1) for k, v in zip(('x0', 'y0', 'x1', 'y1'), box)}, 'thumb': t, 'confirmed': '', **kw})

    outliers = {}
    if 'c' in checks:
        keys, items = [], []
        for n, p in enumerate(pages):
            h = digit_height(p['symbols'])
            for i, s in enumerate(p['symbols']):
                b = px_box(s, 0); keys.append((n, i)); items.append((s['cls'], math.log((b[2] - b[0]) / h), math.log((b[3] - b[1]) / h)))
        for k, z in size_outliers(items).items(): outliers.setdefault(keys[k][0], []).append((keys[k][1], z))
    layer = {}
    for n, p in enumerate(pages):
        pdf = os.path.join(PDFS, p['file']); syms = p['symbols']; hdig = digit_height(syms)
        img = render(pdf, p['page'], DPI); boxes = [px_box(s) for s in syms]
        if 'a' in checks:
            for i, darkest in check_empty(img, boxes):
                add('a', p, img, hdig, boxes[i], kind='empty box', sym_index=i, **{'class': syms[i]['cls']}, value=f'darkest grey {darkest}')
        if 'b' in checks:
            if p['file'] not in layer: layer[p['file']] = text_layer(pdf)
            lab, other, cnt = layer[p['file']][p['page']]; codes.update(cnt)
            assert [(s['code'], s['box']) for s in syms] == [(s['code'], s['box']) for s in lab], f'{p["file"]} p{p["page"]}: text layer differs from extract_pdf'
            for box, share in check_uncovered(img, boxes, [tuple(v * SC for v in b) for b in other], hdig):
                add('b', p, img, hdig, box, kind='uncovered ink', value=f'share inside labels {share:.2f}; size {box[2] - box[0]}x{box[3] - box[1]} px, digit {hdig:.0f} px')
        if 'c' in checks:
            for i, (zw, zh) in sorted(outliers.get(n, [])):
                add('c', p, img, hdig, boxes[i], kind='size outlier', sym_index=i, **{'class': syms[i]['cls']}, value=f'z width {zw:.1f}, z height {zh:.1f}')
        if 'd' in checks:
            for r in order_check(syms): add('d', p, img, hdig, boxes[r['sym_index']], **r)
        if 'e' in checks and p['split'] == 'train':
            n_e += 1
            for kind, i, d, box in disagreements(syms, boxes, printed_dets(p, img, model)):
                add('e', p, img, hdig, box, kind=kind, sym_index='' if i is None else i, **{'class': '' if i is None else syms[i]['cls']},
                    other=d['cls'], value=f'conf {d["conf"]:.3f}')
        if (n + 1) % 25 == 0: print(f'{n + 1}/{len(pages)} pages; flags so far {({c: len(r) for c, r in rows.items()})}', flush=True)
    total = sum(len(p['symbols']) for p in pages)
    for c in checks:
        write_new(f'{AUDIT}/auto_flags_{c}.csv', FLAG_COLS, rows[c])
        kinds = collections.Counter(r['kind'] for r in rows[c])
        print(f'({c}) {len(rows[c])} flags {dict(kinds)} on {len({(r["file"], r["page"]) for r in rows[c]})} pages')
    print(f'{len(pages)} pages, {total} labels' + (f'; (e) on {n_e} train pages' if 'e' in checks else ''))
    if 'b' in checks: print('unlabelled notation codes masked in (b):', dict(codes.most_common()))


# ---------------------------------------------------------------- 4. score
def wilson(k, n, z=Z):
    if n == 0: return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; mid = (p + z * z / (2 * n)) / d; half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


METRICS = {'precision': ('correct', 'boxes'), 'recall': ('correct', 'real'), 'class accuracy': ('cls_ok', 'box_ok')}


def tally(sample, sheet, errors, missing):
    """Validate the marks and count per done page. Returns (counts per page_key, warnings, errors kept, missing kept)."""
    bad = []; boxes = {r['box_id']: r for r in sheet}; keys = {x['page_key'] for x in sample}
    for x in sample:
        if x['done'] not in ('', '0', '1'): bad.append(f"sample.csv {x['page_key']}: done = {x['done']!r} (use 1, 0 or blank)")
    done = {x['page_key'] for x in sample if x['done'] == '1'}
    seen = set()
    for n, e in enumerate(errors, 2):
        at = f'errors.csv line {n} ({e["box_id"]})'
        if e['box_id'] not in boxes: bad.append(f'{at}: box_id not in sheet.csv'); continue
        if boxes[e['box_id']]['page_key'] != e['page_key']: bad.append(f'{at}: box belongs to {boxes[e["box_id"]]["page_key"]}, page_key says {e["page_key"]!r}')
        if e['error'] not in ('box', 'class'): bad.append(f'{at}: error = {e["error"]!r} (use box or class)')
        if e['error'] == 'class' and e['correct_class'] not in CLASSES: bad.append(f'{at}: correct_class {e["correct_class"]!r} is not a class')
        if e['box_id'] in seen: bad.append(f'{at}: box listed twice')
        seen.add(e['box_id'])
    for n, m in enumerate(missing, 2):
        at = f'missing.csv line {n} ({m["near_box_id"]})'
        if m['near_box_id'] not in boxes: bad.append(f'{at}: near_box_id not in sheet.csv'); continue
        if boxes[m['near_box_id']]['page_key'] != m['page_key'] or m['page_key'] not in keys: bad.append(f'{at}: box belongs to {boxes[m["near_box_id"]]["page_key"]}, page_key says {m["page_key"]!r}')
        if m['class'] not in CLASSES: bad.append(f'{at}: class {m["class"]!r} is not a class')
    if bad: sys.exit('score refused:\n  ' + '\n  '.join(bad))
    warn = [f'errors.csv {e["box_id"]}: page {e["page_key"]} is not done, row not counted' for e in errors if e['page_key'] not in done]
    warn += [f'missing.csv near {m["near_box_id"]}: page {m["page_key"]} is not done, row not counted' for m in missing if m['page_key'] not in done]
    errors = [e for e in errors if e['page_key'] in done]; missing = [m for m in missing if m['page_key'] in done]
    C = {k: collections.Counter() for k in sorted(done)}
    kind = {e['box_id']: e['error'] for e in errors}
    for r in sheet:
        if r['page_key'] not in done: continue
        c = C[r['page_key']]; k = kind.get(r['box_id'])
        c['boxes'] += 1; c['correct'] += k is None; c['box_ok'] += k != 'box'; c['cls_ok'] += k is None; c['real'] += k != 'box'
    for m in missing: C[m['page_key']]['real'] += 1; C[m['page_key']]['missing'] += 1
    return C, warn, errors, missing


def pooled(C, keys, metric):
    num, den = METRICS[metric]
    return sum(C[k][num] for k in keys), sum(C[k][den] for k in keys)


def boot_weighted(groups, weights, seed=SEED, n=BOOT):
    """groups: {stratum: (num per page, den per page)}. Estimate sum_h W_h p_h and its percentile interval from a page
    bootstrap inside each stratum (stratum sizes kept)."""
    rng = np.random.default_rng(seed); est = 0.0; draws = np.zeros(n)
    for h, (num, den) in groups.items():
        num, den = np.asarray(num, float), np.asarray(den, float)
        est += weights[h] * num.sum() / den.sum()
        idx = rng.integers(len(num), size=(n, len(num)))
        draws += weights[h] * num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def pct(v):
    return '-' if v != v else f'{100 * v:.2f}%'


def cell(k, n):
    if n == 0: return '-'
    lo, hi = wilson(k, n)
    return f'{pct(k / n)} [{pct(lo)}, {pct(hi)}] ({k}/{n})'


def zero_upper(n, alpha=0.05):
    """One-sided 95% Clopper-Pearson upper bound on an error rate when 0 of n are errors: 1 - alpha^(1/n)."""
    return 1 - alpha ** (1 / n) if n else float('nan')


def bound(v):
    return f'{100 * v:.3g}%'


def figure(k, n):
    """A cell of the main table: Wilson, and for zero errors the upper bound on the error rate."""
    return cell(k, n) + (f'; 0 errors, error rate ≤ {bound(zero_upper(n))} †' if n and k == n else '')


def score_report(sample, sheet, errors, missing, flags, deletion):
    C, warn, errors, missing = tally(sample, sheet, errors, missing)
    if not C: sys.exit('no page has done = 1 in sample.csv')
    L = ['# Label audit: score', '', f'Pages marked done: {len(C)} of {len(sample)}. Errors listed: {len(errors)} '
         f'({dict(collections.Counter(e["error"] for e in errors))}). Missing symbols listed: {len(missing)}.', '']
    L += [f'WARNING: {w}' for w in warn] + ([''] if warn else [])
    head = ['| | pages | boxes | precision | recall | class accuracy |', '|---|---|---|---|---|---|']
    L += head
    by = {s: [x['page_key'] for x in sample if x['stratum'] == s and x['page_key'] in C] for s in STRATA}
    info = {x['stratum']: x for x in sample}
    present = [s for s in STRATA if s in info]
    empty = [s for s in present if not by[s]]
    nbox = lambda keys: sum(C[k]['boxes'] for k in keys)
    if empty:
        L.append(f'| **stratum-weighted overall** | not computed: no done page in {", ".join(empty)} | | | | |')
    else:
        total = sum(int(info[s]['stratum_pages']) for s in present); W = {s: int(info[s]['stratum_pages']) / total for s in present}
        cells = []
        for m in METRICS:
            est, lo, hi = boot_weighted({s: ([C[k][METRICS[m][0]] for k in by[s]], [C[k][METRICS[m][1]] for k in by[s]]) for s in present}, W)
            count = {s: pooled(C, by[s], m) for s in present}
            if all(k == n for k, n in count.values()):   # no error anywhere: a bootstrap interval would be [100%, 100%]
                cells.append(f'**{pct(est)}** (bootstrap interval degenerate); 0 errors, error rate ≤ {bound(sum(W[s] * zero_upper(count[s][1]) for s in present))} † ‡')
            else: cells.append(f'**{pct(est)}** [{pct(lo)}, {pct(hi)}]')
        L.append(f'| **stratum-weighted overall** (weights = share of {total} pages; stratified page bootstrap) | {len(C)} | {nbox(C)} | ' + ' | '.join(cells) + ' |')
    L.append(f'| unweighted pooled (sample as drawn, special forms oversampled); Wilson | {len(C)} | {nbox(C)} | ' + ' | '.join(figure(*pooled(C, C, m)) for m in METRICS) + ' |')
    cells = []
    for m in METRICS:
        _, lo, hi = boot_weighted({'all': ([C[k][METRICS[m][0]] for k in C], [C[k][METRICS[m][1]] for k in C])}, {'all': 1.0})
        k, n = pooled(C, C, m); cells.append('degenerate (0 errors)' if k == n else f'[{pct(lo)}, {pct(hi)}]')
    L.append('| unweighted pooled; page-cluster bootstrap interval (sensitivity) | | | ' + ' | '.join(cells) + ' |')
    clean = sum(C[k]['correct'] == C[k]['boxes'] and not C[k]['missing'] for k in C)
    L.append(f'| pages with no error at all (no box, class or missing row); unweighted, Wilson over pages | {len(C)} | | share of pages: {cell(clean, len(C))} | - | - |')
    for s in present:
        L.append(f'| stratum {s} ({info[s]["stratum_pages"]} pages in all) | {len(by[s])} | {nbox(by[s])} | ' + ' | '.join(figure(*pooled(C, by[s], m)) for m in METRICS) + ' |')
    for sp in ('train', 'val', 'test'):
        keys = [x['page_key'] for x in sample if x['split'] == sp and x['page_key'] in C]
        L.append(f'| split {sp} (unweighted) | {len(keys)} | {nbox(keys)} | ' + ' | '.join(figure(*pooled(C, keys, m)) for m in METRICS) + ' |')
    L += ['', '† One-sided 95% Clopper-Pearson upper bound on the error rate, 1 - 0.05^(1/n): in the precision column the box error rate, in the recall '
          'column the miss rate, in the class column the class error rate. It treats the n boxes as independent. Boxes within a page are NOT independent '
          '(same file, font and layout), so the true uncertainty is larger than this bound shows.',
          '', '‡ For the weighted figure: the sum over strata of weight x stratum bound (n = that stratum\'s boxes), a conservative way to combine them.']
    if not empty:
        tot = sum(int(info[s]['stratum_symbols']) for s in present)
        L += ['', 'For comparison, weighted by each stratum\'s share of all labelled boxes instead of pages (point estimate only): ' + ', '.join(
            f'{m} {pct(sum(int(info[s]["stratum_symbols"]) / tot * pooled(C, by[s], m)[0] / pooled(C, by[s], m)[1] for s in present))}' for m in METRICS) + '.']
    # by type and class
    done_rows = [r for r in sheet if r['page_key'] in C]; kind = {e['box_id']: e['error'] for e in errors}
    miss_c = collections.Counter(m['class'] for m in missing)
    for title, key, mkey in (('type', lambda r: r['type'], box_type), ('class', lambda r: r['class'], lambda c: c)):
        L += ['', f'## By {title} (unweighted, Wilson; for a box listed with a class error, its class is the labelled one)', '',
              f'| {title} | boxes | box errors | class errors | missing | precision | recall |', '|---|---|---|---|---|---|---|']
        miss = collections.Counter()
        for c, n in miss_c.items(): miss[mkey(c)] += n
        names = ['note', 'octave', 'mark'] if title == 'type' else [c for c in CLASSES if any(r['class'] == c for r in done_rows) or miss[c]]
        for nm in names:
            rr = [r for r in done_rows if key(r) == nm]; be = sum(kind.get(r['box_id']) == 'box' for r in rr); ce = sum(kind.get(r['box_id']) == 'class' for r in rr)
            ok = len(rr) - be - ce
            L.append(f'| {nm} | {len(rr)} | {be} | {ce} | {miss[nm]} | {cell(ok, len(rr))} | {cell(ok, len(rr) - be + miss[nm])} |')
    L += flag_report(sample, sheet, errors, missing, flags, set(C))
    L += ['', '## Read these numbers with care', '',
          '- Wilson intervals treat boxes as independent, but boxes share pages, so they are too narrow. The bootstrap intervals resample pages.',
          '- The special strata have few pages (sampak 3 of 5), so their intervals are wide, and a bootstrap over 3 pages is crude. A stratum with no error at all gives a zero-width bootstrap contribution.',
          '- The weights are page shares: the weighted figure describes a page drawn at random by stratum, not an exact share of all boxes.',
          '- Recall counts only the missing symbols that were noticed and listed.',
          '- Check (b) has a measured blind spot. In a deletion test (labels removed on 60 pages outside the sample, audit/b_deletion.csv) it found, '
          'of the removed symbols: ' + ', '.join(f'{r["symbols"]} {r["found"]}/{r["removed"]}' for r in deletion) + '. It misses a symbol whose ink '
          'mostly lies inside another label box or joins a neighbouring line. Zero (b) flags does NOT mean that no marks are missing.',
          '- (e) uses the model that was trained on these pages: agreement with a label proves nothing.']
    return '\n'.join(L) + '\n'


def flag_report(sample, sheet, errors, missing, flags, done):
    L = ['', '## Automatic checks (all pages)', '', '| check | flagged | reviewed | confirmed | confirmed / reviewed (Wilson) |', '|---|---|---|---|---|']
    for c, rows in sorted(flags.items()):
        bad = [r['flag_id'] for r in rows if r['confirmed'].lower() not in ('', 'y', 'n')]
        if bad: sys.exit(f'auto_flags_{c}.csv: confirmed must be y, n or blank: {bad[:10]}')
        rev = [r for r in rows if r['confirmed']]; yes = sum(r['confirmed'].lower() == 'y' for r in rev)
        L.append(f'| ({c}) | {len(rows)} | {len(rev)} | {yes} | {cell(yes, len(rev))} |')
    key = {x['page_key']: (x['file'], str(x['page'])) for x in sample}; boxes = {r['box_id']: r for r in sheet}
    box = lambda r: tuple(float(r[f'{k}_px']) for k in ('x0', 'y0', 'x1', 'y1'))
    on = collections.defaultdict(list)
    for c, rows in flags.items():
        if c == 'd': continue
        for r in rows: on[(r['file'], str(r['page']))].append((c, r))
    hit = collections.Counter(); n_err = collections.Counter()
    for e in errors:
        b = boxes[e['box_id']]; i = int(e['box_id'].split('-b')[1]); n_err[e['error']] += 1
        for c, r in on[key[e['page_key']]]:
            same = r['sym_index'] != '' and int(r['sym_index']) == i
            near = e['error'] == 'box' and r['sym_index'] == '' and iou(box(b), box(r)) > 0
            if same or near: hit[e['error']] += 1; break
    for m in missing:
        b = box(boxes[m['near_box_id']]); n_err['missing'] += 1
        hs = [float(r['y1_px']) - float(r['y0_px']) for r in sheet if r['page_key'] == m['page_key'] and r['class'] in '1234567' and len(r['class']) == 1]
        h = float(np.median(hs)) if hs else 20.0
        mid = lambda q: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
        if any(r['sym_index'] == '' and math.dist(mid(b), mid(box(r))) <= 3 * h for c, r in on[key[m['page_key']]]): hit['missing'] += 1
    L += ['', 'Hand-marked errors on the done sample pages that some check (a, b, c, e; not the page-level d) also flagged:', '',
          '| marked | n | also flagged |', '|---|---|---|']
    for k in ('box', 'class', 'missing'): L.append(f'| {k} | {n_err[k]} | {cell(hit[k], n_err[k])} |')
    L.append('')
    L.append('A missing symbol counts as flagged when a (b) or (e2) flag lies within 3 digit heights of its near_box_id (approximate). (e) covers train pages only.')
    return L


def committed(name):
    r = subprocess.run(['git', '-C', ROOT, 'show', f'HEAD:audit/{name}'], capture_output=True, text=True)
    if r.returncode: sys.exit(f'audit/{name} is not committed; commit it before marking')
    return r.stdout


def cmd_score(a):
    sample = read_csv(f'{AUDIT}/sample.csv', SAMPLE_COLS); sheet = read_csv(f'{AUDIT}/sheet.csv', SHEET_COLS)
    if sheet != parse_csv(committed('sheet.csv'), SHEET_COLS, 'HEAD sheet.csv'): sys.exit('score refused: sheet.csv differs from the committed reference list')
    strip = lambda rows: [{k: v for k, v in r.items() if k != 'done'} for r in rows]
    if strip(sample) != strip(parse_csv(committed('sample.csv'), SAMPLE_COLS, 'HEAD sample.csv')): sys.exit('score refused: sample.csv changed outside the done column')
    flags = {c: read_csv(f'{AUDIT}/auto_flags_{c}.csv', FLAG_COLS) for c in 'abcde' if os.path.exists(f'{AUDIT}/auto_flags_{c}.csv')}
    text = score_report(sample, sheet, read_csv(f'{AUDIT}/errors.csv', ERROR_COLS), read_csv(f'{AUDIT}/missing.csv', MISSING_COLS), flags,
                        read_csv(f'{AUDIT}/b_deletion.csv', DELETION_COLS))
    open(f'{AUDIT}/score.md', 'w').write(text); print(text); print(f'-> {AUDIT}/score.md')


# ---------------------------------------------------------------- 5. selftest
def cmd_selftest(a):
    n = [0]
    def check(name, ok):
        n[0] += 1; print(('ok   ' if ok else 'FAIL ') + name)
        if not ok: sys.exit('selftest failed')

    def refused(f):
        try: f()
        except SystemExit as e: return str(e)
        return None
    close = lambda x, y: all(abs(u - v) < 5e-4 for u, v in zip(x, y))
    check('Wilson 0/10, 10/10, 7/10', close(wilson(0, 10), (0, 0.2775)) and close(wilson(10, 10), (0.7225, 1)) and close(wilson(7, 10), (0.3968, 0.8922)))
    # sample
    mk = lambda f, form, laras, ns: {'file': f, 'page': 0, 'split': 'train', 'laras': laras, 'pathet': 'x', 'form': form, 'symbols': [0] * ns}
    pages = ([mk(f's{i}', 'sampak', 'slendro', 100) for i in range(5)] + [mk(f'a{i}', 'ayak', 'slendro', 100) for i in range(16)]
             + [mk(f'g{i}', 'gendhing', 'pelog', 500) for i in range(27)] + [mk(f'h{i}', 'gendhing', 'pelog', 200) for i in range(40)]
             + [mk(f'p{i}', 'ladrang', 'pelog', 200) for i in range(200)] + [mk(f'q{i}', 'ladrang', 'slendro', 200) for i in range(60)])
    s1, s2 = draw_sample(pages), draw_sample(pages[::-1])
    cnt = collections.Counter(r['stratum'] for r in s1)
    check('sample: deterministic, independent of input order', s1 == s2)
    check('sample: 30 distinct pages, quotas 3/3/3 and 17/4', len({r['file'] for r in s1}) == 30 and cnt == {'sampak': 3, 'ayak': 3, 'long_gendhing': 3, 'other_pelog': 17, 'other_slendro': 4})
    check('sample: a short gendhing page is not "long"', stratum_of(mk('x', 'gendhing', 'pelog', 449)) == 'other_pelog')
    # (a), (b)
    img = np.full((100, 200), 255, np.uint8); img[20:40, 20:30] = 0; img[20:40, 100:110] = 0; img[70:72, 5:195] = 0; img[50:60, 150:160] = 0
    check('(a) finds exactly the empty box', [i for i, _ in check_empty(img, [(19, 19, 31, 41), (60, 20, 70, 40)])] == [1])
    got = check_uncovered(img, [(19, 19, 31, 41)], [(150, 50, 160, 60)], 20.0)
    check('(b) finds the uncovered blob only (not the labelled one, the text one or the long rule)', [g[0] for g in got] == [(100, 20, 110, 40)])
    # (c)
    items = [('1', 0.0, 0.0)] * 50 + [('1', 0.5, 0.0), ('1', 0.03, 0.0), ('2', 1.0, 1.0), ('2', 1.0, 1.0)]
    check('(c) flags only the large deviation', set(size_outliers(items)) == {50})
    # (d)
    sym = lambda c, x, y: {'cls': c, 'box': [x, y, x + 5, y + 8]}
    row = [sym('1', 0, 0), sym('2', 10, 0), sym('3', 20, 0), sym('5', 30, 0)]
    check('(d) in-order row passes, swapped text order is flagged', order_check(row) == [] and [r['kind'] for r in order_check([row[1], row[0]] + row[2:])] == ['note order'])
    # (e)
    S = [{'cls': '1'}, {'cls': '2'}]; B = [(0, 0, 10, 10), (20, 0, 30, 10)]
    D = [{'cls': '3', 'box': (0, 0, 10, 10), 'conf': 0.9}, {'cls': '2', 'box': (20, 0, 30, 10), 'conf': 0.9}, {'cls': '5', 'box': (50, 0, 60, 10), 'conf': 0.85}, {'cls': '5', 'box': (70, 0, 80, 10), 'conf': 0.5}]
    check('(e) one other-class and one no-label disagreement', [(k, i) for k, i, _, _ in disagreements(S, B, D)] == [('e1 other class', 0), ('e2 no label', None)])
    # score
    sample = [{'page_key': k, 'file': k, 'page': '0', 'split': 'train', 'stratum': s, 'stratum_pages': str(w), 'stratum_symbols': str(10 * w), 'done': d}
              for k, s, w, d in (('P01', 'sampak', 1, '1'), ('P02', 'sampak', 1, '1'), ('P03', 'other_pelog', 3, '1'), ('P04', 'other_pelog', 3, ''))]
    sheet = [{'page_key': x['page_key'], 'box_id': f"{x['page_key']}-b{i:04d}", 'class': '1', 'type': 'note', 'x0_px': str(20 * i), 'y0_px': '0', 'x1_px': str(20 * i + 10), 'y1_px': '20'} for x in sample for i in range(10)]
    E = lambda b, k, c='', p=None: {'page_key': p or b[:3], 'box_id': b, 'error': k, 'correct_class': c, 'comment': ''}
    M = lambda b, c='2', p=None: {'page_key': p or b[:3], 'near_box_id': b, 'class': c, 'comment': ''}
    errs = [E('P01-b0000', 'box'), E('P01-b0001', 'class', '2'), E('P03-b0000', 'class', '3'), E('P04-b0000', 'box')]
    miss = [M('P03-b0002')]
    C, warn, _, _ = tally(sample, sheet, errs, miss)
    check('tally: sampak precision 18/20, recall 18/19, class accuracy 18/19', [pooled(C, ['P01', 'P02'], m) for m in METRICS] == [(18, 20), (18, 19), (18, 19)])
    check('tally: other_pelog precision 9/10, recall 9/11, class accuracy 9/10', [pooled(C, ['P03'], m) for m in METRICS] == [(9, 10), (9, 11), (9, 10)])
    check('tally: a row on a page that is not done is warned about and not counted', len(warn) == 1 and 'P04' not in C)
    G = {'sampak': ([C['P01']['correct'], C['P02']['correct']], [C['P01']['real'], C['P02']['real']]), 'other_pelog': ([C['P03']['correct']], [C['P03']['real']])}
    est, lo, hi = boot_weighted(G, {'sampak': 0.25, 'other_pelog': 0.75})
    check('weighted recall = 0.25 x 18/19 + 0.75 x 9/11, inside its interval', abs(est - (0.25 * 18 / 19 + 0.75 * 9 / 11)) < 1e-12 and lo <= est <= hi)
    den = {h: sum(g[1]) for h, g in G.items()}
    check('with weights = sample shares the weighted estimate equals the pooled one', abs(boot_weighted(G, {h: d / sum(den.values()) for h, d in den.items()})[0] - 27 / 30) < 1e-12)
    DEL = [{'symbols': 'kenong', 'removed': '113', 'found': '81'}]
    flag = {'flag_id': 'a1', 'file': 'P01', 'page': '0', 'sym_index': '0', 'x0_px': '0', 'y0_px': '0', 'x1_px': '10', 'y1_px': '20', 'confirmed': 'y'}
    rep = score_report(sample, sheet, errs, miss, {'a': [flag]}, DEL)
    check('report: weighted, pooled, strata, splits, flags', all(t in rep for t in ('stratum-weighted overall', 'unweighted pooled', 'stratum sampak', 'split train', '| (a) | 1 | 1 | 1 |', '| box | 1 | 100.00%')))
    check('report: no weighted estimate when a stratum has no done page', 'not computed' in score_report([{**x, 'done': '1' if x['stratum'] == 'sampak' else ''} for x in sample], sheet, errs[:2], [], {}, DEL))
    check('zero-error bound: 1 - 0.05^(1/10) = 25.89%, 1/1000 about 3/n', abs(zero_upper(10) - 0.2589) < 5e-4 and abs(zero_upper(1000) - 0.002991) < 1e-5)
    row = lambda text, start: next(l for l in text.split('\n') if l.startswith(start))
    check('report: pages with no error = 1 of 3 (P02), and the (b) blind spot', '(1/3)' in row(rep, '| pages with no error') and 'kenong 81/113' in rep)
    check('report: no bound on a figure that has errors', '0 errors' not in row(rep, '| stratum other_pelog'))
    clean = score_report(sample, sheet, [], [], {}, DEL)
    want = bound((1 / 4) * zero_upper(20) + (3 / 4) * zero_upper(10))
    check('report, no errors: stratum bounds, weighted bound, no [100%, 100%] interval', f'≤ {bound(zero_upper(20))} †' in row(clean, '| stratum sampak') and f'≤ {want} † ‡' in clean and '[100.00%, 100.00%]' not in clean and '(3/3)' in row(clean, '| pages with no error'))
    for name, e, m in (('unknown box_id', [E('P01-b0099', 'box')], []), ('bad error value', [E('P01-b0000', 'wrong')], []), ('box listed twice', [errs[0], errs[0]], []),
                       ('wrong page_key', [E('P01-b0000', 'box', p='P02')], []), ('bad correct_class', [E('P01-b0000', 'class', '8')], []),
                       ('unknown near_box_id', [], [M('P09-b0000')]), ('bad missing class', [], [M('P01-b0000', 'x')])):
        check(f'score refuses: {name}', refused(lambda: tally(sample, sheet, e, m)) is not None)
    check('CSV with ";" and a BOM is read', parse_csv('﻿page_key;box_id;error;correct_class;comment\nP01;P01-b0000;box;;\n;;;;\n', ERROR_COLS, 't') == [errs[0]])
    with tempfile.TemporaryDirectory() as d:
        write_new(f'{d}/x.csv', ['a'], [{'a': 1}])
        check('an existing CSV is never overwritten', refused(lambda: write_new(f'{d}/x.csv', ['a'], [])) is not None and read_csv(f'{d}/x.csv', ['a']) == [{'a': '1'}])
    o, st = overlay(img, [sym('1', 7, 7), sym('gong', 20, 7)], 't')
    check('overlay: every box gets a label, none overlapping', o.shape == (100 * ZOOM + HEAD, 200 * ZOOM, 3) and sum(st.values()) == 2 and not st['overlapping'])
    grid = np.full((int(900 * SC), int(1600 * SC)), 255, np.uint8); S = []
    for gy in range(20, 880, 40):
        for gx in range(20, 1580, 30):
            S.append(sym('1', gx, gy)); x0, y0, x1, y1 = int_box(px_box(S[-1], 0), grid.shape); grid[y0:y1, x0:x1] = 0
    grid[2000:2010, 100:300] = 0                      # unlabelled ink
    T, ts = tiles(grid, S)
    check('tiles: every box owned by exactly one tile and inside it', sorted(i for t in T for i in t[5]) == list(range(len(S))) and all(
        t[4][0] <= px_box(S[i])[0] + 1 and t[4][1] <= px_box(S[i])[1] + 1 and t[4][2] >= px_box(S[i])[2] - 1 and t[4][3] >= px_box(S[i])[3] - 1 for t in T for i in t[5]))
    done = [tile_image(grid, S, t[4], t[5], t[6], 't') for t in T]
    check('tiles: all of one screen size, no cut through ink or a box, no overlapping label', ts['cuts through ink'] == 0 and ts['neighbour boxes in view'] == 0
          and all(im.shape == (TILE_H, TILE_W, 3) and not q['overlapping'] for im, q in done))
    covered = np.zeros(grid.shape, bool)
    for t in T: covered[t[4][1]:t[4][3], t[4][0]:t[4][2]] = True
    check('tiles: all ink of the page, labelled or not, is in some tile', not ((grid < 235) & ~covered).any())
    occ = np.r_[np.ones(60), np.zeros(10), np.ones(40), np.zeros(2), np.ones(48)]
    c = cut_points(np.zeros(1010), 100)
    ruled = grid.copy(); ruled[20:-20, 5:7] = 0; T2, ts2 = tiles(ruled, S)
    check('tiles: a page-high rule is crossed, no box is', ts2['cuts through ink'] > 0 and ts2['neighbour boxes in view'] == 0)
    check('cut_points: cuts in the blank gaps; fewest, similar pieces', cut_points(occ, 100) == [0, 65, 160]
          and len(c) == 12 and max(np.diff(c)) <= 100 and min(np.diff(c)) >= 85)
    print(f'selftest: {n[0]} checks passed')


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('sample'); sub.add_parser('deletion'); p = sub.add_parser('pages'); p.add_argument('--preview', nargs='+')
    f = sub.add_parser('flags'); f.add_argument('--checks', default='abcde'); sub.add_parser('score'); sub.add_parser('selftest')
    a = ap.parse_args()
    {'sample': cmd_sample, 'deletion': cmd_deletion, 'pages': cmd_pages, 'flags': cmd_flags, 'score': cmd_score, 'selftest': cmd_selftest}[a.cmd](a)


if __name__ == '__main__':
    main()
