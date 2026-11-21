"""Pseudo-labelled real tiles for S3 (PREREG_cv.md, AMENDMENT_CV-A1.md section 6, AMENDMENT_CV-A2.md, AMENDMENT_CV-A3.md).
CV-A3 adds two rules to the run of CV-A2: (a) inside kept bands an unpaired detection that does not overlap a labelled box is masked
(painted with the median gray), duplicates that overlap a labelled box are left as they are; (b) a photo whose source PDF has kenong
glyphs above no digit (class-mapped glyphs the reference sequence cannot represent) gets no pseudo-label copies.

Fold A trains S3-A on W1-W7 (21 photos, 12 copies per photo); fold B trains S3-B on W8-W13 (18 photos, 18 copies per photo).
For the photos of the training fold only:
  1. detect   S2 (cv/S2_WEIGHTS.md, md5 checked) reads the photo with the R7 reader (printed-only model for orientation, deskew,
              CPU, conf 0.25, 8 threads); detections cached ONCE in cache/detections/cv_S2/<ID>.json, never overwritten
  2. align    assemble with the S1 rules ('single'), align the flattened notes to the PDF sequence (full reference for W1-W7,
              truncated to notes_copied for W8-W13). Only the aligned PAIRS are used: the edit distance is discarded and no score
              (SER or other) is computed, stored or printed anywhere in this file.
  3. keep     a row is kept only if: no deletion (no unpaired reference note inside its span, between it and a neighbouring row,
              or before the first / after the last row), every reference mark of its notes is detected, the pairing is not
              ambiguous (a substitution next to an insertion), and every mark has a uniquely identified owner box
  4. label    kept rows: notes get the PDF class (substitutions are relabelled), marks their class; insertions stay unlabelled
  5. mask     everything outside the bands of the kept rows becomes the median gray of the oriented, deskewed photo
  6. copies   rescale to a median digit height of 20 px, then per copy: scale, rotation, contrast, brightness (seed-1 stream
              'real'), tiled with generate_dataset.write_tiles
Nothing under pipeline/ is changed. Mark boxes are recovered by leave-one-out on the frozen assemble() (assemble() returns only
mark names): removing one mark detection and diffing the marks of every note identifies the note(s) it is attached to.

  selftest                                  mechanics, on synthetic detections and on the symbols of printed PDFs (no photo, no S2)
  run --fold {A,B} [--out-root DIR]         the real run; refuses to write into an existing output folder
"""
import argparse, csv, json, math, os, sys, tempfile, shutil
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in (f'{ROOT}/pipeline', f'{ROOT}/scripts', HERE): sys.path.insert(0, p)
import assemble as A
from assemble import assemble, MARK_CLASSES
from eval_sequence import align, reference
from generate_dataset import write_tiles
from classes import CID
from extract import extract_pdf as S2_extract
import predict_page as pp
from reader_r7 import R7Reader, set_deterministic, _load, MD5, OLD_W, THREADS
import synth_s2 as S2
from synth_s2 import A1
from new_writers_eval import check_frozen, RULES, dets_of, save_once
from cv_s1_all39 import photos as all_photos, ref_of

DATA_ROOT = os.path.expanduser('~/Downloads/kepatihan_s3_data')
CACHE = f'{ROOT}/cache/detections/cv_S2'
PREVIEW_DIR = f'{HERE}/preview_pseudo_cva3'
OUT_TAG = 'cva3'                     # output folders fold{A,B}_cva3 (the CV-A2 folders fold{A,B} are left untouched)
S2_PT = os.path.expanduser('~/Downloads/kepatihan_s2_weights/best.pt'); S2_MD5 = 'a909fc4c8226aa906633b39c1400089c'  # cv/S2_WEIGHTS.md
COPIES = {'A': 12, 'B': 18}          # AMENDMENT_CV-A1.md, section 6: fixed, not re-tuned
S2_TRAIN_TILES = 9662                # AMENDMENT_CV-A1.md, section 7 (equal in the Kaggle run, cv/S2_WEIGHTS.md)
PAD = 0.1                            # band padding, in median note-box heights (PREREG_cv.md)
TILE = 640
REASONS = ('deletion', 'mark', 'ambiguous', 'mark_owner', 'no_pair')  # exclusive reason = first that applies, in this order
DIGITS17 = [str(i) for i in range(1, 8)]
OVERLAP_IOU = 0.3                    # CV-A3: an unpaired detection overlaps a labelled box if its centre is inside it or IoU >= this
LONE_X_FRAC, LONE_V_GAP = 0.3, 2.0   # CV-A3: a kenong glyph is attached to a digit if it overlaps it horizontally by > 0.3 digit widths and is within 2 digit heights vertically
EXPECT_EXCLUDED = {'W1P2', 'W3P2', 'W5P1', 'W5P2', 'W8P2', 'W10P3'}  # the photos CV-A3 names; the selftest checks the rule gives exactly these


def train_fold(r): return 'A' if r['writer'] <= 7 else 'B'
def natural(r): return (r['writer'], int(r['ID'].split('P')[1]))


def class_name(note, octave):
    """Inverse of assemble.split_note: ('.', '') -> pin, (p, mid) -> p, (p, low / high) -> p_low / p_high."""
    if note == '.': return 'pin'
    return note if octave == 'mid' else f'{note}_{octave}'


# ------------------------------------------------------------------ CV-A3 rule: glyphs the reference sequence cannot represent
def lone_kenong(symbols):
    """Number of kenong glyphs in the PDF text layer that sit above no digit: no note glyph overlapping it horizontally by more than
    LONE_X_FRAC of the digit width and lying within LONE_V_GAP digit heights vertically. The reference stores marks as a set of classes per
    note, so such a glyph (a second kenong beside each note on the Sampak sheets) is labelled in the printed data but cannot be in it."""
    notes = [s for s in symbols if s['cls'] not in MARK_CLASSES]; n = 0
    for k in (s for s in symbols if s['cls'] == 'kenong'):
        kx0, ky0, kx1, ky1 = k['box']
        n += not any(min(d['box'][2], kx1) - max(d['box'][0], kx0) > LONE_X_FRAC * (d['box'][2] - d['box'][0])
                     and max(0.0, d['box'][1] - ky1, ky0 - d['box'][3]) <= LONE_V_GAP * (d['box'][3] - d['box'][1]) for d in notes)
    return n


_LONE = {}
def photo_lone_kenong(file):
    if file not in _LONE: _LONE[file] = lone_kenong(S2_extract(os.path.join(S2.PDFS, file))[0][0]['symbols'])
    return _LONE[file]


# ------------------------------------------------------------------ 1. detect
class S2Reader(R7Reader):
    """R7 reader (steps of R7Reader.read, unchanged) with the S2 detector instead of the S1 one."""
    def __init__(self, new_w=S2_PT, conf=0.25, threads=THREADS):
        set_deterministic(threads)
        self.old, self.new, self.conf = _load(OLD_W, MD5['old']), _load(new_w, S2_MD5), conf
        import torch
        self.meta = {'reader': 'R7-S2', 'conf': conf, 'threads': torch.get_num_threads(), 'torch': torch.__version__, 'weights_md5': {'old': MD5['old'], 'new': S2_MD5}}


def detect(rows):
    todo = [r for r in rows if not os.path.exists(f'{CACHE}/{r["ID"]}.json')]
    if not todo: print(f'detect: all {len(rows)} photos cached'); return
    reader = S2Reader()
    if reader.meta['threads'] != THREADS: sys.exit(f'torch threads {reader.meta["threads"]}, expected {THREADS}')
    for n, r in enumerate(todo):
        img = cv2.imread(r['photo'])
        if img is None: sys.exit(f'cannot read photo {r["photo"]}')
        save_once(f'{CACHE}/{r["ID"]}.json', {'photo': r['ID'], **reader.read(img)}); print(f'S2 {r["ID"]} read ({n + 1}/{len(todo)})', flush=True)


def oriented_image(photo, meta):
    """The image the detections refer to: rot90 by orient_k, then the deskew rotation, as R7Reader.read did."""
    img = cv2.imread(photo)
    if meta['orient_k']: img = np.ascontiguousarray(np.rot90(img, -meta['orient_k']))
    if meta['redetected']: img = pp._rotate_image(img, meta['skew_deg'])
    return img


# ------------------------------------------------------------------ 2-4. align, keep, label
def mark_owners(dets, rows):
    """owner[(note_box, mark_class)] = index (into dets) of the mark detection attached to that note, or None when it cannot be
    identified (two detections of the class compete for the note). Leave-one-out on the frozen assemble()."""
    base = {n['box']: set(n['marks']) for r in rows for n in r}
    struct = [[n['box'] for n in r] for r in rows]; found = {}
    for mi, d in enumerate(dets):
        if d['cls'] not in MARK_CLASSES: continue
        rows2 = assemble(dets[:mi] + dets[mi + 1:])
        assert [[n['box'] for n in r] for r in rows2] == struct, 'removing a mark detection changed the rows'
        for r in rows2:
            for n in r:
                lost = base[n['box']] - set(n['marks'])
                if lost:
                    assert lost == {d['cls']}, f'removing a {d["cls"]} detection also removed {lost}'
                    found.setdefault((n['box'], d['cls']), []).append(mi)
    return {(box, cls): (found[(box, cls)][0] if len(found.get((box, cls), [])) == 1 else None) for box, ms in base.items() for cls in ms}


def analyse(dets, ref):
    """Rows kept, labels, bands, insertions for one page. dets: [{'cls','box','conf'}], ref: reference() notes."""
    for k, v in RULES['S1'].items(): setattr(A, k, v)
    rows = assemble(dets)
    note_idx = {d['box']: i for i, d in enumerate(dets) if d['cls'] not in MARK_CLASSES}
    assert len(note_idx) == sum(d['cls'] not in MARK_CLASSES for d in dets), 'two note detections share one box'
    flat = [(ri, n) for ri, r in enumerate(rows) for n in r]
    ref_tok = [x['note'] + x['octave'] for x in ref]; pred_tok = [n['note'] + n['octave'] for _, n in flat]
    _, pairs = align(ref_tok, pred_tok)  # the distance is discarded on purpose: no score is computed anywhere
    r2p = dict(pairs); p2r = {j: i for i, j in pairs}
    owner = mark_owners(dets, rows)
    pos = {}
    for j, (ri, _) in enumerate(flat): pos.setdefault(ri, []).append(j)
    flags = [dict.fromkeys(REASONS, False) for _ in rows]; span = {}
    for ri in range(len(rows)):
        P = [p2r[j] for j in pos.get(ri, []) if j in p2r]
        if not P: flags[ri]['no_pair'] = True; continue
        span[ri] = (min(P), max(P))
        if any(i not in r2p for i in range(min(P), max(P) + 1)): flags[ri]['deletion'] = True   # a deletion inside the row
    paired = sorted(span)
    for a_, b_ in zip(paired, paired[1:]):                                                       # unpaired reference notes between two rows
        if span[b_][0] > span[a_][1] + 1: flags[a_]['deletion'] = flags[b_]['deletion'] = True
    if paired:                                                                                   # ... before the first / after the last row
        if span[paired[0]][0] > 0: flags[paired[0]]['deletion'] = True
        if span[paired[-1]][1] < len(ref) - 1: flags[paired[-1]]['deletion'] = True
    for ri in paired:                                                                            # every reference mark detected, owner identified
        for j in pos[ri]:
            if j not in p2r: continue
            n = flat[j][1]; R = set(ref[p2r[j]]['marks']); P = set(n['marks'])
            if R - P: flags[ri]['mark'] = True
            if any(owner.get((n['box'], c)) is None for c in R & P): flags[ri]['mark_owner'] = True
    for j in (j for j, i in p2r.items() if ref_tok[i] != pred_tok[j]):                          # substitution next to an insertion
        for k in (j - 1, j + 1):
            if 0 <= k < len(flat) and k not in p2r:
                for ri in {flat[j][0], flat[k][0]}:
                    if ri in span: flags[ri]['ambiguous'] = True
    kept = [ri for ri in range(len(rows)) if not any(flags[ri].values())]
    hs = [d['box'][3] - d['box'][1] for d in dets if d['cls'] not in MARK_CLASSES and d['cls'] != 'pin']
    hmed = float(np.median(hs)) if hs else 20.0
    labels, labelled, bands = [], set(), {}
    for ri in kept:
        boxes = []
        for j in pos[ri]:
            n = flat[j][1]; boxes.append(n['box'])
            for c in n['marks']:                                    # all attached marks extend the band, labelled or not
                if owner.get((n['box'], c)) is not None: boxes.append(dets[owner[(n['box'], c)]]['box'])
            if j not in p2r: continue                                # an insertion: unlabelled
            i = p2r[j]
            labels.append({'cls': class_name(ref[i]['note'], ref[i]['octave']), 'box': n['box'], 'relabelled': ref_tok[i] != pred_tok[j], 'row': ri}); labelled.add(note_idx[n['box']])
            for c in ref[i]['marks']:
                mi = owner[(n['box'], c)]
                if mi not in labelled: labels.append({'cls': c, 'box': dets[mi]['box'], 'relabelled': False, 'row': ri}); labelled.add(mi)
        b = np.array(boxes, float); pad = PAD * hmed
        bands[ri] = (float(b[:, 0].min() - pad), float(b[:, 1].min() - pad), float(b[:, 2].max() + pad), float(b[:, 3].max() + pad))
    for lab in labels:
        x0, y0, x1, y1 = bands[lab['row']]; b = lab['box']
        assert x0 <= b[0] and y0 <= b[1] and b[2] <= x1 and b[3] <= y1, 'a label box lies outside its band'
    unpaired = [{'cls': d['cls'], 'box': d['box']} for k, d in enumerate(dets) if k not in labelled
                and any(b[0] <= (d['box'][0] + d['box'][2]) / 2 <= b[2] and b[1] <= (d['box'][1] + d['box'][3]) / 2 <= b[3] for b in bands.values())]
    lab_boxes = [l['box'] for l in labels]
    masked = [u for u in unpaired if not overlaps_labelled(u['box'], lab_boxes)]   # CV-A3: neither positive nor negative
    dup = [u for u in unpaired if overlaps_labelled(u['box'], lab_boxes)]            # CV-A3: duplicates of a labelled box stay as they are
    return {'n_rows': len(rows), 'kept': kept, 'flags': flags, 'labels': labels, 'bands': bands, 'insertions': dup, 'masked': masked, 'hmed': hmed}


def overlaps_labelled(box, lab_boxes):
    """CV-A3: the box centre is inside a labelled box, or IoU with a labelled box >= OVERLAP_IOU."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for L in lab_boxes:
        if L[0] <= cx <= L[2] and L[1] <= cy <= L[3]: return True
        iw, ih = min(box[2], L[2]) - max(box[0], L[0]), min(box[3], L[3]) - max(box[1], L[1])
        if iw > 0 and ih > 0:
            inter = iw * ih; union = (box[2] - box[0]) * (box[3] - box[1]) + (L[2] - L[0]) * (L[3] - L[1]) - inter
            if inter / union >= OVERLAP_IOU: return True
    return False


# ------------------------------------------------------------------ 5-6. mask, copies
def masked_gray(img_bgr, bands, holes=(), keep=()):
    """Median gray outside the bands. CV-A3: `holes` (unpaired detections that overlap no labelled box, already padded) are painted with the
    median gray inside the bands, then the `keep` boxes (the labelled boxes) are restored, so a hole never cuts into a label."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY); med = int(np.median(g))  # median colour of the oriented, deskewed photo
    out = np.full_like(g, med); H, W = g.shape
    rect = lambda x0, y0, x1, y1: (max(0, int(math.floor(x0))), max(0, int(math.floor(y0))), min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1))))
    for x0, y0, x1, y1 in bands:
        a, b, c, d = rect(x0, y0, x1, y1); out[b:d, a:c] = g[b:d, a:c]
    for x0, y0, x1, y1 in holes:
        a, b, c, d = rect(x0, y0, x1, y1); out[b:d, a:c] = med
    for x0, y0, x1, y1 in keep:
        a, b, c, d = rect(x0, y0, x1, y1); out[b:d, a:c] = g[b:d, a:c]
    return out, med


def page_mask(img_bgr, ana):
    """Masked gray image of a photo from its analysis: bands of the kept rows, holes for the masked unpaired detections, labels restored."""
    pad = PAD * ana['hmed']
    holes = [(m['box'][0] - pad, m['box'][1] - pad, m['box'][2] + pad, m['box'][3] + pad) for m in ana['masked']]
    return masked_gray(img_bgr, ana['bands'].values(), holes, [l['box'] for l in ana['labels']])


def digit_scale(dets):
    hs = [d['box'][3] - d['box'][1] for d in dets if d['cls'] in DIGITS17]
    return A1['real_digit_px'] / float(np.median(hs)) if hs else None


def make_copy(gray, boxes, med, rng):
    """One augmented copy: scale, rotation (about the centre, border = median gray), contrast, brightness; boxes follow the affine."""
    u, th = rng.uniform(*A1['real_scale']), rng.uniform(*A1['real_rot'])
    c, b = rng.uniform(*A1['real_contrast']), rng.uniform(*A1['real_brightness'])
    H, W = gray.shape; nW, nH = int(round(W * u)), int(round(H * u))
    M = cv2.getRotationMatrix2D((W / 2, H / 2), th, u); M[0, 2] += nW / 2 - W / 2; M[1, 2] += nH / 2 - H / 2
    img = cv2.warpAffine(gray, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=int(med))
    img = (np.clip((img.astype(np.float32) / 255 - 0.5) * c + 0.5 + b, 0, 1) * 255).astype(np.uint8)
    nb = []
    for x0, y0, x1, y1 in boxes:
        P = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float) @ M.T
        nb.append((P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()))
    return img, nb


# ------------------------------------------------------------------ preview
def dashed(img, b, col, dash=6):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = max(1, int(math.hypot(bx - ax, by - ay)))
        for t in range(0, L, 2 * dash):
            t2 = min(L, t + dash); cv2.line(img, (int(ax + (bx - ax) * t / L), int(ay + (by - ay) * t / L)), (int(ax + (bx - ax) * t2 / L), int(ay + (by - ay) * t2 / L)), col, 1)


def draw_preview(gray, ana, out_path, title):
    H, W = gray.shape; sc = min(1.0, 1600 / max(H, W)); img = cv2.cvtColor(cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    sb = lambda b: tuple(v * sc for v in b)
    GREEN, ORANGE, RED, PURPLE, BLUE = (0, 150, 0), (0, 140, 255), (0, 0, 220), (180, 0, 180), (200, 120, 0)
    for b in ana['bands'].values():
        x0, y0, x1, y1 = [int(round(v)) for v in sb(b)]; cv2.rectangle(img, (x0, y0), (x1, y1), BLUE, 1)
    for lab in ana['labels']:
        x0, y0, x1, y1 = [int(round(v)) for v in sb(lab['box'])]; cv2.rectangle(img, (x0, y0), (x1, y1), ORANGE if lab['relabelled'] else GREEN, 1)
    for i in ana['insertions']: dashed(img, sb(i['box']), RED)       # unpaired duplicate of a labelled box, left as it is
    for i in ana['masked']: dashed(img, sb(i['box']), PURPLE)         # unpaired, masked (painted median gray): neither positive nor negative
    bar = np.full((34, img.shape[1], 3), 255, np.uint8); x = 6
    cv2.putText(bar, title, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA); x += 14 + 10 * len(title)
    for col, txt in ((GREEN, 'label'), (ORANGE, 'relabelled'), (RED, 'unpaired duplicate, kept (dashed)'), (PURPLE, 'unpaired, masked (dashed)'), (BLUE, 'band')):
        cv2.rectangle(bar, (x, 9), (x + 14, 23), col, 1); cv2.putText(bar, txt, (x + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA); x += 34 + 9 * len(txt)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, np.vstack([bar, img]), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------ the run
def cmd_run(a):
    check_frozen()
    fold = a.fold; out = f'{a.out_root}/fold{fold}_{OUT_TAG}'; prev = f'{a.out_root}/fold{fold}'   # prev = the CV-A2 run, only read for the comparison
    if os.path.exists(out): sys.exit(f'{out} exists: the run is made once; not overwriting.')
    rows = sorted([r for r in all_photos() if train_fold(r) == fold], key=natural)
    assert len(rows) == (21 if fold == 'A' else 18), len(rows)
    if os.path.isdir(PREVIEW_DIR) and any(f.startswith(f'fold{fold}_') for f in os.listdir(PREVIEW_DIR)): sys.exit('preview files of this fold exist: not overwriting.')
    detect(rows)   # a no-op when every photo is cached: the detector is not run again (the photos are only read below, to crop and mask them)
    for k, v in RULES['S1'].items(): setattr(A, k, v)
    ana, stat = {}, []
    for r in rows:
        meta = json.load(open(f'{CACHE}/{r["ID"]}.json'))
        assert meta['threads'] == THREADS and meta['weights_md5']['new'] == S2_MD5, f'{r["ID"]}: cache not written by S2 with {THREADS} threads'
        ana[r['ID']] = analyse(dets_of(f'{CACHE}/{r["ID"]}.json'), ref_of(r['file'], r['k']))
    lone = {r['ID']: photo_lone_kenong(r['file']) for r in rows}; excluded = sorted(i for i, n in lone.items() if n > 0)
    assert set(excluded) == EXPECT_EXCLUDED & {r['ID'] for r in rows}, f'CV-A3 rule B excludes {excluded}, expected {sorted(EXPECT_EXCLUDED & {r["ID"] for r in rows})}'
    for r in rows:   # rows kept / dropped and unpaired detections, per photo (no score of any kind)
        x = ana[r['ID']]; ex = r['ID'] in excluded
        s = {'ID': r['ID'], 'writer': r['writer'], 'excluded_B': int(ex), 'lone_kenong': lone[r['ID']], 'rows_total': x['n_rows'], 'rows_kept': len(x['kept']),
             'rows_lost_B': len(x['kept']) if ex else 0, 'rows_kept_after': 0 if ex else len(x['kept']), **{f'drop_{k}': 0 for k in REASONS}, 'ambiguous_any': 0, 'ambiguous_only': 0,
             'labelled': len(x['labels']), 'unpaired': len(x['masked']) + len(x['insertions']), 'masked': len(x['masked']), 'duplicates_kept': len(x['insertions'])}
        for ri, f in enumerate(x['flags']):
            if ri in x['kept']: continue
            s['drop_' + next(k for k in REASONS if f[k])] += 1
            s['ambiguous_any'] += f['ambiguous']; s['ambiguous_only'] += f['ambiguous'] and sum(f.values()) == 1
        stat.append(s)
    if os.path.exists(f'{prev}/pseudo_stats.csv'):   # CV-A3 does not change which rows are kept: compare with the CV-A2 run
        import pandas as pd
        old = pd.read_csv(f'{prev}/pseudo_stats.csv').set_index('ID')
        assert all(old.at[s['ID'], 'rows_kept'] == s['rows_kept'] and old.at[s['ID'], 'rows_total'] == s['rows_total'] for s in stat), 'kept rows differ from the CV-A2 run'
        print(f'check: rows kept / total of every photo equal the CV-A2 run ({prev})')
    os.makedirs(f'{out}/images'); os.makedirs(f'{out}/labels'); os.makedirs(f'{out}/pseudo_labels')
    rng = S2.streams()['real']
    for r, s in zip(rows, stat):
        x = ana[r['ID']]; s['copies'] = 0; s['tiles'] = 0
        json.dump({'ID': r['ID'], 'excluded_B': bool(s['excluded_B']), 'lone_kenong': s['lone_kenong'], 'kept_rows': x['kept'], 'flags': x['flags'], 'bands': {str(k): v for k, v in x['bands'].items()},
                   'labels': x['labels'], 'insertions_kept': x['insertions'], 'masked': x['masked']}, open(f'{out}/pseudo_labels/{r["ID"]}.json', 'w'))
        if s['excluded_B'] or not x['kept']: continue    # CV-A3 rule B / CV-A2: no copies
        dets = dets_of(f'{CACHE}/{r["ID"]}.json'); meta = json.load(open(f'{CACHE}/{r["ID"]}.json'))
        gray, med = page_mask(oriented_image(r['photo'], meta), x); sc = digit_scale(dets)
        if sc is None: continue
        gray = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        boxes = [tuple(v * sc for v in lab['box']) for lab in x['labels']]; classes = [lab['cls'] for lab in x['labels']]
        for c in range(COPIES[fold]):
            img, nb = make_copy(gray, boxes, med, rng)
            s['tiles'] += write_tiles(img, nb, classes, f'{out}/images', f'{out}/labels', f'real_{r["ID"]}_c{c:02d}', TILE, rng); s['copies'] += 1
    # preview: the SAME photos as the CV-A2 previews (same stream, same candidates: photos with a kept row, before rule B); a dropped one gets no preview and no replacement
    cands = [r['ID'] for r in rows if ana[r['ID']]['kept']]; pre = S2.streams()['preview']
    chosen = sorted(cands[i] for i in pre.choice(len(cands), size=min(4, len(cands)), replace=False))
    if os.path.exists(f'{prev}/summary.json'): assert chosen == json.load(open(f'{prev}/summary.json'))['preview'], 'the preview photos differ from the CV-A2 previews'
    byid = {r['ID']: r for r in rows}; drawn = [i for i in chosen if i not in excluded]
    for i in drawn:
        meta = json.load(open(f'{CACHE}/{i}.json')); gray, _ = page_mask(oriented_image(byid[i]['photo'], meta), ana[i])
        draw_preview(gray, ana[i], f'{PREVIEW_DIR}/fold{fold}_{i}.jpg', f'fold {fold}: {i} (CV-A3)')
    import pandas as pd
    df = pd.DataFrame(stat); df.to_csv(f'{out}/pseudo_stats.csv', index=False)
    n_tiles = len(os.listdir(f'{out}/images')); share = n_tiles / (n_tiles + S2_TRAIN_TILES)
    summ = {'fold': fold, 'photos': len(rows), 'excluded_B': excluded, 'copies_per_photo': COPIES[fold], 'tiles': n_tiles, 'real_share': share, 's2_train_tiles': S2_TRAIN_TILES,
            'rows_total': int(df.rows_total.sum()), 'rows_kept': int(df.rows_kept.sum()), 'rows_lost_B': int(df.rows_lost_B.sum()), 'rows_kept_after': int(df.rows_kept_after.sum()),
            'preview_chosen': chosen, 'preview_drawn': drawn}
    json.dump(summ, open(f'{out}/summary.json', 'w'), indent=1)
    report(fold, df, n_tiles, share, chosen, drawn, out)


def report(fold, df, n_tiles, share, chosen, drawn, out):
    w = df.groupby('writer')
    g1 = w[['rows_total', 'rows_kept', 'rows_lost_B', 'rows_kept_after']].sum(); g1.insert(0, 'photos', w.size()); g1.insert(1, 'dropped_B', w.excluded_B.sum())
    print(f'\n================ FOLD {fold} (S3-{fold} trains on {"W1-W7" if fold == "A" else "W8-W13"}), CV-A3 ================')
    print('  rows kept per writer: before = CV-A2 rule set (unchanged by the masking rule), lost_B = kept rows of photos dropped by rule B, after = rows that give data')
    print(g1.rename(columns={'rows_total': 'rows', 'rows_kept': 'kept_before', 'rows_lost_B': 'lost_B', 'rows_kept_after': 'kept_after', 'dropped_B': 'photos_dropped_B'}).to_string())
    t = df[['rows_total', 'rows_kept', 'rows_lost_B', 'rows_kept_after']].sum()
    print(f'  fold {fold}: kept before {int(t.rows_kept)} / {int(t.rows_total)} rows, lost to rule B {int(t.rows_lost_B)}, kept after {int(t.rows_kept_after)}; photos dropped by rule B: {sorted(df[df.excluded_B == 1].ID)}')
    c = df[(df.excluded_B == 0) & (df.rows_kept > 0)]; w2 = c.groupby('writer')[['labelled', 'unpaired', 'masked', 'duplicates_kept']].sum()
    w2['masked_%_of_unpaired'] = (100 * w2.masked / w2.unpaired.clip(lower=1)).round(1); w2['masked_%_of_detections_in_bands'] = (100 * w2.masked / (w2.labelled + w2.unpaired)).round(1)
    print('  unpaired detections inside the kept bands, photos that give data (labelled = labelled boxes; detections in bands = labelled + unpaired):')
    print(w2.to_string())
    s = c[['labelled', 'unpaired', 'masked', 'duplicates_kept']].sum()
    print(f'  fold {fold}: unpaired {int(s.unpaired)}, masked {int(s.masked)} ({100 * s.masked / max(1, s.unpaired):.1f}% of unpaired, {100 * s.masked / (s.labelled + s.unpaired):.1f}% of detections in bands), duplicates kept {int(s.duplicates_kept)}')
    print(f'  fold {fold}: {n_tiles} real tiles ({COPIES[fold]} copies per photo, {int((df.copies > 0).sum())} photos); real share = {n_tiles} / ({n_tiles} + {S2_TRAIN_TILES}) = {100 * share:.1f}%')
    print(f'  preview photos (same as CV-A2): {chosen}; drawn: {drawn}; dropped by rule B, no preview and no replacement: {[i for i in chosen if i not in drawn]}; output: {out}')


# ------------------------------------------------------------------ selftest
def mk_dets(spec, hd=20):
    """Synthetic detections on a grid. spec: rows of notes [(cls, [marks])]; marks sit where assemble() attaches them."""
    dets = []
    for r, row in enumerate(spec):
        for i, (cls, marks) in enumerate(row):
            x0, y0 = 100 + 48 * i, 100 + 90 * r; x1, y1 = x0 + 14, y0 + hd
            dets.append({'cls': cls, 'box': (float(x0), float(y0), float(x1), float(y1)), 'conf': 0.9})
            for m in marks:
                box = {'kenong': (x0 + 2, y1 + 3, x1 - 2, y1 + 12), 'kempul': (x0 + 2, y0 - 14, x1 - 2, y0 - 3), 'gong': (x0 - 3, y0 - 3, x1 + 3, y1 + 3),
                       'kethuk': (x0 - 12, y0 - 12, x0 - 2, y0 - 3), 'garis': (x0, y0 - 12, x1, y0 - 4)}[m]
                dets.append({'cls': m, 'box': tuple(float(v) for v in box), 'conf': 0.9})
    return dets


def ref_of_spec(spec): return [{'note': c, 'octave': 'mid', 'marks': list(m)} for row in spec for c, m in row]


R1 = [('1', []), ('2', []), ('3', ['kenong']), ('5', []), ('6', []), ('1', []), ('5', []), ('3', [])]
R2 = [('2', ['kethuk']), ('3', []), ('5', []), ('6', ['garis']), ('1', []), ('2', []), ('3', []), ('5', [])]
R3 = [('5', []), ('3', []), ('2', []), ('1', ['kempul']), ('6', []), ('5', []), ('3', []), ('2', [])]
BASE = [R1, R2, R3]


def edit(spec, r, fn):
    out = [list(x) for x in spec]; out[r] = fn(out[r]); return out


def selftest():
    ok = True
    def check(name, cond):
        nonlocal ok; ok &= bool(cond); print(f'  {"ok  " if cond else "FAIL"} {name}', flush=True)
    ref = ref_of_spec(BASE)

    def run(pred_spec, ref_=ref):
        return analyse(mk_dets(pred_spec), ref_)
    x = run(BASE)
    check('perfect page: all 3 rows kept, one label per note and per mark, no relabel, no unpaired detection',
          x['kept'] == [0, 1, 2] and len(x['labels']) == 24 + 4 and not any(l['relabelled'] for l in x['labels']) and not x['insertions'] and not x['masked'])
    check('labels carry the PDF classes (digits, kenong, kethuk, garis, kempul)', {l['cls'] for l in x['labels']} == {'1', '2', '3', '5', '6', 'kenong', 'kethuk', 'garis', 'kempul'})
    sub = edit(BASE, 0, lambda r: r[:1] + [('7', [])] + r[2:])   # 2 detected as 7: a substitution, no insertion next to it
    x = run(sub)
    check('a substitution is kept and relabelled with the PDF class', 0 in x['kept'] and any(l['relabelled'] and l['cls'] == '2' for l in x['labels']) and sum(l['relabelled'] for l in x['labels']) == 1)
    ins = edit(BASE, 0, lambda r: r + [('7', [])])               # an extra detection at the row end, next to a match
    x = run(ins)
    check('CV-A3: an unpaired detection that overlaps no labelled box is masked (row kept, the 7 is listed in masked, not a negative, not a label)',
          0 in x['kept'] and len(x['labels']) == 28 and [i['cls'] for i in x['masked']] == ['7'] and not x['insertions'])
    x = run(edit(BASE, 1, lambda r: r[:3] + r[4:]))
    check('a deleted note inside a row drops that row only', x['kept'] == [0, 2] and x['flags'][1]['deletion'])
    x = run(edit(BASE, 1, lambda r: r[1:]))
    check('a deleted note between two rows drops both neighbouring rows', x['kept'] == [2] and x['flags'][0]['deletion'] and x['flags'][1]['deletion'])
    x = run(edit(BASE, 0, lambda r: r[1:]))
    check('edge rule: a deleted note before the first row drops the first row', x['kept'] == [1, 2] and x['flags'][0]['deletion'])
    x = run(edit(BASE, 2, lambda r: r[:-1]))
    check('edge rule: a deleted note after the last row drops the last row', x['kept'] == [0, 1] and x['flags'][2]['deletion'])
    x = run(edit(BASE, 0, lambda r: [(c, [] if c == '3' else m) for c, m in r]))
    check('a reference mark that is not detected drops the row', x['kept'] == [1, 2] and x['flags'][0]['mark'])
    x = run(edit(BASE, 0, lambda r: [(c, ['kempul'] if m == ['kenong'] else m) for c, m in r]))
    check('a wrong mark class counts as a missing mark: row dropped', x['kept'] == [1, 2] and x['flags'][0]['mark'])
    x = run(edit(BASE, 0, lambda r: [(c, m + ['kempul'] if c == '5' else m) for c, m in r]))
    check('CV-A3: an extra mark detection (not in the reference) overlapping no label is masked, row kept', 0 in x['kept'] and any(i['cls'] == 'kempul' for i in x['masked']) and len(x['labels']) == 28)
    d = mk_dets(BASE); d.append({'cls': 'kenong', 'box': (199.0, 124.0, 205.0, 133.0), 'conf': 0.8})  # a second kenong on note 3 of row 1 (x0 = 196), competing for it
    x = analyse(d, ref)
    check('two same-class marks on one note: the owner is ambiguous, row dropped', x['kept'] == [1, 2] and x['flags'][0]['mark_owner'])
    # ambiguous pairing: ref 5 3, pred 5 7 2 (the user's case), the insertion before the substitution, and across a row boundary
    refA = [{'note': c, 'octave': 'mid', 'marks': []} for c in '12356153']; sp = lambda s: [[(c, []) for c in s]]
    x = analyse(mk_dets(sp('123561572')), refA)
    check('ambiguity: ref ...5 3, pred ...5 7 2 -> the row is dropped as ambiguous', x['kept'] == [] and x['flags'][0]['ambiguous'] and not x['flags'][0]['deletion'])
    refB = [{'note': c, 'octave': 'mid', 'marks': []} for c in '12356165']
    x = analyse(mk_dets(sp('123561435')), refB)
    check('ambiguity: ref ...6 5, pred ...4 3 5 (insertion on either side of the substitution) -> dropped', x['kept'] == [] and x['flags'][0]['ambiguous'])
    refC = [{'note': c, 'octave': 'mid', 'marks': []} for c in '1235615353251616']
    x = analyse(mk_dets([[(c, []) for c in '12356157'], [(c, []) for c in '253251616']]), refC)
    check('ambiguity across a row boundary: substitution ends row 1, insertion starts row 2 -> both rows dropped', x['kept'] == [] and x['flags'][0]['ambiguous'] and x['flags'][1]['ambiguous'])
    x = analyse(mk_dets(sp('1235615 53'.replace(' ', ''))), [{'note': c, 'octave': 'mid', 'marks': []} for c in '12356153'])
    check('not ambiguous: an insertion next to an exact match only (ref ...5 3, pred ...5 5 3) keeps the row', x['kept'] == [0] and not x['flags'][0]['ambiguous'])
    # CV-A3: duplicates that overlap a labelled box are left as they are; unpaired detections that do not are masked
    def dup(shift):   # a second detection of note '2' (row 0, x0 = 148), shifted by `shift` px to the right
        d = mk_dets(BASE); d.append({'cls': '2', 'box': (148.0 + shift, 100.0, 162.0 + shift, 120.0), 'conf': 0.8}); return analyse(d, ref)
    x = dup(3)
    check('CV-A3: a duplicate of a labelled note (centre inside it, IoU 0.65) is left as it is, not masked', 0 in x['kept'] and len(x['insertions']) == 1 and not x['masked'])
    x = dup(6)
    check('CV-A3: a partly overlapping duplicate (centre outside the labelled box, IoU 0.4 >= 0.3) is left as it is', 0 in x['kept'] and len(x['insertions']) == 1 and not x['masked'])
    x = dup(10)
    check('CV-A3: a neighbour that only touches the label (centre outside, IoU 0.17 < 0.3) is masked', 0 in x['kept'] and len(x['masked']) == 1 and not x['insertions'])
    check('overlaps_labelled: centre inside -> True; IoU 0.300 (centre outside) -> True; IoU 0.18 -> False; far away -> False',
          overlaps_labelled((0, 0, 10, 10), [(2, 2, 6, 6)]) and overlaps_labelled((0, 0, 10, 10), [(7, 0, 17, 10)]) is False and overlaps_labelled((0, 0, 10, 10), [(10 * 0.538, 0, 10 * 1.538, 10)])
          and not overlaps_labelled((0, 0, 10, 10), [(40, 40, 50, 50)]))
    rng_ = np.random.default_rng(9); img = rng_.integers(0, 256, (300, 400, 3), dtype=np.uint8); g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g, med = masked_gray(img, [(20, 20, 380, 120)], holes=[(100, 40, 160, 90)], keep=[(140, 50, 170, 80)])
    ins_hole = np.zeros(g.shape, bool); ins_hole[40:90, 100:160] = True; lab = np.zeros(g.shape, bool); lab[50:80, 140:170] = True
    check('CV-A3 mask: a hole is median gray inside the band, a labelled box that the hole overlaps is restored, the rest of the band is the photo',
          (g[ins_hole & ~lab] == med).all() and (g[lab] == g0[lab]).all() and (g[20:120, 20:380][~ins_hole[20:120, 20:380] & ~lab[20:120, 20:380]] == g0[20:120, 20:380][~ins_hole[20:120, 20:380] & ~lab[20:120, 20:380]]).all())
    # CV-A3 rule B: kenong glyphs above no digit (PDF text layer)
    sy = lambda cls, x0, y0, x1, y1: {'cls': cls, 'box': [x0, y0, x1, y1]}
    ok_ = [sy('2', 74, 132, 79, 140), sy('kenong', 72.8, 127.8, 81.3, 130.3), sy('kempul', 72.8, 125.4, 81.3, 127.9)]
    check('rule B: a kenong above its digit is attached (0 lone); a kenong left of a digit with no digit under it is lone (1)', lone_kenong(ok_) == 0 and lone_kenong(ok_ + [sy('kenong', 61.3, 127.8, 69.8, 130.3)]) == 1)
    check('rule B: a kenong aligned horizontally with a digit but 3 digit heights away is lone; 1.5 digit heights away it is attached',
          lone_kenong([sy('2', 74, 132, 79, 140), sy('kenong', 72, 164, 80, 166.5)]) == 1 and lone_kenong([sy('2', 74, 132, 79, 140), sy('kenong', 72, 152, 80, 154.5)]) == 0)
    got = sorted({r['ID'] for r in all_photos() if photo_lone_kenong(r['file']) > 0})
    check(f'rule B on the 39 source PDFs drops exactly {sorted(EXPECT_EXCLUDED)} (got {got}); lone kenong glyphs in W5P1: {photo_lone_kenong("SM_Sampak_Sampak.pdf")}', set(got) == EXPECT_EXCLUDED and photo_lone_kenong('SM_Sampak_Sampak.pdf') == 48)
    # mask: pixels outside the bands are exactly the median gray, inside unchanged
    rng = np.random.default_rng(3); img = rng.integers(0, 256, (400, 500, 3), dtype=np.uint8)
    g, med = masked_gray(img, [(50.2, 60.7, 200.1, 120.4)]); g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inside = np.zeros(g.shape, bool); inside[60:121, 50:201] = True
    check('mask: outside the band every pixel is the median gray, inside the band the photo is unchanged', (g[~inside] == med).all() and (g[inside] == g0[inside]).all() and med == int(np.median(g0)))
    # copies and tiles: labels follow the affine, every label line is valid, tiles are written by write_tiles
    gimg = np.full((700, 900), 200, np.uint8); boxes = [(100.0, 100.0, 140.0, 140.0), (400.0, 400.0, 440.0, 450.0)]
    ims, nbs = [], []
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    i1, b1 = make_copy(gimg, boxes, 200, r1); i2, b2 = make_copy(gimg, boxes, 200, r2)
    check('a copy is reproducible from the stream and its boxes follow the image', (i1 == i2).all() and b1 == b2 and all(0 <= b[0] < b[2] <= i1.shape[1] and 0 <= b[1] < b[3] <= i1.shape[0] for b in b1))
    tmp = tempfile.mkdtemp(prefix='pseudo_selftest_')
    try:
        os.makedirs(f'{tmp}/i'); os.makedirs(f'{tmp}/l'); n = write_tiles(i1, b1, ['3', 'kenong'], f'{tmp}/i', f'{tmp}/l', 'real_X_c00', TILE, np.random.default_rng(1))
        lines = [ln.split() for f in os.listdir(f'{tmp}/l') for ln in open(f'{tmp}/l/{f}').read().splitlines() if ln]
        check(f'tiling: {n} tiles, every label line has class + 4 coordinates in [0, 1], each box is in at least one tile', n == len(os.listdir(f'{tmp}/i')) and len(lines) >= 2
              and all(len(l) == 5 and int(l[0]) in (CID['3'], CID['kenong']) and all(0 <= float(v) <= 1 for v in l[1:]) for l in lines))
    finally: shutil.rmtree(tmp)
    # printed PDFs: the symbols of a train song as perfect detections
    import csv as _csv
    from extract import extract_pdf
    from test_assemble_hw import baseline_rules
    man = [r for r in _csv.DictReader(open(S2.MANIFEST)) if r['split'] == 'train'][:4]; kept = tot = rel = 0; notes_ok = True
    for m in man:
        syms = extract_pdf(os.path.join(S2.PDFS, m['file']))[0][0]['symbols']
        with baseline_rules(): rf = reference(syms)
        dets = [{'cls': s['cls'], 'box': tuple(float(v) for v in s['box']), 'conf': 1.0} for s in syms]
        x = analyse(dets, rf); kept += len(x['kept']); tot += x['n_rows']; rel += sum(l['relabelled'] for l in x['labels'])
        notes_ok &= all(l['cls'] in CID for l in x['labels'])
    check(f'printed symbols as detections ({len(man)} train songs): no relabel, valid classes, {kept} of {tot} rows kept (informational)', rel == 0 and notes_ok and kept > 0)
    check('check_frozen passes (nothing under pipeline/ changed)', (check_frozen() or True))
    print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('--fold', required=True, choices=['A', 'B']); r.add_argument('--out-root', default=DATA_ROOT)
    sub.add_parser('selftest'); a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else selftest()


if __name__ == '__main__':
    main()
