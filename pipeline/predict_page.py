"""Read a kepatihan page image (scan / phone photo / rendered PDF) with a trained YOLO model.

Steps: auto-scale the page so digits are ~20 px tall (the size seen in training), cut overlapping 640 px
tiles, detect, merge tiles with NMS, then assemble rows/gatra/marks and write .txt, .csv and .mid.

Usage: python predict_page.py --weights best.pt --image page.jpg [--out out_prefix] [--conf 0.25]
"""
import argparse, csv, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES
from assemble import assemble, to_text, to_csv_rows
from to_midi import rows_to_midi

TARGET_DIGIT_PX = 20.0


def nms(boxes, scores, iou=0.5):
    order = scores.argsort()[::-1]; keep = []
    while len(order):
        i = order[0]; keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ov = inter / (a[i] + a[order[1:]] - inter + 1e-9)
        order = order[1:][ov < iou]
    return keep


def detect_tiled(model, img, conf=0.25, T=640, overlap=0.25):
    h, w = img.shape[:2]
    if h < T or w < T:
        pad = np.full((max(h, T), max(w, T), 3), 255, np.uint8); pad[:h, :w] = img; img = pad; h, w = img.shape[:2]
    stride = int(T * (1 - overlap))
    ys = list(range(0, h - T + 1, stride)); xs = list(range(0, w - T + 1, stride))
    if ys[-1] + T < h: ys.append(h - T)
    if xs[-1] + T < w: xs.append(w - T)
    coords = [(x, y) for y in ys for x in xs]
    B, S, C = [], [], []
    for k in range(0, len(coords), 16):
        batch = coords[k:k + 16]
        res = model.predict([img[y:y + T, x:x + T] for x, y in batch], imgsz=T, conf=conf, verbose=False)
        for (x, y), r in zip(batch, res):
            if r.boxes is None or len(r.boxes) == 0: continue
            b = r.boxes.xyxy.cpu().numpy(); b[:, [0, 2]] += x; b[:, [1, 3]] += y
            # drop boxes touching an inner tile edge (the neighbouring tile sees them whole)
            m = np.ones(len(b), bool)
            if x > 0: m &= b[:, 0] > x + 2
            if y > 0: m &= b[:, 1] > y + 2
            if x + T < w: m &= b[:, 2] < x + T - 2
            if y + T < h: m &= b[:, 3] < y + T - 2
            B.append(b[m]); S.append(r.boxes.conf.cpu().numpy()[m]); C.append(r.boxes.cls.cpu().numpy().astype(int)[m])
    if not B: return []
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    dets = []
    for c in np.unique(C):
        idx = np.where(C == c)[0]
        for i in nms(B[idx], S[idx]):
            j = idx[i]; dets.append({'cls': CLASSES[C[j]], 'box': tuple(map(float, B[j])), 'conf': float(S[j])})
    return dets


def _scaled_detect(model, img, conf):
    """Guess the scale, measure digit height, rescale to the training size (~20 px digits), detect again.
    Returns detections in the coordinates of `img`."""
    h, w = img.shape[:2]
    s0 = 1700.0 / max(h, w) * (1.29 if w > h else 1.0)  # ~ letter page at 200 dpi
    s0 = s0 if abs(s0 - 1) > 0.05 else 1.0
    img1 = cv2.resize(img, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA if s0 < 1 else cv2.INTER_CUBIC)
    d1 = detect_tiled(model, img1, conf)
    hs = [d['box'][3] - d['box'][1] for d in d1 if d['cls'] in [str(i) for i in range(1, 8)]]
    if len(hs) >= 5:
        s1 = TARGET_DIGIT_PX / float(np.median(hs))
        if abs(s1 - 1) > 0.15:
            img1 = cv2.resize(img1, None, fx=s1, fy=s1, interpolation=cv2.INTER_AREA if s1 < 1 else cv2.INTER_CUBIC)
            d1 = detect_tiled(model, img1, conf); s0 *= s1
    for d in d1: d['box'] = tuple(v / s0 for v in d['box'])
    return d1


def _rotate_image(img, deg):
    h, w = img.shape[:2]; c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - c[0]; M[1, 2] += nh / 2 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def read_page(model, img, conf=0.25, normalise=True, return_image=False):
    """normalise=True adds two pre-processing steps for hand-held photos:
      1. orientation: try 0/90/180/270 deg and keep the one with the most confident note detections
         (a landscape page photographed with the phone held upright arrives sideways);
      2. deskew: estimate the text angle from the first detections and rotate the image level, then detect again
         (the detector was trained on pages tilted only a few degrees).
    Returned boxes are in the coordinates of the (rotated) image that was finally read; pass return_image=True
    to get that image too."""
    if normalise:
        small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
        def note_score(im):
            ds = _scaled_detect(model, im, 0.4)
            return sum(d['conf'] for d in ds if d['cls'] not in ('gong', 'kenong', 'kempul', 'gong_suwuk', 'kethuk', 'garis'))
        k = int(np.argmax([note_score(np.ascontiguousarray(np.rot90(small, -q))) for q in range(4)]))
        if k: img = np.ascontiguousarray(np.rot90(img, -k))
    dets = _scaled_detect(model, img, conf)
    if normalise and len(dets) >= 10:
        from assemble import estimate_skew
        deg = float(np.degrees(estimate_skew(dets)))
        if abs(deg) > 1.5:
            img = _rotate_image(img, deg)
            dets = _scaled_detect(model, img, conf)
    return (dets, img) if return_image else dets


def draw(img, dets, path):
    vis = img.copy()
    for d in dets:
        x0, y0, x1, y1 = map(int, d['box'])
        col = (0, 0, 255) if d['cls'] == 'gong' else (255, 0, 0) if d['cls'] == 'kenong' else (0, 160, 0) if d['cls'] == 'kempul' else (160, 0, 160)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
        cv2.putText(vis, d['cls'], (x0, y1 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    cv2.imwrite(path, vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True); ap.add_argument('--image', required=True)
    ap.add_argument('--out', default=None); ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--laras', default='pelog', choices=['pelog', 'slendro'])
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    img = cv2.imread(a.image)
    if img is None: sys.exit(f'cannot read {a.image}')
    out = a.out or os.path.splitext(a.image)[0] + '_read'
    dets, img = read_page(model, img, a.conf, return_image=True)
    rows = assemble(dets)
    open(out + '.txt', 'w').write(to_text(rows) + '\n')
    with open(out + '.csv', 'w', newline='') as f:
        rr = to_csv_rows(rows)
        if rr:
            wtr = csv.DictWriter(f, fieldnames=list(rr[0].keys())); wtr.writeheader(); wtr.writerows(rr)
    rows_to_midi(rows, out + '.mid', laras=a.laras)
    draw(img, dets, out + '_boxes.jpg')
    print(to_text(rows)); print(f'\n{len(dets)} symbols -> {out}.txt / .csv / .mid / _boxes.jpg')


if __name__ == '__main__':
    main()
