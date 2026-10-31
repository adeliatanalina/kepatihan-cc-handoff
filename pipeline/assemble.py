"""Turn detected boxes (notes + colotomic marks) into readable kepatihan: rows -> gatra -> notes with marks.

detections: list of dicts {'cls': str, 'box': (x0, y0, x1, y1), 'conf': float} in page pixels.
Returns list of rows; each row is a list of notes {'note','octave','marks','box'}.
"""
import numpy as np

MARK_CLASSES = {'gong', 'kenong', 'kempul', 'gong_suwuk', 'kethuk', 'garis'}

# Row grouping in assemble_column. K_TOL=0.35 (A) is on; FIT_N and HDIG_MID are off switches (see the bench results).
ROW_TOL = 0.55    # row tolerance, in digit heights (the original rule, and the floor for K_TOL)
K_TOL = 0.35      # A: > 0 -> tolerance = K_TOL x line pitch (never below ROW_TOL x digit height, never above 0.45 x pitch); 0 = original rule
FIT_N = 0         # B: >= 2 -> a row's expected y at the next note follows the slope of its last FIT_N notes
SLOPE_MAX = 0.1   # B: largest slope used (dy per dx, about 6 degrees); fixed before any tuning, not part of the grid
HDIG_MID = False  # digit height from mid-octave digits only (octave dots make the other boxes taller)
C_TOL = 0.0       # C: > 0 -> after tracking, join row pieces that continue each other across a gap (join_pieces); 0 = off
C_MAXGAP = 0      # C: widest gap a join may bridge, in digit heights (0 = no limit)
C_FIT = 6         # C: notes at each piece end used to predict its y across the gap; fixed before tuning, not part of the grid
COLUMN_MODE = 'auto'  # 'auto' = decide one / two columns (_assemble_cols); 'single' = always one column (sheets known to be single-column)
ASSEMBLER = 'rules'   # S2: 'rules' = the tracking loop of assemble_column; 'learned' = the learned next-note linker (pipeline/linker.py)
LINK_TAU = 0.5        # learned: link probability threshold of the decoding
LINK_LAMBDA = 0.0     # learned: prior bonus per row whose length is a positive multiple of 4 (gatra); 0 = no prior
ROW_ORDER = 'median'  # order of the rows: 'median' = median y of the notes (original), 'leftmost' = y of the leftmost note


def split_note(cls):
    if cls == 'pin': return '.', ''
    if '_' in cls:
        p, o = cls.split('_'); return p, o
    return cls, 'mid'


def column_split(dets):
    """x where a 2-column layout splits, or None.
    Note x-centres sit on a grid (4 beats per gatra). Cluster them into beat positions, group the positions
    into gatra by the wider gatra gaps, and if there are 8+ gatra across the page it is two columns."""
    notes = [d for d in dets if d['cls'] not in MARK_CLASSES]
    if len(notes) < 20: return None
    hs = [d['box'][3] - d['box'][1] for d in notes if d['cls'] != 'pin']
    tol = 0.5 * (float(np.median(hs)) if hs else 20.0)
    xs = sorted((d['box'][0] + d['box'][2]) / 2 for d in notes)
    pos, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] <= tol: cur.append(x)
        else: pos.append(cur); cur = [x]
    pos.append(cur)
    pos = [float(np.median(p)) for p in pos if len(p) >= 2]  # ignore stray singletons
    if len(pos) < 8: return None
    gaps = np.diff(pos); g0 = float(np.median(gaps))
    bounds = [i for i, g in enumerate(gaps) if g > 1.3 * g0]  # gatra boundaries (index of left position)
    n_gatra = len(bounds) + 1
    if n_gatra >= 7 and n_gatra % 2 == 0:
        b = bounds[n_gatra // 2 - 1]
        return (pos[b] + pos[b + 1]) / 2
    return None


def estimate_skew(dets):
    """Page rotation (radians) that makes note rows horizontal: maximise the sharpness of the
    projection profile of note centres (sum of squared histogram counts)."""
    notes = [d for d in dets if d['cls'] not in MARK_CLASSES]
    if len(notes) < 10: return 0.0
    hs = [d['box'][3] - d['box'][1] for d in notes if d['cls'] != 'pin']
    bin_h = 0.25 * (float(np.median(hs)) if hs else 20.0)
    P = np.array([((d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2) for d in notes])
    best, ba = -1, 0.0
    # coarse search over +-45 deg (hand-held photos can be strongly rotated), then refine around the best angle
    grid = list(np.radians(np.arange(-45, 45.01, 1.0)))
    for a in grid:
        y = -P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a)
        h = np.bincount(((y - y.min()) / bin_h).astype(int))
        sc = float((h.astype(float) ** 2).sum())
        if sc > best: best, ba = sc, a
    for a in ba + np.radians(np.arange(-1.0, 1.01, 0.1)):
        y = -P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a)
        h = np.bincount(((y - y.min()) / bin_h).astype(int))
        sc = float((h.astype(float) ** 2).sum())
        if sc > best: best, ba = sc, a
    return ba


def _rotate(dets, a):
    """Rotate boxes by -a (axis-aligned bbox of rotated corners); keep the original box."""
    c, s_ = np.cos(a), np.sin(a); out = []
    for d in dets:
        x0, y0, x1, y1 = d['box']
        P = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        R = np.stack([P[:, 0] * c + P[:, 1] * s_, -P[:, 0] * s_ + P[:, 1] * c], 1)
        # keep the original width/height (rotation of a small box should not inflate it), re-centre only
        cx, cy = R[:, 0].mean(), R[:, 1].mean(); w, h = x1 - x0, y1 - y0
        out.append({**d, 'box': (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 'orig_box': d['box']})
    return out


def assemble(dets):
    """Deskew, split 2-column pages, then assemble each column (left column first).
    A candidate split is accepted only if the rows on the two sides are NOT vertically aligned
    (aligned rows = one column with long lines, e.g. 8 gatra per line)."""
    if not dets: return []
    a = estimate_skew(dets)
    dets = _rotate(dets, a)
    rows = _assemble_cols(dets)
    for r in rows:
        for n in r: n['box'] = n.pop('orig_box', n['box'])
    return rows


def _row_ys(rows):
    return [float(np.median([(n['box'][1] + n['box'][3]) / 2 for n in r])) for r in rows]


def _aligned_fraction(left, right, hdig):
    """Share of right-side rows that simply CONTINUE a left-side row (first note of the right row sits at the
    height of the last note of some left row). Uses the row ends, not row medians, so a page that is slightly
    keystoned or curved in a photo still counts as one column."""
    if not left or not right: return 1.0
    yb = lambda n: (n['box'][1] + n['box'][3]) / 2
    ends = [yb(r[-1]) for r in left]
    return sum(min(abs(yb(r[0]) - e) for e in ends) < 0.5 * hdig for r in right) / len(right)


def _assemble_cols(dets):
    """Two-column pages: try every empty vertical band in the middle of the page as the gutter; it is a real
    column gap only if the rows left and right of it are NOT at the same heights (single-column pages with long
    lines have aligned rows on both sides of every gatra gap).
    Known limitation (column bench, train): aligned rows cannot tell two columns from one column with a wide gap by
    geometry alone, so the decision loses real two-column pages and splits single-column pages with wide gaps.
    COLUMN_MODE = 'single' skips the decision."""
    if COLUMN_MODE == 'single': return assemble_column(dets)
    notes = [d for d in dets if d['cls'] not in MARK_CLASSES]
    if len(notes) < 40: return assemble_column(dets)
    hs = [d['box'][3] - d['box'][1] for d in notes if d['cls'] != 'pin']
    hdig = float(np.median(hs)) if hs else 20.0
    cx = lambda d: (d['box'][0] + d['box'][2]) / 2
    xs = np.array([cx(d) for d in notes]); x0, x1 = xs.min(), xs.max()
    b = max(1.0, 0.5 * hdig); hist = np.bincount(((xs - x0) / b).astype(int))
    low = max(1.0, 0.15 * float(np.median(hist[hist > 0])))  # 'nearly empty' band (photos blur the gutter)
    bands, i = [], 0
    while i < len(hist):
        if hist[i] <= low:
            j = i
            while j < len(hist) and hist[j] <= low: j += 1
            mid = x0 + (i + j) / 2 * b
            bands.append(((j - i) * b, mid))
            i = j
        else: i += 1
    cands = [m for w, m in bands if x0 + 0.3 * (x1 - x0) < m < x0 + 0.7 * (x1 - x0)]
    best = None
    for xs_ in cands:
        L = assemble_column([d for d in dets if cx(d) < xs_]); R = assemble_column([d for d in dets if cx(d) >= xs_])
        if len(L) < 2 or len(R) < 2: continue
        f = _aligned_fraction(L, R, hdig)
        if best is None or f < best[0]: best = (f, L, R)
    if best is not None and best[0] < 0.3: return best[1] + best[2]
    return assemble_column(dets)


def line_pitch(notes, xc, yc, hdig):
    """Typical distance between neighbouring lines: for each note, the vertical distance to the nearest note of
    another line at about the same x (|dx| < 1.5 digit heights, |dy| > 1 digit height); median over notes.
    None when fewer than 5 notes have such a neighbour (then the caller keeps the original tolerance)."""
    X = np.array([xc(d) for d in notes]); Y = np.array([yc(d) for d in notes]); out = []
    for i in range(len(notes)):
        dy = np.abs(Y - Y[i])[(np.abs(X - X[i]) < 1.5 * hdig) & (np.abs(Y - Y[i]) > hdig)]
        if len(dy): out.append(float(dy.min()))
    return float(np.median(out)) if len(out) >= 5 else None


def join_pieces(rows, xc, yc, hdig, tol):
    """C: join row pieces that continue each other across a gap. Each piece end is extended along the slope of its
    last / first C_FIT notes (|slope| <= SLOPE_MAX) to the middle of the gap; piece a continues into piece b when b
    starts right of a's end (at most C_MAXGAP digit heights away) and the two predicted y agree within tol. Only
    mutual best matches are joined (a's best successor is b and b's best predecessor is a); repeated until none is left."""
    def end_y(r, x, at_end):
        t = r[-C_FIT:] if at_end else r[:C_FIT]; ref = t[-1] if at_end else t[0]; xs = [xc(d) for d in t]
        if len(t) < 2 or max(xs) - min(xs) < 0.5 * hdig: return yc(ref)
        slope = float(np.clip(np.polyfit(xs, [yc(d) for d in t], 1)[0], -SLOPE_MAX, SLOPE_MAX))
        return yc(ref) + slope * (x - xc(ref))
    rows = [sorted(r, key=xc) for r in rows]
    while len(rows) > 1:
        cand = []
        for i, a in enumerate(rows):
            for j, b in enumerate(rows):
                gap = xc(b[0]) - xc(a[-1])
                if i == j or gap < 0.2 * hdig or (C_MAXGAP and gap > C_MAXGAP * hdig): continue
                xm = (xc(a[-1]) + xc(b[0])) / 2
                dy = abs(end_y(a, xm, True) - end_y(b, xm, False))
                if dy < tol: cand.append((dy, i, j))
        nxt, prv = {}, {}
        for dy, i, j in sorted(cand): nxt.setdefault(i, j); prv.setdefault(j, i)
        pairs = {i: j for i, j in nxt.items() if prv.get(j) == i}
        if not pairs: break
        new = []
        for i in [i for i in range(len(rows)) if i not in pairs.values()]:
            chain = list(rows[i])
            while i in pairs: i = pairs[i]; chain += rows[i]
            new.append(chain)
        rows = new
    return rows


def assemble_column(dets):
    notes = [d for d in dets if d['cls'] not in MARK_CLASSES]
    marks = [d for d in dets if d['cls'] in MARK_CLASSES]
    if not notes: return []
    # typical digit height -> row tolerance (pins are small, so use digits only)
    digs = [d for d in notes if d['cls'] != 'pin']
    mid = [d for d in digs if '_' not in d['cls']] if HDIG_MID else []
    hs = [d['box'][3] - d['box'][1] for d in (mid or digs)]
    hdig = float(np.median(hs)) if hs else 20.0
    # vertical centre of the digit BODY (octave dots extend the box up or down, so correct for them)
    def yc(d):
        x0, y0, x1, y1 = d['box']
        if d['cls'].endswith('_low'): return y0 + hdig / 2
        if d['cls'].endswith('_high'): return y1 - hdig / 2
        return (y0 + y1) / 2
    xc = lambda d: (d['box'][0] + d['box'][2]) / 2
    tol = ROW_TOL * hdig
    pitch = line_pitch(notes, xc, yc, hdig) if K_TOL > 0 or C_TOL > 0 else None
    if K_TOL > 0 and pitch:  # A: handwritten lines drift more than printed ones, but never by half the line spacing
        tol = max(tol, min(K_TOL * pitch, 0.45 * pitch))
    def expected_y(r, x):
        """y where row r should be at x: its last note's y, moved along the slope of its last FIT_N notes (B)."""
        last = r[-1]
        if FIT_N < 2 or len(r) < 2: return yc(last)
        t = r[-FIT_N:]; xs = [xc(d) for d in t]
        if max(xs) - min(xs) < 0.5 * hdig: return yc(last)
        slope = float(np.clip(np.polyfit(xs, [yc(d) for d in t], 1)[0], -SLOPE_MAX, SLOPE_MAX))
        return yc(last) + slope * (x - xc(last))
    if ASSEMBLER == 'learned':  # S2: rows from the learned next-note links (detections only; see pipeline/linker.py)
        import linker
        rows = linker.link_rows(dets, LINK_TAU, LINK_LAMBDA)
    else:
        # follow each line left->right so slightly curved / keystoned lines (phone photos) stay together
        rows = []  # each: list of notes, tracked by the y of its last note
        for d in sorted(notes, key=xc):
            best, bd = None, tol
            for r in rows:
                last = r[-1]
                if xc(d) - xc(last) < 0.2 * hdig: continue  # same x as last note -> different line
                dy = abs(yc(d) - expected_y(r, xc(d)))
                if dy < bd: best, bd = r, dy
            if best is None: rows.append([d])
            else: best.append(d)
        if C_TOL > 0 and pitch: rows = join_pieces(rows, xc, yc, hdig, max(tol, min(C_TOL * pitch, 0.45 * pitch)))
    rows.sort(key=(lambda r: yc(min(r, key=xc))) if ROW_ORDER == 'leftmost' else (lambda r: float(np.median([yc(d) for d in r]))))
    out_rows = []
    for r in rows:
        r.sort(key=lambda d: d['box'][0])
        out_rows.append([{'note': split_note(d['cls'])[0], 'octave': split_note(d['cls'])[1], 'marks': [],
                          'box': d['box'], 'orig_box': d.get('orig_box', d['box']), 'conf': d.get('conf', 1.0)} for d in r])
    # attach each mark to the note it belongs to: horizontally overlapping, vertically closest
    flat = [n for r in out_rows for n in r]
    for m in [m for m in marks if m['cls'] == 'garis']:
        # kepatihan duration lines are drawn ABOVE the notes they shorten; a long line may cover several notes
        mx0, my0, mx1, my1 = m['box']
        cand = []
        for n in flat:
            x0, y0, x1, y1 = n['box']
            ov = min(mx1, x1) - max(mx0, x0)
            gap = y0 - my1
            if ov > 0.5 * (x1 - x0) and -0.3 * hdig < gap < 1.0 * hdig: cand.append((gap, n))
        if cand:
            g0 = min(g for g, _ in cand)
            for g, n in cand:
                if g - g0 < 0.3 * hdig and 'garis' not in n['marks']: n['marks'].append('garis')
    for m in [m for m in marks if m['cls'] != 'garis']:
        mx0, my0, mx1, my1 = m['box']; mcx = (mx0 + mx1) / 2
        best, bd = None, 1e9
        for n in flat:
            x0, y0, x1, y1 = n['box']
            if m['cls'] == 'kethuk':      # '+' sits above-left of its note
                dx = abs(mx1 - x0)
            else:
                dx = abs(mcx - (x0 + x1) / 2)
            if dx > 1.2 * hdig: continue
            dy = max(0.0, y0 - my1, my0 - y1)  # vertical gap between the boxes (0 if they overlap)
            dist = dx + 2.0 * dy
            if dist < bd and dy < 1.5 * hdig: best, bd = n, dist
        if best is not None and m['cls'] not in best['marks']: best['marks'].append(m['cls'])
    return out_rows


SYM = {'gong': '()', 'kenong': '^', 'kempul': 'v', 'gong_suwuk': '(s)', 'kethuk': '+', 'garis': '_'}


def to_text(rows, gatra=4):
    """Human-readable: 1 2 3 5' (high) 6, (low); marks after the note."""
    lines = []
    for r in rows:
        toks = []
        for n in r:
            t = n['note'] + {'high': "'", 'low': ',', 'mid': '', '': ''}[n['octave']]
            for m in n['marks']:
                t = f'({t})' if m == 'gong' else t + SYM[m]
            toks.append(t)
        lines.append('  '.join(' '.join(toks[i:i + gatra]) for i in range(0, len(toks), gatra)))
    return '\n'.join(lines)


def to_csv_rows(rows):
    out = []
    for ri, r in enumerate(rows):
        for ni, n in enumerate(r):
            out.append({'row': ri + 1, 'pos': ni + 1, 'gatra': ni // 4 + 1, 'beat': ni % 4 + 1, 'note': n['note'],
                        'octave': n['octave'], 'marks': '+'.join(n['marks']), 'conf': round(float(n['conf']), 3)})
    return out
