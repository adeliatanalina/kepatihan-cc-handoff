"""Pair data for the learned next-note linker (S2, amendments S2-A1 / S2-A2 of NOTES_row_assembly.md).

pair_features(dets)  ONE function for training and prediction. It reads only the class and the box of every detection:
                     no row id, rank, chain, label or confidence. Returns the candidate links (a, b) = "b is the next note after a in
                     the same row" and one feature row per candidate.
distort_ids          the frozen bench distortion (test_assemble_hw.distort) with provenance: every output keeps the index of the
                     ground-truth symbol it came from ('src', -1 for an extra detection). Same random draws, so for the same
                     seed it returns exactly the boxes of distort() (checked by scripts/test_pair_data.py).
true_rows            row id and rank of every ground-truth note (original rules, pages the baseline reassembles exactly).
link_labels          labels of the candidate links from the provenance: b is the successor of a when both survived the
                     distortion and b is the next surviving note of a's true row.
Candidate links: for a note A, the notes B to its right with dx in [0.2, 40] digit heights and |dy| <= 1.0 line pitch, the 10
nearest in dx. Local slopes use up to 3 neighbours inside a corridor of 0.6 line pitch (never a chain). All distances are in
digit heights (hd) or line pitches. The multiple-of-4 information is NOT a feature (it is the decoding prior, LAMBDA).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble as A
from assemble import MARK_CLASSES

DX_MIN, DX_MAX, DY_MAX, MAX_CAND, CORRIDOR, NEIGH, SLOPE_MAX = 0.2, 40.0, 1.0, 10, 0.6, 3, 0.3
FEATURES = ['dx_hd', 'dy_hd', 'dy_pitch', 'abs_dy_pitch', 'gap_g', 'wA_hd', 'hA_hd', 'wB_hd', 'hB_hd', 'hB_over_hA', 'wB_over_wA',
            'A_pin', 'B_pin', 'A_low', 'A_high', 'B_low', 'B_high', 'slope_A', 'n_left_A', 'slope_B', 'n_right_B', 'res_A_hd', 'res_B_hd',
            'out_rank', 'out_count', 'out_margin_hd', 'in_rank', 'in_count', 'in_margin_hd', 'blockers', 'dx_rank', 'pitch_hd', 'spacing_hd',
            'A_gong', 'A_kenong', 'A_kempul', 'B_gong', 'B_kenong', 'B_kempul']
NF = len(FEATURES)


def _slope(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); v = ((xs - xs.mean()) ** 2).sum()
    return 0.0 if v < 1e-9 else float(np.clip(((xs - xs.mean()) * (ys - ys.mean())).sum() / v, -SLOPE_MAX, SLOPE_MAX))


def pair_features(dets):
    """dets: [{'cls', 'box'}, ...] (other keys are ignored). Returns (pairs, X): pairs = [(a, b)] as indices into dets, X float32."""
    idx = [i for i, d in enumerate(dets) if d['cls'] not in MARK_CLASSES]
    if len(idx) < 2: return [], np.zeros((0, NF), np.float32)
    box = np.array([dets[i]['box'] for i in idx], float); cls = [dets[i]['cls'] for i in idx]; n = len(idx)
    w = box[:, 2] - box[:, 0]; h = box[:, 3] - box[:, 1]; xc = (box[:, 0] + box[:, 2]) / 2
    pin = np.array([c == 'pin' for c in cls]); low = np.array([c.endswith('_low') for c in cls]); high = np.array([c.endswith('_high') for c in cls])
    hd = float(np.median(h[~pin])) if (~pin).any() else 20.0
    yc = np.where(low, box[:, 1] + hd / 2, np.where(high, box[:, 3] - hd / 2, (box[:, 1] + box[:, 3]) / 2))
    pitch = A.line_pitch(list(range(n)), lambda k: xc[k], lambda k: yc[k], hd) or 3.0 * hd
    DX = xc[None, :] - xc[:, None]; DY = yc[None, :] - yc[:, None]  # [a, b] = b minus a
    corr = np.abs(DY) <= CORRIDOR * pitch
    right = (DX >= DX_MIN * hd) & corr
    nearest = np.where(right, DX, np.inf).min(1); spacing = float(np.median(nearest[np.isfinite(nearest)])) if np.isfinite(nearest).any() else 2.0 * hd
    spacing = max(spacing, 0.3 * hd)
    # local slope from neighbouring detections: up to 3 nearest on the left of A (and A), up to 3 on the right of B (and B)
    sL = np.zeros(n); cL = np.zeros(n); sR = np.zeros(n); cR = np.zeros(n)
    for a in range(n):
        m = (DX[:, a] >= DX_MIN * hd) & (DX[:, a] <= 12 * hd) & corr[:, a]  # c is left of a: xc[a] - xc[c] = DX[c, a]
        c = np.where(m)[0]
        if len(c): c = c[np.argsort(DX[c, a])[:NEIGH]]; sL[a] = _slope(np.r_[xc[c], xc[a]], np.r_[yc[c], yc[a]]); cL[a] = len(c)
        m = (DX[a] >= DX_MIN * hd) & (DX[a] <= 12 * hd) & corr[a]
        c = np.where(m)[0]
        if len(c): c = c[np.argsort(DX[a, c])[:NEIGH]]; sR[a] = _slope(np.r_[xc[c], xc[a]], np.r_[yc[c], yc[a]]); cR[a] = len(c)
    # marks near each note (the attachment rule of assemble_column): gong / kenong / kempul
    flags = np.zeros((n, 3))
    for k, name in enumerate(('gong', 'kenong', 'kempul')):
        ms = np.array([dets[i]['box'] for i, d in enumerate(dets) if d['cls'] == name], float).reshape(-1, 4)
        for j in range(n):
            if not len(ms): break
            mcx = (ms[:, 0] + ms[:, 2]) / 2; gapy = np.maximum(0.0, np.maximum(box[j, 1] - ms[:, 3], ms[:, 1] - box[j, 3]))
            flags[j, k] = float(((np.abs(mcx - xc[j]) <= 1.2 * hd) & (gapy < 1.5 * hd)).any())
    # candidate links
    pairs, rows = [], []
    for a in range(n):
        m = (DX[a] >= DX_MIN * hd) & (DX[a] <= DX_MAX * hd) & (np.abs(DY[a]) <= DY_MAX * pitch)
        cand = np.where(m)[0]
        if not len(cand): continue
        cand = cand[np.argsort(DX[a, cand], kind='stable')[:MAX_CAND]]
        resA = DY[a, cand] - (sL[a] * DX[a, cand] if cL[a] > 0 else 0.0)
        order = np.argsort(np.abs(resA), kind='stable'); orank = np.empty(len(cand)); orank[order] = np.arange(len(cand))
        srt = np.sort(np.abs(resA)); omargin = (srt[1] - srt[0]) / hd if len(cand) > 1 else 5.0
        for t, b in enumerate(cand):
            dx = DX[a, b]; dy = DY[a, b]; resB = dy - (sR[b] * dx if cR[b] > 0 else 0.0)
            c = np.arange(n); inside = (xc > xc[a] + DX_MIN * hd) & (xc < xc[b] - DX_MIN * hd)
            line = yc[a] + dy * (xc - xc[a]) / dx; blockers = float((inside & (np.abs(yc - line) <= 0.5 * hd)).sum())
            pairs.append((a, int(b))); rows.append([dx / hd, dy / hd, dy / pitch, abs(dy) / pitch, dx / spacing, w[a] / hd, h[a] / hd, w[b] / hd, h[b] / hd,
                                                    h[b] / max(h[a], 1e-6), w[b] / max(w[a], 1e-6), pin[a], pin[b], low[a], high[a], low[b], high[b],
                                                    sL[a], cL[a], sR[b], cR[b], resA[t] / hd, resB / hd, orank[t], len(cand), omargin, 0, 0, 0, blockers, t,
                                                    pitch / hd, spacing / hd, *flags[a], *flags[b]])
    if not pairs: return [], np.zeros((0, NF), np.float32)
    X = np.array(rows, float); pa = np.array(pairs); ci = {k: i for i, k in enumerate(FEATURES)}
    for b in np.unique(pa[:, 1]):  # rank of A among the notes that could precede b, by |resB|
        sel = np.where(pa[:, 1] == b)[0]; r = np.abs(X[sel, ci['res_B_hd']]); o = np.argsort(r, kind='stable'); rk = np.empty(len(sel)); rk[o] = np.arange(len(sel))
        X[sel, ci['in_rank']] = rk; X[sel, ci['in_count']] = len(sel); X[sel, ci['in_margin_hd']] = (np.sort(r)[1] - np.sort(r)[0]) if len(sel) > 1 else 5.0
    return [(idx[a], idx[b]) for a, b in pairs], X.astype(np.float32)


# ---------------------------------------------------------------------------------------------- truth and provenance
def true_rows(symbols):
    """(row id, rank) of every ground-truth NOTE symbol (by index into symbols), from the original rules on the clean page."""
    import contextlib
    from test_assemble_hw import baseline_rules
    with baseline_rules(): rows = A.assemble([{'cls': y['cls'], 'box': tuple(y['box'])} for y in symbols])
    where = {tuple(y['box']): i for i, y in enumerate(symbols) if y['cls'] not in MARK_CLASSES}
    row_of, rank_of = {}, {}
    for ri, r in enumerate(rows):
        for k, nn in enumerate(r): row_of[where[tuple(nn['box'])]] = ri; rank_of[where[tuple(nn['box'])]] = k
    return row_of, rank_of


def distort_ids(symbols, s, rng):
    """test_assemble_hw.distort with provenance: dets [{'cls', 'box', 'src'}]; src = index of the ground-truth symbol, -1 = extra."""
    cx = lambda b: (b[0] + b[2]) / 2; cy = lambda b: (b[1] + b[3]) / 2
    rows = A.assemble([{'cls': y['cls'], 'box': tuple(y['box'])} for y in symbols])
    notes = [n for r in rows for n in r]
    if not notes: return []
    hd = float(np.median([n['box'][3] - n['box'][1] for n in notes if n['note'] != '.'] or [20.0]))
    row_of_note = {tuple(n['box']): ri for ri, r in enumerate(rows) for n in r}
    nc = np.array([[cx(n['box']), cy(n['box'])] for n in notes]); nrow = np.array([row_of_note[tuple(n['box'])] for n in notes])
    rx0 = [min(cx(n['box']) for n in r) for r in rows]
    tilt = rng.uniform(-0.05, 0.05, len(rows)) * s
    off = rng.normal(0, 0.15 * hd * s, len(rows))
    walk = []
    for r in rows:
        gx = np.array([np.mean([cx(n['box']) for n in r[i:i + 4]]) for i in range(0, len(r), 4)])
        walk.append((gx, np.cumsum(rng.normal(0, 0.25 * hd * s, len(gx)))))
    allb = np.array([y['box'] for y in symbols], float)
    ax, ay = allb[:, 0].min(), allb[:, 1].min()
    sx, sy = 1 + 2 * s * rng.uniform(), 1 + 1 * s * rng.uniform()
    th = np.radians(rng.uniform(-3, 3) * s)
    out = []
    for si, y in enumerate(symbols):
        b = tuple(y['box']); is_note = y['cls'] not in MARK_CLASSES
        if is_note and rng.random() < 0.05 * s: continue
        x, yy = cx(b), cy(b)
        if b in row_of_note: ri = row_of_note[b]
        else: ri = int(nrow[np.argmin(np.abs(nc[:, 0] - x) + 2 * np.abs(nc[:, 1] - yy))])
        X = ax + sx * (x - ax); Y = ay + sy * (yy - ay)
        Y += off[ri] + tilt[ri] * (X - (ax + sx * (rx0[ri] - ax))) + float(np.interp(x, *walk[ri]))
        X += rng.normal(0, (0.10 if is_note else 0.03) * hd * s); Y += rng.normal(0, (0.10 if is_note else 0.03) * hd * s)
        f = 1 + s * rng.uniform(-0.2, 0.3)
        out.append([y['cls'], X, Y, (b[2] - b[0]) * f, (b[3] - b[1]) * f, si])
    if not out: return []
    P = np.array([[o[1], o[2]] for o in out])
    for _ in range(rng.poisson(0.03 * s * len(notes))):
        out.append([str(int(rng.integers(1, 8))), rng.uniform(P[:, 0].min(), P[:, 0].max()), rng.uniform(P[:, 1].min(), P[:, 1].max()),
                    hd * 0.6 * rng.uniform(0.8, 1.2), hd * rng.uniform(0.8, 1.2), -1])
    P = np.array([[o[1], o[2]] for o in out]); c0 = (P.min(0) + P.max(0)) / 2; ct, st = np.cos(th), np.sin(th)
    dets = []
    for c, X, Y, w, h, si in out:
        dx, dy = X - c0[0], Y - c0[1]; X, Y = c0[0] + dx * ct - dy * st, c0[1] + dx * st + dy * ct
        dets.append({'cls': c, 'box': (X - w / 2, Y - h / 2, X + w / 2, Y + h / 2), 'src': si})
    return dets


def link_labels(dets, pairs, row_of, rank_of):
    """(y, n_true, n_found): y[k] = 1 when pairs[k] = (a, b) is a true successor link; n_true = true successor links among the
    surviving notes; n_found = how many of them are among the candidate pairs (the window's coverage)."""
    byrow = {}
    for i, d in enumerate(dets):
        if d.get('src', -1) >= 0 and d['src'] in row_of: byrow.setdefault(row_of[d['src']], []).append((rank_of[d['src']], i))
    succ = {}
    for lst in byrow.values():
        lst.sort()
        for (_, a), (_, b) in zip(lst, lst[1:]): succ[a] = b
    y = np.array([1 if succ.get(a) == b else 0 for a, b in pairs], np.uint8)
    return y, len(succ), int(y.sum())
