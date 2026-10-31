"""Learned next-note linker (S2, switch ASSEMBLER = 'learned'; frozen in NOTES_row_assembly.md, S2-A1 / S2-A2).

score_links(dets)  candidate links of a page (pair_data.pair_features, detections only) and their probabilities from the model;
                   cached by the content of the page, so a grid over decoding settings scores every page once.
decode(...)        links -> rows. Objective J = sum over chosen links of (logit p - logit TAU) + LAMBDA x (number of rows whose
                   length is a positive multiple of 4). Start: linear_sum_assignment (every note at most one successor and one
                   predecessor, only links with p > TAU), then greedy moves, each time the best positive one: join two chains
                   by a candidate link, or cut one link; at most 200 moves; ties go to the smallest link (deterministic).
                   The multiple-of-4 information acts ONLY here (amendment S2-A2), never as a feature.
link_rows(dets, tau, lam)   rows (lists of the note dicts of dets, left to right) for assemble.assemble_column.

Determinism: HistGradientBoostingClassifier with the frozen parameters below, fitted and used on ONE thread; the model file is
checked against its recorded SHA-256 (cache/models/linker_v1.json).
"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

HGB_PARAMS = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=0.0, early_stopping=False, random_state=0)
THREADS = 1
MODEL_PATH = os.path.join(HERE, '..', 'cache', 'models', 'linker_v1.joblib')
MAX_MOVES = 200
_MODEL = None
_SCORES = {}


def fit_model(X, y, threads=THREADS):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    np.random.seed(0)
    with threadpool_limits(limits=threads): return HistGradientBoostingClassifier(**HGB_PARAMS).fit(X, y)


def predict_link_proba(model, X, threads=THREADS):
    """P(link) for every row of X, on `threads` threads (default 1)."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=threads): return model.predict_proba(np.asarray(X, np.float32))[:, 1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()


def save_model(model, path):
    import joblib
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); joblib.dump(model, path); return sha256(path)


def load_model(path, expected_sha256=None):
    import joblib
    if expected_sha256 and sha256(path) != expected_sha256: raise SystemExit(f'model file {path} does not match the recorded SHA-256')
    return joblib.load(path)


def model():
    """The trained linker, loaded once and checked against its recorded SHA-256."""
    global _MODEL
    if _MODEL is None:
        rec = json.load(open(os.path.splitext(MODEL_PATH)[0] + '.json'))
        _MODEL = load_model(MODEL_PATH, rec['sha256'])
    return _MODEL


def score_links(dets):
    """(pairs, p): the candidate links of a page as indices into dets and their probabilities. Cached by page content."""
    import pair_data
    key = hashlib.sha1(('|'.join(d['cls'] for d in dets)).encode() + np.asarray([d['box'] for d in dets], float).tobytes()).hexdigest()
    if key not in _SCORES:
        pairs, X = pair_data.pair_features(dets)
        _SCORES[key] = (pairs, predict_link_proba(model(), X) if len(pairs) else np.zeros(0))
    return _SCORES[key]


def _logit(q):
    q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6); return np.log(q) - np.log1p(-q)


def decode(note_idx, pairs, p, tau, lam, max_moves=MAX_MOVES):
    """Chains (rows) as lists of indices into dets. note_idx: the indices of all notes (singletons stay rows of one note)."""
    from scipy.optimize import linear_sum_assignment
    lt = float(_logit(tau)); n = len(note_idx); pos = {i: k for k, i in enumerate(note_idx)}
    w = {(a, b): float(v) for (a, b), v in zip(pairs, _logit(p) - lt)}
    succ, pred = {}, {}
    if n > 1 and w:
        W = np.zeros((n, n))
        for (a, b), v in w.items():
            if v > 0: W[pos[a], pos[b]] = v
        for r, c in zip(*linear_sum_assignment(-W)):
            if W[r, c] > 0: succ[note_idx[r]] = note_idx[c]; pred[note_idx[c]] = note_idx[r]

    def chains():
        out = []
        for h in note_idx:
            if h in pred: continue
            ch = [h]
            while ch[-1] in succ: ch.append(succ[ch[-1]])
            out.append(ch)
        return out
    if lam > 0:
        edges = sorted(w.items()); four = lambda l: 1 if l % 4 == 0 else 0
        for _ in range(max_moves):
            ch = chains(); cid = {}; where = {}
            for k, c in enumerate(ch):
                for j, i in enumerate(c): cid[i] = k; where[i] = j
            best, move = 1e-9, None
            for (a, b), v in edges:  # join: a is the tail of its chain and b the head of another
                if a in succ or b in pred or cid[a] == cid[b]: continue
                la, lb = len(ch[cid[a]]), len(ch[cid[b]]); g = v + lam * (four(la + lb) - four(la) - four(lb))
                if g > best: best, move = g, ('join', a, b)
            for a, b in sorted(succ.items()):  # cut the link a -> b
                c = ch[cid[a]]; l1 = where[a] + 1; l2 = len(c) - l1; g = -w[(a, b)] + lam * (four(l1) + four(l2) - four(len(c)))
                if g > best: best, move = g, ('cut', a, b)
            if move is None: break
            if move[0] == 'join': succ[move[1]] = move[2]; pred[move[2]] = move[1]
            else: del succ[move[1]]; del pred[move[2]]
    return chains()


def link_rows(dets, tau, lam):
    """Rows (lists of note dicts of dets, left to right) from the learned links."""
    from assemble import MARK_CLASSES
    note_idx = [i for i, d in enumerate(dets) if d['cls'] not in MARK_CLASSES]
    pairs, p = score_links(dets)
    return [[dets[i] for i in c] for c in decode(note_idx, pairs, p, tau, lam)]
