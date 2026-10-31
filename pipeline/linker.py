"""Learned next-note linker (S2, switch ASSEMBLER = 'learned'; frozen in NOTES_row_assembly.md, S2-A1 / S2-A2).

This file holds the model and its deterministic training / prediction. The decoding (linear assignment, the multiple-of-4 prior,
row ordering) and the hook in assemble_column are added later, after the model exists.

Determinism: HistGradientBoostingClassifier with the frozen parameters below (no early stopping, no subsampling, random_state 0);
fitting and prediction run with ONE thread (threadpoolctl) so the result cannot depend on the number of cores; the model file is
identified by its SHA-256. scripts/test_ml_determinism.py checks this in fresh processes.
"""
import hashlib, os, sys
import numpy as np

HGB_PARAMS = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=0.0, early_stopping=False, random_state=0)
THREADS = 1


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
