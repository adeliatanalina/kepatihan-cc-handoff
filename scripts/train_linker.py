"""Train the next-note linker on the TRAIN pair set (cache/pairs/train.npz, built by make_pair_data.py) with the frozen
parameters of pipeline/linker.py (HistGradientBoostingClassifier, one thread). Nothing is selected here: no validation,
no early stopping, no tuning. Writes cache/models/linker_v1.joblib and prints its SHA-256.

Usage: .venv/bin/python scripts/train_linker.py
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import linker, pair_data

OUT = f'{ROOT}/cache/models/linker_v1.joblib'


def main():
    if os.path.exists(OUT): sys.exit(f'{OUT} exists; the model is trained once (delete it deliberately to retrain).')
    z = np.load(f'{ROOT}/cache/pairs/train.npz'); X, y = z['X'], z['y']
    assert list(z['features']) == pair_data.FEATURES, 'feature list of the data does not match pair_data.FEATURES'
    print(f'training on {len(y)} candidate links ({int(y.sum())} positive), {X.shape[1]} features, params {linker.HGB_PARAMS}, threads {linker.THREADS}', flush=True)
    t0 = time.time(); model = linker.fit_model(X, y); sha = linker.save_model(model, OUT)
    print(f'done in {time.time() - t0:.0f} s; {OUT}; sha256 {sha}; trees {model.n_iter_}')
    json.dump({'sha256': sha, 'params': linker.HGB_PARAMS, 'threads': linker.THREADS, 'n_train_links': int(len(y)), 'features': pair_data.FEATURES},
              open(f'{ROOT}/cache/models/linker_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
