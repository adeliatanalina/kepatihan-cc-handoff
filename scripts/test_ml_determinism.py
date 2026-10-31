"""Test: pipeline/linker.py trains and predicts deterministically (toy data with the real feature width; no photo, no song).

  1. THREE fresh processes each train the frozen model on the same toy data and predict it: the raw prediction bytes, and the
     serialised model, must be byte-identical.
  2. The same with the training and prediction thread count raised to 8 inside the fit / predict calls is reported as
     information (the pinned 1 thread is what is used; this shows whether the count would have mattered).
Exit status 0 only if check 1 passes.

Usage: .venv/bin/python scripts/test_ml_determinism.py
"""
import hashlib, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))


def child(fit_threads, pred_threads):
    import numpy as np, linker, pair_data
    rng = np.random.default_rng(12345); n, f = 60000, pair_data.NF
    X = rng.normal(size=(n, f)).astype(np.float32); X[:, 2] = np.abs(X[:, 2]); z = X[:, 0] * 1.5 - X[:, 3] + 0.5 * X[:, 7] * X[:, 9] + rng.normal(0, 0.8, n)
    y = (z > 0.4).astype(np.uint8); m = linker.fit_model(X[:50000], y[:50000], threads=fit_threads); p = linker.predict_link_proba(m, X[50000:], threads=pred_threads)
    path = tempfile.mktemp(suffix='.joblib'); sha = linker.save_model(m, path); os.remove(path)
    print(json.dumps({'pred': hashlib.sha256(p.astype('float64').tobytes()).hexdigest(), 'model': sha, 'auc_like': float(((p > 0.5) == y[50000:]).mean())}))


def run(fit_threads, pred_threads):
    out = subprocess.run([sys.executable, '-B', __file__, '--child', str(fit_threads), str(pred_threads)], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def main():
    print('1. three fresh processes, pinned to 1 thread: predictions and serialised model byte-identical?')
    runs = [run(1, 1) for _ in range(3)]
    for r in runs: print(f'   prediction sha256 {r["pred"][:12]}, model sha256 {r["model"][:12]}, toy accuracy {r["auc_like"]:.3f}', flush=True)
    ok = len({r['pred'] for r in runs}) == 1 and len({r['model'] for r in runs}) == 1
    print('   ->', 'IDENTICAL' if ok else 'DIFFERENT')
    print('informational: fit and predict on 8 threads vs the pinned 1 thread:')
    r8 = run(8, 8); print(f'   8 threads: prediction {"equal" if r8["pred"] == runs[0]["pred"] else "DIFFERENT"}, model {"equal" if r8["model"] == runs[0]["model"] else "DIFFERENT"} (to the pinned run)')
    print('\nRESULT:', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child': child(int(sys.argv[2]), int(sys.argv[3]))
    else: main()
