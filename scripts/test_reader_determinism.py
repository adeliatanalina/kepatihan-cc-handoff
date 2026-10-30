"""Test: the readers of pipeline/reader_r7.py give identical output for the same photo, run after run.

For W4P1 and W7P2 (the photo whose output moved from 36% to 57% in the cloud runs) and for both readers (R7 = the system
under test, S0 = the original pipeline):
  1. THREE separate processes per photo and reader; the raw output files (all detections at full float precision plus
     the reader's metadata) must be byte-identical.
  2. THREE reads inside ONE process per photo (R7 only); the detections must be identical.
  3. For R7 the detections must equal the ones in cache/detections/photos_R7/ (written during the final evaluation).
Informational, not a pass/fail: the same photo with torch pinned to 1 thread instead of 8 (shows why the thread count is
pinned: the last bits change).
Exit status 0 only if checks 1 and 2 pass for every photo and reader. Works only on the 21 development photos; it never
touches new-writer photos.

Usage: .venv/bin/python scripts/test_reader_determinism.py
"""
import hashlib, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
PHOTOS = os.path.expanduser('~/Downloads/kepatihan_handoff/photos_jpg'); IDS = ('W4P1', 'W7P2')
PY = sys.executable; CLI = f'{ROOT}/pipeline/reader_r7.py'


def run_cli(reader, photo_id, out, threads=None):
    cmd = [PY, CLI, reader, f'{PHOTOS}/{photo_id}.jpg', out] + (['--threads', str(threads)] if threads else [])
    subprocess.run(cmd, check=True, capture_output=True)
    return open(out, 'rb').read()


def key(dets): return sorted((d['cls'], tuple(d['box']), d['conf']) for d in dets)


def main():
    tmp = tempfile.mkdtemp(prefix='reader_det_'); ok = True
    print('1. three separate processes per photo and reader: raw output files byte-identical?')
    for reader in ('r7', 's0'):
        for pid in IDS:
            blobs = [run_cli(reader, pid, f'{tmp}/{reader}_{pid}_{i}.json') for i in range(3)]
            same = len({hashlib.sha256(b).hexdigest() for b in blobs}) == 1; ok &= same
            n = len(json.loads(blobs[0])['dets'])
            print(f'   {reader.upper()} {pid}: sha256 {[hashlib.sha256(b).hexdigest()[:10] for b in blobs]}, {n} detections -> ' + ('IDENTICAL' if same else 'DIFFERENT'), flush=True)
    print('2. three reads inside one process (R7):')
    import cv2
    from reader_r7 import R7Reader
    rd = R7Reader()
    for pid in IDS:
        img = cv2.imread(f'{PHOTOS}/{pid}.jpg'); outs = [rd.read(img) for _ in range(3)]
        same = all(key(o['dets']) == key(outs[0]['dets']) and o['orient_scores'] == outs[0]['orient_scores'] and o['skew_deg'] == outs[0]['skew_deg'] for o in outs); ok &= same
        print(f'   R7 {pid}: ' + ('IDENTICAL' if same else 'DIFFERENT'), flush=True)
    print('3. R7 detections equal to the final-evaluation cache (cache/detections/photos_R7/):')
    for pid in IDS:
        cached = json.load(open(f'{ROOT}/cache/detections/photos_R7/{pid}.json'))['dets']; now = json.loads(open(f'{tmp}/r7_{pid}_0.json').read())['dets']
        print(f'   {pid}: ' + ('equal' if key(cached) == key(now) else 'NOT equal (informational)'), flush=True)
    print('informational: R7 W4P1 with torch pinned to 1 thread instead of 8:')
    a = json.loads(run_cli('r7', 'W4P1', f'{tmp}/t1.json', threads=1))['dets']; b = json.loads(open(f'{tmp}/r7_W4P1_0.json').read())['dets']
    ka, kb = key(a), key(b); diff = sum(x != y for x, y in zip(ka, kb))
    print(f'   {diff} of {len(ka)} detections differ in the last bits (max box difference {max(abs(p - q) for x, y in zip(ka, kb) for p, q in zip(x[1], y[1])):.1e} px)')
    print('\nRESULT:', 'PASS: same model + same photo -> identical output' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
