"""Deterministic page readers: the same model + the same photo give identical detections on the same machine.

R7Reader  the system under test: page orientation chosen by the PRINTED-ONLY model, detection by the FINE-TUNED model,
          then deskew + a second detection when the estimated tilt is above 1.5 deg (the steps of
          scripts/cache_final_detections.read_r7 and scripts/orient_fix_eval.read).
S0Reader  the original pipeline: the printed-only model chooses its own orientation (predict_page.read_page).
Both run on the CPU at conf 0.25, check the weights' md5, and call set_deterministic() before the models are built.

set_deterministic: fixed numpy / torch seeds, torch deterministic algorithms (warn_only), cudnn deterministic and no
benchmark autotuning, and a fixed torch thread count THREADS (the number of threads changes the float summation order,
and ultralytics would otherwise pick min(8, cores - 1) itself; see scripts/test_reader_determinism.py).
Determinism here means: same machine type, same library versions, same weights, same photo -> identical output.
It is not promised across a GPU, a different CPU architecture or other torch / ultralytics versions.

CLI: python pipeline/reader_r7.py {r7|s0} PHOTO.jpg OUT.json [--threads N]
"""
import argparse, functools, hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

DL = os.path.expanduser('~/Downloads')
OLD_W = f'{DL}/kepatihan_finetune_files/best.pt'   # printed-only
NEW_W = f'{DL}/results/results_hw/best.pt'          # fine-tuned
MD5 = {'old': 'a07065a5448976291b77d40f4d91a6a7', 'new': '2e3fc8e34bf27964af1976cb08fc3c69'}
# Pinned torch thread count. Measured (scripts/test_reader_determinism.py): the count changes only the last bits of the
# detections (W4P1, 1 vs 8 threads: 23 of 120 boxes differ by <= 7e-5 px, confidences by <= 1.3e-6, assembled text
# identical), but bit-identical output needs a fixed count. 8 is what ultralytics itself chose on this 11-core machine
# (min(8, cores - 1)) when every cache so far was written, so pinning 8 reproduces those caches exactly.
THREADS = 8


def set_deterministic(threads=THREADS):
    import torch
    np.random.seed(0); torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    if threads:
        # ultralytics re-sets the torch thread count to NUM_THREADS = min(8, cores - 1) every time a predictor is set up
        # (utils/torch_utils.select_device), so pin ITS constant as well; otherwise the count depends on the machine.
        import ultralytics.utils.torch_utils as ut
        ut.NUM_THREADS = int(threads); torch.set_num_threads(int(threads))


def _load(path, want_md5):
    from ultralytics import YOLO
    got = hashlib.md5(open(path, 'rb').read()).hexdigest()
    if got != want_md5: raise SystemExit(f'wrong weights {path}: md5 {got}, expected {want_md5}')
    m = YOLO(path); m.predict = functools.partial(m.predict, device='cpu')  # detect_tiled calls model.predict(...)
    return m


class R7Reader:
    def __init__(self, old_w=OLD_W, new_w=NEW_W, conf=0.25, threads=THREADS):
        set_deterministic(threads)
        self.old, self.new, self.conf = _load(old_w, MD5['old']), _load(new_w, MD5['new']), conf
        import torch; self.meta = {'reader': 'R7', 'conf': conf, 'threads': torch.get_num_threads(), 'torch': torch.__version__, 'weights_md5': MD5}

    def read(self, img):
        import cv2, predict_page as pp
        from assemble import estimate_skew, MARK_CLASSES
        small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
        sc = [sum(d['conf'] for d in pp._scaled_detect(self.old, np.ascontiguousarray(np.rot90(small, -q)), 0.4) if d['cls'] not in MARK_CLASSES) for q in range(4)]
        k = int(np.argmax(sc))
        if k: img = np.ascontiguousarray(np.rot90(img, -k))
        dets = pp._scaled_detect(self.new, img, self.conf); skew, redone = None, False
        if len(dets) >= 10:
            skew = float(np.degrees(estimate_skew(dets)))
            if abs(skew) > 1.5: img = pp._rotate_image(img, skew); dets = pp._scaled_detect(self.new, img, self.conf); redone = True
        return {**self.meta, 'orient_scores': sc, 'orient_k': k, 'skew_deg': skew, 'redetected': redone, 'dets': dets}


class S0Reader:
    def __init__(self, old_w=OLD_W, conf=0.25, threads=THREADS):
        set_deterministic(threads); self.model, self.conf = _load(old_w, MD5['old']), conf
        import torch; self.meta = {'reader': 'S0', 'conf': conf, 'threads': torch.get_num_threads(), 'torch': torch.__version__, 'weights_md5': {'old': MD5['old']}}

    def read(self, img):
        import predict_page as pp
        return {**self.meta, 'dets': pp.read_page(self.model, img, self.conf)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reader', choices=['r7', 's0']); ap.add_argument('photo'); ap.add_argument('out'); ap.add_argument('--threads', type=int, default=THREADS)
    a = ap.parse_args()
    import cv2
    img = cv2.imread(a.photo)
    if img is None: sys.exit(f'cannot read {a.photo}')
    r = (R7Reader if a.reader == 'r7' else S0Reader)(threads=a.threads).read(img)
    json.dump(r, open(a.out, 'w'), indent=0, sort_keys=True)


if __name__ == '__main__':
    main()
