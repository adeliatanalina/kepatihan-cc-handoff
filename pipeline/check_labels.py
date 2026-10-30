"""Draw YOLO labels on random tiles into a contact sheet. Usage: python check_labels.py <split_dir> <out.png> [n] [pattern]"""
import sys, os, random, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES
d, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
pat = sys.argv[4] if len(sys.argv) > 4 else ''
ims = sorted(f for f in os.listdir(os.path.join(d, 'images')) if pat in f); random.Random(1).shuffle(ims)
COL = {'gong': (0, 0, 255), 'kenong': (255, 0, 0), 'kempul': (0, 160, 0), 'garis': (0, 90, 160), 'gong_suwuk': (255, 0, 255), 'kethuk': (200, 200, 0)}
tiles = []
for f in ims[:n]:
    im = cv2.cvtColor(cv2.imread(os.path.join(d, 'images', f), 0), cv2.COLOR_GRAY2BGR); T = im.shape[0]
    for line in open(os.path.join(d, 'labels', f[:-4] + '.txt')).read().split('\n'):
        if not line: continue
        c, x, y, w, h = line.split(); c = CLASSES[int(c)]; x, y, w, h = [float(v) * T for v in (x, y, w, h)]
        col = COL.get(c, (160, 0, 160) if 'high' in c else ((0, 120, 255) if 'low' in c else (120, 120, 120)))
        cv2.rectangle(im, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), col, 1)
        cv2.putText(im, c, (int(x - w / 2), int(y + h / 2) + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1)
    tiles.append(im)
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
cv2.imwrite(out, np.vstack(rows))
