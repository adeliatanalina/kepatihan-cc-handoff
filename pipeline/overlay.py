"""Draw annotation boxes on rendered page. Usage: python overlay.py <pdf_dir> <annotations.json> <file> <page> <out.png> [crop x0 y0 x1 y1 in pt]"""
import sys, json, os
import pypdfium2 as pdfium
from PIL import ImageDraw
d, ann, f, pi, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
A = json.load(open(ann))[f][pi]; S = 300 / 72
img = pdfium.PdfDocument(os.path.join(d, f))[pi].render(scale=S).to_pil().convert('RGB'); dr = ImageDraw.Draw(img)
COL = {'gong': 'red', 'kenong': 'blue', 'kempul': 'green', 'gong_suwuk': 'magenta', 'kethuk': 'cyan', 'garis': 'brown'}
for s in A['symbols']:
    x0, y0, x1, y1 = [v * S for v in s['box']]; c = COL.get(s['cls'], 'purple' if 'high' in s['cls'] else ('darkorange' if 'low' in s['cls'] else 'gray'))
    dr.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=c, width=2)
    if s['cls'] in COL or s['cls'] != 'pin': dr.text((x0, y1 + 3), s['cls'], fill=c)
if len(sys.argv) > 6:
    img = img.crop(tuple(int(float(v) * S) for v in sys.argv[6:10]))
img.save(out)
