"""Extract exact glyph boxes for every notation symbol from gamelanbvg PDFs (pdfium tight char boxes).
Usage: python extract.py <pdf_dir> <out_json>"""
import sys, os, re, json, ctypes, collections
import pypdfium2 as pdfium, pypdfium2.raw as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import class_of, NOTE_CODES, MARK_CODES

def to_display(l, b, r, t, rot, uw, uh):
    """PDF user-space box (y up, unrotated) -> displayed top-left box after /Rotate."""
    if rot == 0:   return (l, uh - t, r, uh - b)
    if rot == 90:  return (b, l, t, r)
    if rot == 180: return (uw - r, b, uw - l, t)
    if rot == 270: return (uh - t, uw - r, uh - b, uw - l)
    raise ValueError(rot)

def extract_pdf(path):
    pdf = pdfium.PdfDocument(path); pages = []; unknown = collections.Counter()
    buf = ctypes.create_string_buffer(256); flags = ctypes.c_int()
    for pi in range(len(pdf)):
        page = pdf[pi]; W, H = page.get_size(); rot = page.get_rotation(); tp = page.get_textpage(); syms = []
        uw, uh = (H, W) if rot in (90, 270) else (W, H)  # unrotated (cropped) page size
        cx0, cy0 = page.get_cropbox()[:2]  # rendering starts at the CropBox, not at (0, 0)
        for i in range(tp.count_chars()):
            R.FPDFText_GetFontInfo(tp, i, buf, 256, ctypes.byref(flags))
            fn = buf.value
            if b'Balungan' not in fn and not re.match(rb'^(?:[A-Z]{6}\+)?TT[0-9A-Fa-f]+o00$', fn): continue
            code = chr(R.FPDFText_GetUnicode(tp, i))
            if code.isspace(): continue
            l, b, r, t = tp.get_charbox(i)
            cls = class_of(code)
            if cls is None:
                if code not in '[]$': unknown[code] += 1
                continue
            if r - l < 0.3 or t - b < 0.3: unknown['degenerate:' + code] += 1; continue
            box = to_display(l - cx0, b - cy0, r - cx0, t - cy0, rot, uw, uh)
            syms.append({'code': code, 'cls': cls, 'box': [round(v, 2) for v in box]})
        pages.append({'page': pi, 'w': W, 'h': H, 'rot': rot, 'symbols': syms})
    return pages, unknown

if __name__ == '__main__':
    d, out = sys.argv[1], sys.argv[2]; res = {}; tot = collections.Counter(); unk = collections.Counter()
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith('.pdf'): continue
        pages, u = extract_pdf(os.path.join(d, f)); res[f] = pages; unk.update(u)
        for p in pages: tot.update(s['cls'] for s in p['symbols'])
    json.dump(res, open(out, 'w'))
    print(len(res), 'pdfs,', sum(tot.values()), 'symbols'); print('per class:', sorted(tot.items(), key=lambda x: -x[1]))
    print('unlabelled codes:', dict(unk))
