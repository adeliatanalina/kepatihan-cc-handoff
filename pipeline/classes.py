"""Class scheme for kepatihan OMR (Balungan font on gamelanbvg.com PDFs).
Notes: one box per note glyph (octave dot is part of the glyph). Marks: own box."""
NOTE_CODES = {}
for i, c in enumerate('ABCDEFG'): NOTE_CODES[c] = (i + 1, 'low')
for i, c in enumerate('HIJKLMN'): NOTE_CODES[c] = (i + 1, 'mid')
for i, c in enumerate('OPQRSTU'): NOTE_CODES[c] = (i + 1, 'high')
NOTE_CODES['-'] = ('pin', '')
MARK_CODES = {'@': 'gong', ')': 'kenong', '^': 'kempul', '(': 'gong_suwuk', '+': 'kethuk', '_': 'garis', '=': 'garis'}
# everything else in the Balungan font ([ ] $ * . superscript digits, cid:31) stays visible but unlabelled (background)

CLASSES = ([f'{p}' for p in range(1, 8)] + [f'{p}_low' for p in range(1, 8)] + [f'{p}_high' for p in range(1, 8)]
           + ['pin', 'gong', 'kenong', 'kempul', 'gong_suwuk', 'kethuk', 'garis'])
CID = {n: i for i, n in enumerate(CLASSES)}

def class_of(code):
    if code in NOTE_CODES:
        p, o = NOTE_CODES[code]
        return 'pin' if p == 'pin' else (f'{p}' if o == 'mid' else f'{p}_{o}')
    return MARK_CODES.get(code)
