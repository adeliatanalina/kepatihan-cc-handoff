"""Score a VLM baseline (ChatGPT / Claude / Gemini) on the same photos with the same metrics.

How to collect the answers: open the chat app, start a NEW chat per photo, upload the photo, paste PROMPT
(below) unchanged, and save the reply as <photo name>.txt (e.g. 01_a.txt) in one folder.

Usage: python vlm_eval.py --answers DIR --list daftar_foto.csv --pdfs PDF_DIR --out vlm_results.csv
"""
import argparse, csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import extract_pdf
from eval_sequence import reference, score, EVAL_MARKS, prf

PROMPT = """This photo shows a page of Javanese gamelan notation (kepatihan / balungan).
Transcribe ONLY the notation, row by row, top to bottom, left to right. Ignore the title, section names and lyrics.

Write one notation row per line, notes separated by single spaces. Use exactly this format for each note:
- the digit 1-7, or a dot . for a rest (pin)
- add ' right after the digit if it has a dot ABOVE (high octave), e.g. 1'
- add , right after the digit if it has a dot BELOW (low octave), e.g. 6,
- put the note in parentheses if it is circled (gong), e.g. (5,)
- add ^ after the note if it has an arc above it like a frown (kenong), e.g. 2^
- add v after the note if it has an arc above it like a smile (kempul), e.g. 3v
- add + after the note if it has a small + mark (kethuk)
Output only the transcription lines, with no explanation."""

TOK = re.compile(r"\(?\s*([1-7.])\s*(['’`,]?)\s*((?:\(s\)|[\^v+_])*)\s*\)?\s*((?:\(s\)|[\^v+_])*)")


def parse(text):
    notes = []
    for line in text.splitlines():
        line = line.strip().strip('`')
        if not line or re.search(r'[a-uw-zA-Z]{2,}', line): continue  # skip prose / headings
        for raw in line.split():
            m = TOK.fullmatch(raw)
            if not m: continue
            d, o, mk1, mk2 = m.groups(); mk = mk1 + mk2
            octave = '' if d == '.' else ('high' if o and o in "'’`" else 'low' if o == ',' else 'mid')
            marks = []
            if raw.startswith('(') and not raw.startswith('(s'): marks.append('gong')
            if '^' in mk: marks.append('kenong')
            if 'v' in mk: marks.append('kempul')
            if '+' in mk: marks.append('kethuk')
            if '_' in mk: marks.append('garis')
            if '(s)' in mk: marks.append('gong_suwuk')
            notes.append({'note': d, 'octave': octave, 'marks': marks})
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', required=True); ap.add_argument('--list', required=True)
    ap.add_argument('--pdfs', required=True); ap.add_argument('--out', default='vlm_results.csv')
    ap.add_argument('--print_prompt', action='store_true')
    a = ap.parse_args()
    if a.print_prompt: print(PROMPT); return
    ids = {r['ID']: r for r in csv.DictReader(open(a.list))}
    rows, marks = [], {}
    for f in sorted(os.listdir(a.answers)):
        if not f.endswith('.txt'): continue
        pid, c = f[:-4].split('_')
        ref = reference(extract_pdf(os.path.join(a.pdfs, ids[pid]['file']))[0][0]['symbols'])
        s = score(parse(open(os.path.join(a.answers, f), encoding='utf-8').read()), ref)
        cond = {'a': 'normal', 'b': 'tilted', 'c': 'bad_light'}.get(c, c); marks.setdefault(cond, []).append(s['marks'])
        rows.append({'photo': f, 'condition': cond, **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items() if k != 'marks'}})
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    import pandas as pd
    print(pd.DataFrame(rows).groupby('condition')[['SER', 'pitch_acc', 'octave_acc', 'exact_gatra']].agg(['mean', 'median']).round(3).to_string())
    for cond, L in marks.items():
        tot = {m: np.sum([x[m] for x in L], axis=0) for m in EVAL_MARKS}
        print(cond, ' '.join(f"{m}:F1={prf(tot[m])[2]:.3f}" for m in ['gong', 'kenong', 'kempul']))


if __name__ == '__main__':
    main()
