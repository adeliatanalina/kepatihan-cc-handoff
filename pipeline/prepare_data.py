"""STEP 1-2-4: inventory, clean and split the gamelanbvg PDFs into one tidy folder + manifest.csv.

  1. inventory  : read every PDF's title, laras, pathet, form, pages, notation font
  2. clean      : drop unreadable PDFs and PDFs without notation text, drop byte-identical duplicates,
                  group different files of the SAME song (same title) so they always land in the same split
  4. split      : 80/10/10 train/val/test by song group, stratified by laras (pelog/slendro);
                  songs that also appear in the Mendeley dataset are forced into test (cross-font test stays unseen)

Usage: python prepare_data.py --src DIR1 [DIR2 ...] --out DATA_DIR [--mendeley_titles "Ladrang Sumyar" ...]
"""
import argparse, collections, csv, hashlib, os, random, re, shutil, sys, unicodedata
import pypdfium2 as pdfium
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import extract_pdf

PATHET = [('pelog', 'lima'), ('pelog', 'nem'), ('pelog', 'barang'), ('slendro', 'nem'), ('slendro', 'sanga'), ('slendro', 'manyura')]
FORMS = ['ayak', 'srepegan', 'sampak', 'lancaran', 'bubaran', 'ketawang', 'ladrang', 'jineman', 'langgam', 'kemuda', 'gendhing']


def norm(s):
    return re.sub(r'[^a-z0-9 ]', '', unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower())


def describe(path):
    doc = pdfium.PdfDocument(path); title = doc.get_metadata_dict().get('Title', '') or os.path.basename(path)
    t = norm(title)
    laras = 'pelog' if 'pelog' in t else 'slendro' if 'slendro' in t else '?'
    pathet = next((p for l, p in PATHET if l == laras and f'pathet {p}' in t), '?')
    form = next((f for f in FORMS if re.search(r'\b' + f, t)), '?')
    return title, laras, pathet, form, len(doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mendeley_titles', nargs='*', default=[]); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'pdfs'), exist_ok=True)
    log = collections.Counter(); rows = []; seen_hash = {}
    # prefer later sources' file names (they carry the PATHET_FORM_ prefix) by visiting them first
    files = [os.path.join(d, f) for d in reversed(a.src) for f in sorted(os.listdir(d)) if f.lower().endswith('.pdf')]
    log['found'] = len(files)
    for p in files:
        try:
            title, laras, pathet, form, pages = describe(p)
        except Exception:
            log['dropped: unreadable'] += 1; continue
        h = hashlib.md5(open(p, 'rb').read()).hexdigest()
        if h in seen_hash:
            log['dropped: exact duplicate'] += 1; continue
        ann, unk = extract_pdf(p); n_sym = sum(len(x['symbols']) for x in ann)
        if n_sym == 0:
            log['dropped: no notation text layer'] += 1; continue
        seen_hash[h] = p
        rows.append({'file': os.path.basename(p), 'title': title, 'laras': laras, 'pathet': pathet, 'form': form,
                     'pages': pages, 'symbols': n_sym, 'group': norm(title), 'src': p})
    # songs sharing a title -> same group (already by construction); report them
    groups = collections.defaultdict(list)
    for r in rows: groups[r['group']].append(r)
    log['kept files'] = len(rows); log['song groups'] = len(groups)
    log['groups with >1 file (kept together)'] = sum(len(v) > 1 for v in groups.values())
    # split by group, stratified by laras
    rng = random.Random(a.seed); forced = [norm(t).replace(' ', '') for t in a.mendeley_titles]
    split_of = {}
    for laras in sorted(set(r['laras'] for r in rows)):
        gs = sorted(g for g, v in groups.items() if v[0]['laras'] == laras); rng.shuffle(gs)
        test_forced = [g for g in gs if any(m in g.replace(' ', '') for m in forced)]
        rest = [g for g in gs if g not in test_forced]
        n_test = max(0, round(len(gs) * 0.1) - len(test_forced)); n_val = round(len(gs) * 0.1)
        for g in test_forced + rest[:n_test]: split_of[g] = 'test'
        for g in rest[n_test:n_test + n_val]: split_of[g] = 'val'
        for g in rest[n_test + n_val:]: split_of[g] = 'train'
    for r in rows:
        r['split'] = split_of[r['group']]; r['in_mendeley'] = any(m in r['group'].replace(' ', '') for m in forced)
        shutil.copy(r['src'], os.path.join(a.out, 'pdfs', r['file']))
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
        cols = ['file', 'title', 'laras', 'pathet', 'form', 'pages', 'symbols', 'group', 'split', 'in_mendeley']
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print('\n'.join(f'{k:>40}: {v}' for k, v in log.items()))
    tab = collections.Counter((r['split'], r['laras']) for r in rows)
    print('\nfiles per split x laras:'); [print(f'  {s:<6} pelog={tab[(s, "pelog")]:<4} slendro={tab[(s, "slendro")]}') for s in ['train', 'val', 'test']]


if __name__ == '__main__':
    main()
