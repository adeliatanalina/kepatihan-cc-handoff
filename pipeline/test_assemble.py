"""Sanity test: feed GROUND-TRUTH boxes into assemble() and compare with the PDF's own symbol order."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble import assemble, to_text, MARK_CLASSES, split_note
A = json.load(open(sys.argv[1])); tot = ok = 0; bad = []
split = sys.argv[2] if len(sys.argv) > 2 else None  # optional filter: train / val / test
for f, pages in A.items():
    if isinstance(pages, dict):  # ground_truth.json is {file: {split, pages}}; the older format is {file: [pages]}
        if split and not pages['split'].startswith(split): continue
        pages = pages['pages']
    for p in pages:
        syms = p['symbols']
        # reference from text order: marks follow their note, kethuk precedes it
        ref = []; pending = []
        for s in syms:
            if s['cls'] == 'kethuk': pending.append('kethuk'); continue
            if s['cls'] in MARK_CLASSES:
                if ref and s['cls'] not in ref[-1][2]: ref[-1][2].append(s['cls'])
                continue
            n, o = split_note(s['cls']); ref.append([n, o, pending]); pending = []
        rows = assemble([{'cls': s['cls'], 'box': s['box']} for s in syms])
        hyp = [[n['note'], n['octave'], n['marks']] for r in rows for n in r]
        norm = lambda L: [(a, b, tuple(sorted(c))) for a, b, c in L]
        tot += 1
        if norm(ref) == norm(hyp): ok += 1
        else: bad.append((f, p['page'], len(ref), len(hyp), sum(x != y for x, y in zip(norm(ref), norm(hyp)))))
print(f'{ok}/{tot} pages reassembled exactly'); print('mismatches (file, page, n_ref, n_hyp, n_diff):', bad[:15])
