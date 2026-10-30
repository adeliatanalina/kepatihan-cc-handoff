"""Check how the parser reads each ChatGPT answer: lines skipped as prose, tokens dropped, notes kept vs reference."""
import os, re, sys
import pandas as pd
ROOT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from vlm_eval import parse, TOK

ans = sys.argv[1]
L = pd.read_csv(os.path.join(ROOT, 'data', 'daftar_tulisan.csv'))
files = {f.lower(): f for f in os.listdir(ans)}
for _, r in L.iterrows():
    f = files.get(r['ID'].lower() + '.txt')
    if not f:
        print(f"{r['ID']}: MISSING"); continue
    text = open(os.path.join(ans, f), encoding='utf-8', errors='replace').read()
    skipped, dropped = [], []
    for line in text.splitlines():
        s = line.strip().strip('`')
        if not s: continue
        if re.search(r'[a-uw-zA-Z]{2,}', s): skipped.append(s); continue
        dropped += [t for t in s.split() if not TOK.fullmatch(t)]
    n = len(parse(text))
    flag = '  <-- CHECK' if (skipped or dropped or n < 0.5 * r['notes']) else ''
    print(f"{r['ID']}: parsed {n} notes (truth {r['notes']}), {len(skipped)} prose lines skipped, {len(dropped)} tokens dropped{flag}")
    for s in skipped[:5]: print('     skipped:', s[:100])
    if dropped: print('     dropped:', ' '.join(dropped[:20]))
