"""Score ChatGPT's answers on the 21 handwritten pages and compare them with our model, photo by photo.

Answers: a folder with one text file per photo, named like the photo: W1P1.txt ... W7P3.txt (case does not matter).
Each file holds ChatGPT's reply to prompt_chatgpt.txt (one new chat per photo). Prose lines are skipped by the parser.

Both systems are scored the same way: their text output is parsed and compared with the note sequence in the
song's source PDF (no manual labels). Our model's text outputs are in results/our_model_txt/.

Usage (from the kit root):  python tools/score_chatgpt_hw.py --answers PATH_TO_TXT_FOLDER
Outputs: results/chatgpt_handwriting.csv, results/compare_handwriting.csv, results/compare_summary.md,
         results/chart_chatgpt_vs_ours_handwriting.png
"""
import argparse, collections, math, os, random, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from extract import extract_pdf
from eval_sequence import reference, score, EVAL_MARKS, prf
from vlm_eval import parse

ap = argparse.ArgumentParser()
ap.add_argument('--answers', required=True)
ap.add_argument('--ours', default=os.path.join(ROOT, 'results', 'our_model_txt'))
a = ap.parse_args()
L = pd.read_csv(os.path.join(ROOT, 'data', 'daftar_tulisan.csv'))

def find(folder, code):
    for f in os.listdir(folder):
        if re.fullmatch(rf'{code}\.txt', f, re.I): return os.path.join(folder, f)

def bag(pred, ref):
    k = lambda x: (x['note'], x['octave'])
    R, P = collections.Counter(map(k, ref)), collections.Counter(map(k, pred))
    tp = sum((R & P).values()); p = tp / max(1, sum(P.values())); r = tp / max(1, sum(R.values()))
    return 2 * p * r / max(1e-9, p + r)

rows, marks, missing = [], {'chatgpt': [], 'ours': []}, []
for _, r in L.iterrows():
    ref = reference(extract_pdf(os.path.join(ROOT, 'data', 'pdfs', r['file']))[0][0]['symbols'])
    row = {'code': r['ID'], 'writer': r['writer'], 'file': r['file'], 'n_ref': len(ref)}
    for name, folder in [('chatgpt', a.answers), ('ours', a.ours)]:
        p = find(folder, r['ID'])
        if p is None:
            if name == 'chatgpt': missing.append(r['ID'])
            continue
        pred = parse(open(p, encoding='utf-8', errors='replace').read())
        s = score(pred, ref); marks[name].append(s['marks'])
        row.update({f'{name}_n_pred': len(pred), f'{name}_SER': s['SER'], f'{name}_octave_acc': s['octave_acc'],
                    f'{name}_exact_gatra': s['exact_gatra'], f'{name}_bagF1': bag(pred, ref)})
    rows.append(row)
d = pd.DataFrame(rows)
both = d.dropna(subset=['chatgpt_SER', 'ours_SER']).copy()
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
d.to_csv(os.path.join(ROOT, 'results', 'compare_handwriting.csv'), index=False)

def binom_two_sided(k, n):
    if n == 0: return float('nan')
    pk = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(x for x in pk if x <= pk[k] + 1e-12))

diff = both.chatgpt_SER - both.ours_SER  # positive = ours better
w, l = int((diff > 1e-9).sum()), int((diff < -1e-9).sum()); t = len(diff) - w - l
rng = random.Random(0); bs = sorted(np.mean([rng.choice(list(diff)) for _ in diff]) for _ in range(10000))
ci = (bs[249], bs[9749]) if len(diff) else (float('nan'),) * 2
def tot(name):
    T = {m: np.sum([x[m] for x in marks[name]], axis=0) for m in EVAL_MARKS} if marks[name] else {}
    return {m: prf(T[m])[2] for m in ['gong', 'kenong', 'kempul']} if T else {}
mo, mc = tot('ours'), tot('chatgpt')
S = lambda c: both[c].mean() * 100
lines = [
    f'# ChatGPT vs our model on handwritten kepatihan ({len(both)} photos)', '',
    f'Missing ChatGPT answers: {", ".join(missing) if missing else "none"}', '',
    '| Metric | Our model | ChatGPT |', '|---|---|---|',
    f'| Notes wrong, SER (mean %) | {S("ours_SER"):.1f} | {S("chatgpt_SER"):.1f} |',
    f'| Notes wrong, SER (median %) | {both.ours_SER.median()*100:.1f} | {both.chatgpt_SER.median()*100:.1f} |',
    f'| Octave wrong (%) | {100 - S("ours_octave_acc"):.1f} | {100 - S("chatgpt_octave_acc"):.1f} |',
    f'| Gatra not exactly right (%) | {100 - S("ours_exact_gatra"):.1f} | {100 - S("chatgpt_exact_gatra"):.1f} |',
    f'| Note F1 ignoring order | {both.ours_bagF1.mean():.3f} | {both.chatgpt_bagF1.mean():.3f} |',
    f'| Gong / kenong / kempul F1 | {mo.get("gong",0):.2f} / {mo.get("kenong",0):.2f} / {mo.get("kempul",0):.2f} | {mc.get("gong",0):.2f} / {mc.get("kenong",0):.2f} / {mc.get("kempul",0):.2f} |',
    '', f'Per photo: our model better on {w}, ChatGPT better on {l}, tied on {t}. Sign test p = {binom_two_sided(min(w, l), w + l):.4f}.',
    f'SER gap (ChatGPT minus ours) = {diff.mean()*100:.1f} points, 95% bootstrap interval {ci[0]*100:.1f} to {ci[1]*100:.1f}.',
    'Positive gap = our model makes fewer errors. If the interval contains 0, the difference is not significant.',
]
open(os.path.join(ROOT, 'results', 'compare_summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('\nPer photo:'); print(both[['code', 'n_ref', 'ours_SER', 'chatgpt_SER', 'ours_n_pred', 'chatgpt_n_pred']].round(3).to_string(index=False))

# chart in the deck's style
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fdir = os.path.join(ROOT, 'deck', 'fonts')
    for f in os.listdir(fdir): fm.fontManager.addfont(os.path.join(fdir, f))
    plt.rcParams.update({'font.family': 'Inter', 'font.size': 11})
    PANEL, INK, MUTED, GRID, ORANGE, NAVY = '#F5F3F0', '#2B1F18', '#6B635C', '#D9D5CF', '#B5652B', '#2F4858'
    cats = ['Notes wrong (SER)', 'Octave wrong', 'Gatra not exactly right']
    ours = [S('ours_SER'), 100 - S('ours_octave_acc'), 100 - S('ours_exact_gatra')]
    gpt = [S('chatgpt_SER'), 100 - S('chatgpt_octave_acc'), 100 - S('chatgpt_exact_gatra')]
    fig = plt.figure(figsize=(7.55, 4.39), dpi=300, facecolor=PANEL); ax = fig.add_axes([0.07, 0.12, 0.91, 0.68])
    ax.set_facecolor(PANEL); [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0, colors=MUTED, labelsize=10.5); ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    x = np.arange(3); wd = 0.38
    for i, (vals, col) in enumerate([(ours, ORANGE), (gpt, NAVY)]):
        xs = x - wd / 2 + i * wd; ax.bar(xs, vals, width=wd, color=col, edgecolor=PANEL, linewidth=1.5)
        for xx, v in zip(xs, vals): ax.text(xx, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=10.5, color=INK, fontweight='bold' if col == ORANGE else 'normal')
    ax.set_xticks(x, cats); ax.tick_params(axis='x', labelsize=11.5, colors=INK, pad=6); ax.set_ylim(0, 105)
    fig.text(0.5, 0.955, f'Handwritten pages, {len(both)} photos (%), lower is better', ha='center', va='top', fontsize=13, color=INK, fontweight='semibold')
    h = [plt.Line2D([0], [0], marker='o', ls='', markersize=8, markerfacecolor=c, markeredgecolor=c) for c in (ORANGE, NAVY)]
    fig.legend(h, ['This work (YOLO11s)', 'ChatGPT (GPT-6 medium)'], loc='upper center', bbox_to_anchor=(0.5, 0.895), ncol=2, frameon=False, fontsize=10.5, labelcolor=INK)
    out = os.path.join(ROOT, 'results', 'chart_chatgpt_vs_ours_handwriting.png'); fig.savefig(out, facecolor=PANEL); print('\nchart:', out)
except Exception as e:
    print('chart skipped:', e)
