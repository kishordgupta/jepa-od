"""Table of the world-model controls on the small benchmarks (results/ts_wm/*.csv of benchmarks/bench_ts_wm_small.py).

Run from the repository root:  python paper/make_wm_small.py
Writes paper/tables/tab_controls_small.tex and prints the means; mean point-wise ROC-AUC over the five seeds and the
series of a benchmark (synthetic: 15 series, SKAB: 16 files, NAB: 7 series), score `pred` unless named.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, 'results', 'ts_wm')
BENCH = (('synthetic', 'synthetic'), ('SKAB', 'SKAB'), ('NAB', 'NAB'))


def means(name, score='pred'):
    path = os.path.join(IN, name + '.csv')
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[d.score == score]
    out = {}
    for key, prefix in BENCH:
        x = d[d.dataset.str.startswith(prefix)]
        n_expected = {'synthetic': 15, 'SKAB': 80, 'NAB': 35}[key]
        out[key] = x.auc.mean() if len(x) == n_expected else None
    return out


ROWS = [('trained, 10 epochs', '{v}', 'pred'), ('zero epochs', '{v}-e0', 'pred'),
        ('frozen random encoder, trained predictor', '{v}-frozen', 'pred'),
        ('trained on time-shuffled windows', '{v}-shuffle', 'pred'),
        ('predicts observations, not embeddings', '{v}-obs', 'pred')]
body = r'''\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{masked: \rc{lejepa}} & \multicolumn{3}{c}{next state: \rc{lewm}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
surprise (\score{pred}) & synth. & SKAB & NAB & synth. & SKAB & NAB \\
\midrule
'''


def cells(m):
    return ['--' if m is None or m[k] is None else '%.3f' % m[k] for k, _ in BENCH]


for label, pattern, score in ROWS:
    c = []
    for v in ('lejepa', 'lewm'):
        m = means(pattern.format(v=v), score)
        c += cells(m)
        print('%-45s %-7s %s' % (label, v, m))
    body += label + ' & ' + ' & '.join(c) + r' \\' + '\n'
body += r'\midrule' + '\n'
m = means('lejepa-fc')
print('next-state mask', m, 'zero epochs', means('lejepa-fc0'))
body += 'next-state mask, same network & ' + ' & '.join(cells(m)) + r' & & & \\' + '\n'
body += r'\quad zero epochs & ' + ' & '.join(cells(means('lejepa-fc0'))) + r' & & & \\' + '\n'
for label, score in (('open-loop rollout, mean of horizons', 'rollmean'), (r'\quad teacher forcing, same patches', 'tflate')):
    m = means('lewm', score)
    print(label, m)
    body += label + ' & & & & ' + ' & '.join(cells(m)) + r' \\' + '\n'
m0 = means('lewm-e0', 'rollmean')
print('rollout zero epochs', m0)
body += r'''\midrule
no network: raw patches & \multicolumn{6}{c}{0.956 / 0.862 / 0.617 (synthetic / SKAB / NAB)} \\
\bottomrule
\end{tabular}
'''
with open(os.path.join(ROOT, 'paper', 'tables', 'tab_controls_small.tex'), 'w') as f:
    f.write(body)
print('wrote tab_controls_small.tex')
