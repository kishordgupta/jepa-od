"""LaTeX tables of the paper, built from the stored results of the repository.

Run from the repository root:  python paper/make_tables.py
Writes paper/tables/*.tex. Every number comes from a stored table or from the per-series measures.
"""
import glob
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'paper', 'tables')
os.makedirs(OUT, exist_ok=True)

ORDER = [('lejepa', 'S'), ('vicreg', 'S'), ('kerjepa', 'S'), ('lpjepa', 'S'), ('lambdajepa', 'S'),
         ('ijepa', 'E'), ('tsjepa', 'E'), ('tjepa', 'E'), ('vjepa', 'E'), ('vjepa21', 'E'), ('cjepa', 'E'),
         ('sjepa', 'E'), ('salt', 'E'), ('njepa', 'E'), ('gmmjepa', 'E'), ('variational', 'E'),
         ('phijepa', 'E'), ('ststjepa', 'E'), ('harjepa', 'E'),
         ('lenepa', 'N'), ('lewm', 'N'), ('subjepa', 'N'), ('straight', 'N'), ('motionjepa', 'N'),
         ('hepa', 'N'), ('cfjepa', 'N'), ('scjepa', 'C')]
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
CONTROL = {'subjepa': 'lewm', 'straight': 'lewm', 'motionjepa': 'lewm'}


def read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def md_table(path, heading, nth=0):
    lines = read(path).split('\n')
    hits = [k for k, l in enumerate(lines) if l.startswith(heading)]
    i = hits[nth]
    while not lines[i].startswith('|'):
        i += 1
    out = []
    for l in lines[i:]:
        if not l.startswith('|'):
            break
        out.append([c.strip() for c in l.strip().strip('|').split('|')])
    return out[0], out[2:]


def tex(s):
    """Markdown cell -> LaTeX."""
    s = s.replace('**', '')
    s = re.sub(r'`([^`]*)`', lambda m: r'\texttt{%s}' % m.group(1).replace('_', r'\_'), s)
    s = s.replace('%', r'\%').replace('&', r'\&').replace('−', '$-$')
    s = s.replace("TSB-AD's", "TSB-AD's")
    return s


def write(name, body):
    with open(os.path.join(OUT, name + '.tex'), 'w') as f:
        f.write(body)
    print('wrote', name, body.count(r'\\'), 'rows')


def bold_max(values, fmt='%.3f'):
    best = max(v for v in values if v is not None)
    return [('' if v is None else (r'\textbf{%s}' % (fmt % v) if abs(v - best) < 1e-12 else fmt % v)) for v in values]


# ---- per-series VUS-PR of the versions, means per list ----------------------------------------------------
per = {}
for lst, n in LISTS.items():
    for path in glob.glob(os.path.join(ROOT, 'results', 'tsb', 'metrics', lst, '*_s42_semi.csv')):
        m = re.fullmatch(r'([a-z0-9]+)_(trained|e0)_s42_semi', os.path.basename(path)[:-4])
        if not m:
            continue
        d = pd.read_csv(path).drop_duplicates(['file', 'score'])
        for score in ('pred', 'embed'):
            x = pd.to_numeric(d[d.score == score].set_index('file')['VUS-PR'], errors='coerce')
            assert len(x) == n and x.notna().all(), (path, score)
            per[(m.group(1), m.group(2), score, lst)] = x
COLS = [['M-Eva'], ['M-Tuning'], ['U-Eva'], ['U-Tuning'], ['U-Rest'], ['M-Eva', 'M-Tuning'],
        ['U-Eva', 'U-Tuning', 'U-Rest']]


def mean(v, training, score, lists):
    v = CONTROL.get(v, v) if training == 'e0' else v
    return pd.concat([per[(v, training, score, l)] for l in lists]).mean()


# ---- Table: the main TSB-AD comparison --------------------------------------------------------------------
_, win = md_table('results/tsb_window_tables.md', '#### Mean VUS-PR per list and on the two pooled sets')
win = {r[0]: [float(x) for x in r[1:]] for r in win}
_, pyod = md_table('results/tsb_pyod_tables.md', '#### Mean VUS-PR per list')
pyod = {r[0]: r[1:] for r in pyod}
lb = pd.read_csv(os.path.join(ROOT, 'results', 'leaderboard', 'tsb_nine_measures.csv'))


def lbv(version, score):
    out = []
    for c in ('M-Eva', 'M-Tuning', 'U-Eva', 'U-Tuning', 'U-Rest', 'M-all', 'U-all'):
        x = lb[(lb.version == version) & (lb.score == score) & (lb.list == c)]
        out.append(float(x['VUS-PR'].iloc[0]) if len(x) == 1 else None)
    return out


def pyod_row(name, tag):
    """Means per list as stored, and the pooled means computed from the per-series files."""
    vals = [float(cell.split(' ')[0]) if cell else None for cell in pyod[name]]
    series = {}
    for lst, n in LISTS.items():
        d = pd.read_csv(os.path.join(ROOT, 'results', 'tsb', 'metrics', lst, tag + '.csv')).drop_duplicates(['file'])
        x = pd.to_numeric(d.set_index('file')['VUS-PR'], errors='coerce')
        assert len(x) == n and x.notna().all(), (tag, lst)
        assert '%.3f' % x.mean() == '%.3f' % vals[list(LISTS).index(lst)], (tag, lst, x.mean())
        series[lst] = x
    pooled = [pd.concat([series[l] for l in c]).mean() for c in (['M-Eva', 'M-Tuning'], ['U-Eva', 'U-Tuning', 'U-Rest'])]
    return vals + pooled


def fmt_row(label, vals, sep=''):
    cells = ['' if v is None else '%.3f' % v for v in vals]
    return label + ' & ' + ' & '.join(cells) + r' \\' + sep + '\n'


body = r'''\begin{tabular}{@{}lccccc|cc@{}}
\toprule
 & M-Eva & M-Tun. & U-Eva & U-Tun. & U-Rest & M, all & U, all \\
 & (180) & (20) & (350) & (48) & (472) & (200) & (870) \\
\midrule
\multicolumn{8}{@{}l}{\emph{Default recipe (\texttt{lejepa}), five scores}} \\
'''
for label, key in ((r'\texttt{pred} (token), trained', 'A: defaults, trained, `pred`'),
                   (r'\texttt{pred} (token), zero epochs', 'A0: defaults, untrained, `pred`'),
                   (r'\texttt{embed} (token), trained', 'A: defaults, trained, `embed`'),
                   (r'\texttt{window}, trained', 'A: defaults, trained, `window`'),
                   (r'\texttt{window}, zero epochs', 'A0: defaults, untrained, `window`'),
                   (r'\texttt{multiscale}, trained', 'A: defaults, trained, `multiscale`')):
    body += fmt_row(r'\quad ' + label, win[key])
body += r'\multicolumn{8}{@{}l}{\emph{Other recipes, score \texttt{pred}, trained}} \\' + '\n'
for v in ('vicreg', 'lambdajepa', 'lewm', 'straight', 'hepa', 'scjepa'):
    body += fmt_row(r'\quad \texttt{%s}' % v, [mean(v, 'trained', 'pred', c) for c in COLS])
body += r'\multicolumn{8}{@{}l}{\emph{No network: Gaussian on standardised raw inputs}} \\' + '\n'
body += fmt_row(r'\quad raw patches of 10', win['no network: raw patches of 10, Gaussian (Section 7.9)'])
body += fmt_row(r'\quad raw windows of 100', win['no network: raw windows of 100, Gaussian (Section 7.15)'])
body += r'\multicolumn{8}{@{}l}{\emph{PyOD 3.6.9 detectors, class defaults}} \\' + '\n'
for name, version, label in (('`TimeSeriesOD` + `KNN`', 'pyod_TimeSeriesOD-KNN', 'windowed KNN'),
                             ('`TimeSeriesOD` + `AutoEncoder`', 'pyod_TimeSeriesOD-AutoEncoder', 'windowed AutoEncoder'),
                             ('`TimeSeriesOD` + `LOF`', 'pyod_TimeSeriesOD-LOF', 'windowed LOF'),
                             ('`LSTMAD`', 'pyod_LSTMAD', 'LSTM-AD'),
                             ('`AnomalyTransformer`', 'pyod_AnomalyTransformer', 'Anomaly Transformer')):
    body += fmt_row(r'\quad ' + label, pyod_row(name, version))
body += r'''\multicolumn{8}{@{}l}{\emph{Best mean published by TSB-AD (tuned, other protocol)}} \\
\quad CNN / Sub-PCA & 0.313 & & 0.423 & & & & \\
\bottomrule
\end{tabular}
'''
# the published means are those of LEADERBOARD.md
assert 'multivariate CNN 0.313' in read('LEADERBOARD.md') and 'univariate Sub-PCA 0.423' in read('LEADERBOARD.md')
write('tab_main', body)

# ---- Table: small benchmarks, scores and references -------------------------------------------------------
_, sm = md_table('results/ts_window_tables.md', '#### Mean point-wise ROC-AUC, trained / untrained')
LABEL = {'no network: Gaussian on raw patches (5 or 10 timestamps)': 'raw patches (5 or 10 steps)',
         'no network: Gaussian on raw half windows (30 or 50)': 'raw half windows (30 or 50)',
         'no network: Gaussian on raw windows (60 or 100)': 'raw windows (60 or 100)',
         'PyOD `TimeSeriesOD` + `KNN`': 'PyOD windowed KNN',
         'PyOD `TimeSeriesOD` + `AutoEncoder`': 'PyOD windowed AutoEncoder'}
body = r"""\begin{tabular}{@{}lccc@{}}
\toprule
 & synthetic (15) & SKAB (16) & NAB (7) \\
\midrule
\multicolumn{4}{@{}l}{\emph{\texttt{lejepa}, trained\,/\,zero epochs}} \\
"""
refs = False
for r in sm:
    name, score = r[0], r[1]
    if 'two tokens' in name:
        continue
    if name.startswith('`TSJEPAOD`'):
        label = r'\quad ' + tex('`%s`' % score.strip('`'))
    else:
        if not refs:
            body += r'\multicolumn{4}{@{}l}{\emph{No network: Gaussian; PyOD, class defaults}} \\' + '\n'
            refs = True
        label = r'\quad ' + LABEL[name]
    body += label + ' & ' + ' & '.join(c.replace(' / ', '/') for c in r[2:]) + r' \\' + '\n'
body += r"""\bottomrule
\end{tabular}
"""
write('tab_small', body)

# ---- Appendix: every recipe on every TSB-AD list -----------------------------------------------------------
body = r'''\begin{tabular}{@{}llccccccc@{}}
\toprule
recipe & & M-Eva (180) & M-Tun. (20) & U-Eva (350) & U-Tun. (48) & U-Rest (472) & M, all (200) & U, all (870) \\
\midrule
'''
for v, g in ORDER:
    cells = ['%.3f\\,/\\,%.3f' % (mean(v, 'trained', 'pred', c), mean(v, 'e0', 'pred', c)) for c in COLS]
    body += r'\texttt{%s} & %s & ' % (v, g) + ' & '.join(cells) + r' \\' + '\n'
body += r'''\bottomrule
\end{tabular}
'''
write('tab_perlist', body)

# ---- Appendix: every recipe on the small benchmarks -------------------------------------------------------
small = {}
_, t16 = md_table('results/ts_versions_tables.md', '#### All sixteen versions of `TSJEPAOD`')
for r in t16:
    small.setdefault(r[1], {})[(r[0], 'pred')] = r[2]
    small[r[1]][(r[0], 'embed')] = r[3]
for path in ('results/tsb_more_tables.md', 'results/tsb_scjepa_tables.md'):
    _, t = md_table(path, '#### Small benchmarks (protocol of Section 7.8, 5 seeds)')
    for r in t:
        name = r[0].replace(' (default)', '')
        if ' ' in name:
            continue
        new = {('synthetic', 'pred'): r[1], ('synthetic', 'embed'): r[2], ('SKAB', 'pred'): r[4],
               ('SKAB', 'embed'): r[5], ('NAB', 'pred'): r[7], ('NAB', 'embed'): r[8]}
        if name in small:
            for k, val in new.items():
                assert small[name][k] == val, (name, k)
        small[name] = new
H = [(g, s) for g in ('synthetic', 'SKAB', 'NAB') for s in ('pred', 'embed')]
body = r'''\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{2}{c}{synthetic (15)} & \multicolumn{2}{c}{SKAB (16)} & \multicolumn{2}{c}{NAB (7)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}
recipe & & \texttt{pred} & \texttt{embed} & \texttt{pred} & \texttt{embed} & \texttt{pred} & \texttt{embed} \\
\midrule
'''
for v, g in ORDER:
    body += r'\texttt{%s} & %s & ' % (v, g) + ' & '.join(small[v][h].replace(' / ', r'\,/\,') for h in H) + r' \\' + '\n'
body += r'''\bottomrule
\end{tabular}
'''
write('tab_smallall', body)

# ---- Appendix: nine measures, score pred ------------------------------------------------------------------
lbmd = read('LEADERBOARD.md')
for key, head in (('nine_m', '## TSB-AD-M, all 200 series: the default score `pred`'),
                  ('nine_u', '## TSB-AD-U, all 870 series: the default score `pred`')):
    hdr, rows = md_table('LEADERBOARD.md', head)
    body = r'''\begin{tabular}{@{}lrccccccccc@{}}
\toprule
recipe & & VUS-PR & VUS-ROC & AUC-PR & AUC-ROC & Std-F1 & PA-F1 & Event-F1 & R-F1 & Aff-F \\
\midrule
'''
    for r in rows:
        body += tex(r[0]) + ' & ' + ' & '.join(tex(c) for c in r[1:]) + r' \\' + '\n'
    body += r'''\bottomrule
\end{tabular}
'''
    write('tab_' + key, body)

# ---- Appendix: PyOD per list ------------------------------------------------------------------------------
hdr, rows = md_table('results/tsb_pyod_tables.md', '#### Mean VUS-PR per list')
body = r'''\begin{tabular}{@{}lccccc@{}}
\toprule
detector & M-Eva & M-Tuning & U-Eva & U-Tuning & U-Rest \\
\midrule
'''
for r in rows:
    if 'constant training channels' in r[0]:
        continue
    body += tex(r[0].replace(' (Section 7.9)', '')) + ' & ' + ' & '.join(tex(c) for c in r[1:]) + r' \\' + '\n'
body += r'''\bottomrule
\end{tabular}
'''
write('tab_pyod', body)

# ---- Appendix: ADBench ------------------------------------------------------------------------------------
hdr, rows = md_table('results/extended_tables.md', '#### Extended benchmark: 47 ADBench datasets')
body = r'''\begin{tabular}{@{}lcccc@{}}
\toprule
detector [score] & ROC-AUC & AP & mean rank & time (s) \\
\midrule
'''
for r in rows:
    name = r[0].replace('-untrained', ', zero epochs')
    body += tex(name) + ' & ' + ' & '.join([r[1], r[2], r[3], r[6]]) + r' \\' + '\n'
body += r'''\bottomrule
\end{tabular}
'''
write('tab_adbench', body)
