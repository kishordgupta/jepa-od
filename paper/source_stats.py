"""Per-source statistics of the paper's comparisons on TSB-AD (exploratory, added in revision).

TSB-AD's 1,070 series come from 31 sources (the second field of a file name: YAHOO, UCR, SVDB, ...), and series of one
source are not independent. For every comparison this script reports, on all 200 multivariate and all 870 univariate
series:

* the mean difference of VUS-PR over series with a 95% bootstrap interval over series (the paper's earlier interval);
* the same mean with a 95% interval of a two-stage bootstrap that resamples sources, then series within each source;
* the source-balanced difference (mean over sources of the per-source mean difference), the number of sources where
  it is positive and negative, and a two-sided Wilcoxon signed-rank test over sources.

Run from the repository root:  python paper/source_stats.py
Writes paper/tables/tab_cluster.tex, paper/tables/tab_sources_{M,U}.tex and paper/figures/source_stats.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LISTS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
N = {'M': 200, 'U': 870}
B = 10000

# configuration -> (results folder, file tag, score)
CONF = {
    'pred': ('tsb', 'lejepa_trained_s42_semi', 'pred'),
    'pred0': ('tsb', 'lejepa_e0_s42_semi', 'pred'),
    'embed': ('tsb', 'lejepa_trained_s42_semi', 'embed'),
    'window': ('tsb', 'lejepa_trained_s42_semi_win', 'window'),
    'window0': ('tsb', 'lejepa_e0_s42_semi_win', 'window'),
    'rawpatch': ('tsb', 'rawpatch_s42_semi', 'embed'),
    'rawwindow': ('tsb', 'nonet_L100', 'mah_mean'),
    'knn': ('tsb', 'pyod_TimeSeriesOD-KNN', 'score'),
    'ae': ('tsb', 'pyod_TimeSeriesOD-AutoEncoder', 'score'),
    'lstmad': ('tsb', 'pyod_LSTMAD', 'score'),
    'vicreg': ('tsb', 'vicreg_trained_s42_semi', 'pred'),
    'lambdajepa': ('tsb', 'lambdajepa_trained_s42_semi', 'pred'),
    'lewm': ('tsb', 'lewm_trained_s42_semi', 'pred'),
    'lewm0': ('tsb', 'lewm_e0_s42_semi', 'pred'),
    'straight': ('tsb', 'straight_trained_s42_semi', 'pred'),
    'hepa': ('tsb', 'hepa_trained_s42_semi', 'pred'),
    'ijepa': ('tsb', 'ijepa_trained_s42_semi', 'pred'),
}
# the revision's runs (benchmarks/bench_tsb_wm.py), when their measures are there
WM = {
    'lejepa-frozen': ('lejepa-frozen_trained_s42_semi', 'pred'),
    'lejepa-shuffle': ('lejepa-shuffle_trained_s42_semi_win', 'pred'),
    'lejepa-obs': ('lejepa-obs_trained_s42_semi_win', 'pred'),
    'lejepa-fc': ('lejepa-fc_trained_s42_semi_win', 'pred'),
    'lejepa-fc0': ('lejepa-fc_e0_s42_semi_win', 'pred'),
    'lewm-frozen': ('lewm-frozen_trained_s42_semi_roll', 'pred'),
    'lewm-shuffle': ('lewm-shuffle_trained_s42_semi_win_roll', 'pred'),
    'lewm-obs': ('lewm-obs_trained_s42_semi_win_roll', 'pred'),
    'lewm-roll': ('lewm_trained_s42_semi_win_roll', 'rollmean'),
    'lewm-tflate': ('lewm_trained_s42_semi_win_roll', 'tflate'),
}
for key, (tag, score) in WM.items():
    CONF[key] = ('tsb_wm', tag, score)

# (label, a, b): the difference a - b
COMPARISONS = [
    ('training, default surprise', 'pred', 'pred0'),
    ('training, \\rc{lewm} surprise', 'lewm', 'lewm0'),
    ('frozen random encoder, \\rc{lejepa}', 'lejepa-frozen', 'pred0'),
    ('frozen random encoder, \\rc{lewm}', 'lewm-frozen', 'lewm0'),
    ('trained vs.\\ frozen encoder, \\rc{lejepa}', 'pred', 'lejepa-frozen'),
    ('trained vs.\\ frozen encoder, \\rc{lewm}', 'lewm', 'lewm-frozen'),
    ('true vs.\\ shuffled order, \\rc{lejepa}', 'pred', 'lejepa-shuffle'),
    ('true vs.\\ shuffled order, \\rc{lewm}', 'lewm', 'lewm-shuffle'),
    ('latent vs.\\ observation target, \\rc{lejepa}', 'pred', 'lejepa-obs'),
    ('latent vs.\\ observation target, \\rc{lewm}', 'lewm', 'lewm-obs'),
    ('next state vs.\\ in-painting (same network)', 'lejepa-fc', 'pred'),
    ('rollout vs.\\ teacher forcing, \\rc{lewm}', 'lewm-roll', 'lewm-tflate'),
    ('embedding score vs.\\ raw patches', 'embed', 'rawpatch'),
    ('\\score{window} vs.\\ \\score{pred}', 'window', 'pred'),
    ('\\score{window} vs.\\ raw windows', 'window', 'rawwindow'),
    ('\\score{window} vs.\\ windowed KNN', 'window', 'knn'),
    ('default surprise vs.\\ windowed KNN', 'pred', 'knn'),
    ('\\rc{vicreg} vs.\\ default', 'vicreg', 'pred'),
    ('\\rc{lambdajepa} vs.\\ default', 'lambdajepa', 'pred'),
    ('\\rc{lewm} vs.\\ default', 'lewm', 'pred'),
    ('\\rc{straight} vs.\\ \\rc{lewm}', 'straight', 'lewm'),
    ('\\rc{hepa} vs.\\ default', 'hepa', 'pred'),
]


def source(f):
    return f.split('_')[1]


def load(key, suite):
    folder, tag, score = CONF[key]
    parts = []
    for lst in LISTS[suite]:
        path = os.path.join(ROOT, 'results', folder, 'metrics', lst, tag + '.csv')
        if not os.path.exists(path):
            return None
        d = pd.read_csv(path)
        if 'score' in d.columns and score != 'score':
            d = d[d.score == score]
        d = d.drop_duplicates('file')
        parts.append(pd.to_numeric(d.set_index('file')['VUS-PR'], errors='coerce'))
    x = pd.concat(parts)
    if len(x) != N[suite] or x.isna().any():
        return None
    return x


def boot_series(diff, rng):
    idx = rng.integers(0, len(diff), (B, len(diff)))
    m = diff[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def boot_cluster(groups, rng):
    """Two-stage bootstrap: sources with replacement, then series within each sampled source."""
    S = len(groups)
    sizes = np.array([len(g) for g in groups])
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, S, S)
        tot = 0.0
        n = 0
        for s in pick:
            g = groups[s]
            tot += g[rng.integers(0, len(g), len(g))].sum()
            n += len(g)
        out[b] = tot / n
    return np.percentile(out, [2.5, 97.5])


def compare(a, b, suite, rng):
    xa, xb = load(a, suite), load(b, suite)
    if xa is None or xb is None:
        return None
    diff = (xa - xb.reindex(xa.index))
    src = diff.index.map(source)
    groups = [diff[src == s].to_numpy() for s in sorted(set(src))]
    per_source = np.array([g.mean() for g in groups])
    nz = per_source[per_source != 0]
    return dict(suite=suite, a=a, b=b, mean=diff.mean(), ci_series=[float(c) for c in boot_series(diff.to_numpy(), rng)],
                ci_source=[float(c) for c in boot_cluster(groups, rng)], balanced=per_source.mean(), n_sources=len(groups),
                ahead=int((per_source > 0).sum()), behind=int((per_source < 0).sum()),
                p_source=wilcoxon(nz).pvalue if len(nz) >= 5 else np.nan,
                ahead_series=int((diff > 0).sum()), behind_series=int((diff < 0).sum()))


def fmt_ci(ci):
    return '[%+.3f, %+.3f]' % tuple(ci)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for label, a, b in COMPARISONS:
        for suite in ('M', 'U'):
            r = compare(a, b, suite, rng)
            if r is not None:
                r['label'] = label
                rows.append(r)
                print('%-45s %s %+.3f series %s source %s balanced %+.3f sources +%d/-%d of %d p=%.3g' % (
                    label.replace('\\', ''), suite, r['mean'], fmt_ci(r['ci_series']), fmt_ci(r['ci_source']),
                    r['balanced'], r['ahead'], r['behind'], r['n_sources'], r['p_source']))
    df = pd.DataFrame([{k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows])
    df.to_csv(os.path.join(ROOT, 'paper', 'figures', 'source_stats.csv'), index=False)

    body = r'''\begin{tabular}{@{}llrccrc@{}}
\toprule
comparison ($a-b$) & set & mean & 95\% CI, series & 95\% CI, sources & sources $+/-$ & $p$, sources \\
\midrule
'''
    for r in rows:
        excl = (r['ci_source'][0] > 0) or (r['ci_source'][1] < 0)
        ci_src = fmt_ci(r['ci_source'])
        body += '%s & %s & %+.3f & %s & %s & %d/%d & %s \\\\\n' % (
            r['label'], r['suite'], r['mean'], fmt_ci(r['ci_series']),
            r'\textbf{%s}' % ci_src if excl else ci_src, r['ahead'], r['behind'],
            '%.3f' % r['p_source'] if r['p_source'] >= 0.001 else r'$<$0.001')
    body += r'''\bottomrule
\end{tabular}
'''
    with open(os.path.join(ROOT, 'paper', 'tables', 'tab_cluster.tex'), 'w') as f:
        f.write(body)

    # per-source means of the main configurations
    show = [('pred', r'\score{pred}'), ('pred0', r'\score{pred}, 0 ep.'), ('lewm', r'\rc{lewm}'),
            ('window', r'\score{window}'), ('rawpatch', 'raw p.'), ('rawwindow', 'raw w.'), ('knn', 'KNN')]
    for extra, lab in (('lewm-roll', 'rollout'), ('lejepa-fc', 'forecast')):
        if load(extra, 'M') is not None:
            show.insert(3, (extra, lab))
    for suite in ('M', 'U'):
        cols = {k: load(k, suite) for k, _ in show}
        idx = cols['pred'].index
        src = pd.Series(idx.map(source), index=idx)
        table = pd.DataFrame({k: v.reindex(idx) for k, v in cols.items()}).groupby(src).mean()
        counts = src.value_counts()
        table = table.loc[counts.index]
        body = '\\begin{tabular}{@{}lr' + 'c' * len(show) + '@{}}\n\\toprule\nsource & $n$ & ' + \
            ' & '.join(lab for _, lab in show) + ' \\\\\n\\midrule\n'
        for s, row in table.iterrows():
            vals = row.to_numpy()
            best = np.nanmax(vals)
            cells = [(r'\textbf{%.3f}' % v) if abs(v - best) < 1e-12 else '%.3f' % v for v in vals]
            body += '%s & %d & %s \\\\\n' % (s, counts[s], ' & '.join(cells))
        allrow = [cols[k].mean() for k, _ in show]
        body += '\\midrule\nall & %d & %s \\\\\n\\bottomrule\n\\end{tabular}\n' % (
            len(idx), ' & '.join('%.3f' % v for v in allrow))
        with open(os.path.join(ROOT, 'paper', 'tables', 'tab_sources_%s.tex' % suite), 'w') as f:
            f.write(body)
    print('wrote tab_cluster.tex, tab_sources_M.tex, tab_sources_U.tex, source_stats.csv')


if __name__ == '__main__':
    main()
