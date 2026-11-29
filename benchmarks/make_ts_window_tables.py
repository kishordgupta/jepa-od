"""Tables for the scores of whole windows on the small benchmarks (REPORT.md section 7.17).

The plan is results/ts_window_plan.md, committed with this script before the runs: three candidates (`window` and
`multiscale` of the default network, `embed` with two tokens a window) against the default score `pred`, against
PyOD's TimeSeriesOD with KNN and with AutoEncoder, against their untrained runs and, for `window`, against the
Gaussian on raw windows. 26 tests on the point-wise ROC-AUC of the synthetic series and of SKAB, paired by series,
Holm over the 26; the same comparisons on the seven NAB series without a test. Reads results/ts_window/*.csv and
the stored runs of sections 7.2 and 7.6. Writes results/ts_window_tables.md and results/ts_window_tests.csv and
refreshes REPORT.md between the TSWIN markers.

The three tables after the run times were added once the results had been read; they are marked "not in the plan"
(the last one, NAB per series, is descriptive).
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results')
W = os.path.join(R, 'ts_window')
GROUPS = ['synthetic', 'SKAB', 'NAB']
TESTED = ['synthetic', 'SKAB']            # seven NAB series cannot pass a correction: no test there
RUNS = {'A': 'default_trained', 'A0': 'default_untrained', 'B': 'tokens2_trained', 'B0': 'tokens2_untrained'}
SCORES = ('pred', 'embed', 'combined', 'window', 'multiscale')
REF = {'raw-patch': 'no network: Gaussian on raw patches (5 or 10 timestamps)',
       'raw-half': 'no network: Gaussian on raw half windows (30 or 50)',
       'raw-window': 'no network: Gaussian on raw windows (60 or 100)',
       'TSOD-KNN': 'PyOD `TimeSeriesOD` + `KNN`', 'TSOD-AutoEncoder': 'PyOD `TimeSeriesOD` + `AutoEncoder`'}
CANDIDATES = {'W': ('`window`', 'A', 'window', 'A0'), 'MS': ('`multiscale`', 'A', 'multiscale', 'A0'),
              'P2': ('`embed`, two tokens a window', 'B', 'embed', 'B0')}
DEFAULT = ('A', 'pred')
FAMILY = {'a': 'the default score `pred`', 'b': 'PyOD `TimeSeriesOD` + `KNN`',
          'c': 'PyOD `TimeSeriesOD` + `AutoEncoder`', 'd': 'the same score, untrained',
          'e': 'the Gaussian on raw windows, no network'}
# what the plan expects: the sign of the mean difference A - B, or 'ns' = not separated by the test
EXPECTED = {('a', 'W', 'synthetic'): '-', ('a', 'MS', 'synthetic'): '-', ('a', 'P2', 'synthetic'): '-',
            ('a', 'W', 'SKAB'): '+',
            ('a', 'W', 'NAB'): '+', ('a', 'MS', 'NAB'): '+', ('a', 'P2', 'NAB'): '+',
            ('b', 'W', 'synthetic'): '+', ('b', 'MS', 'synthetic'): '+',
            ('b', 'W', 'SKAB'): '-', ('b', 'MS', 'SKAB'): '-', ('b', 'P2', 'SKAB'): '-',
            ('c', 'W', 'synthetic'): '+', ('c', 'MS', 'synthetic'): '+',
            ('c', 'W', 'SKAB'): '+', ('c', 'MS', 'SKAB'): '+', ('c', 'P2', 'SKAB'): '+',
            ('c', 'W', 'NAB'): '-', ('c', 'MS', 'NAB'): '-', ('c', 'P2', 'NAB'): '-',
            ('e', 'W', 'synthetic'): 'ns', ('e', 'W', 'SKAB'): 'ns'}
EXPECT_TEXT = {'+': 'A higher', '-': 'A lower', 'ns': 'not separated', '': 'not known'}


def read(path, source, strip='TSJEPAOD-block'):
    d = pd.read_csv(path)
    d['source'] = source
    d['group'] = d.dataset.str.split('-').str[0]
    # a series is one evaluation unit: synthetic series differ by seed, real ones are averaged over the seeds
    d['series'] = np.where(d.group == 'synthetic', d.dataset + '-s' + d.seed.astype(str), d.dataset)
    d['name'] = d.model.str.extract(r'\[(\w+)\]$')[0].where(d.model.str.startswith('TSJEPAOD'), d.model)
    d['masking'] = np.where(d.model.str.startswith('TSJEPAOD'), d.model.str.extract(r'-(\w+)\[')[0], '')
    return d[(d.masking == '') | (d.masking == 'block')]


missing = [f'results/ts_window/{f}.csv' for f in list(RUNS.values()) + ['ref']
           if not os.path.exists(os.path.join(W, f + '.csv'))]
if missing:
    sys.exit('missing result files: ' + ', '.join(missing))
frames = [read(os.path.join(W, f + '.csv'), k) for k, f in RUNS.items()]
frames.append(read(os.path.join(W, 'ref.csv'), 'ref'))
frames.append(read(os.path.join(R, 'ts_control_trained.csv'), 'stored'))
frames.append(read(os.path.join(R, 'ts_control_untrained.csv'), 'stored0'))
frames.append(read(os.path.join(R, 'ts_results.csv'), 'stored_pyod'))
raw = pd.concat(frames, ignore_index=True)
for col in ('time_score',):
    if col not in raw:
        raw[col] = np.nan
g = raw.groupby(['source', 'name', 'group', 'series'])[['auc', 'ap', 'time', 'time_score']].mean().reset_index()
n_seed = raw[raw.source == 'A'].seed.nunique()


def ser(source, name, group, col='auc'):
    x = g[(g.source == source) & (g.name == name) & (g.group == group)]
    return x.set_index('series')[col].sort_index()


def mean(source, name, group, col='auc'):
    x = ser(source, name, group, col)
    return f'{x.mean():.3f}' if len(x) else ''


def compare(a, b):
    ok = a.index.intersection(b.index)
    d = a.loc[ok] - b.loc[ok]
    lo, hi = boot_ci(d.values) if len(ok) else (np.nan, np.nan)
    return {'series': len(ok), 'ROC-AUC A / B': f'{a.loc[ok].mean():.3f} / {b.loc[ok].mean():.3f}',
            'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
            'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}', 'diff_': d.mean(), 'p_raw': signed_rank(d)}


out = []
counts = {grp: len(ser('A', 'pred', grp)) for grp in GROUPS}
complete = all(len(ser(k, sc, grp)) == counts[grp] for k in RUNS for sc in SCORES for grp in GROUPS) and \
    all(len(ser('ref', m, grp)) == counts[grp] for m in REF for grp in GROUPS)
out.append(f'Coverage: {n_seed} seeds; series per group: ' + ', '.join(f'{grp} {n}' for grp, n in counts.items())
           + ('; every run has every series.' if complete else '; SOME RUNS ARE INCOMPLETE.'))

# table 1 and 2: means per group, ROC-AUC and AP
RUN_TEXT = {'A': 'default patch (12 or 10 tokens a window)', 'B': 'two tokens a window'}
for col, title in (('auc', 'ROC-AUC'), ('ap', 'average precision')):
    rows = []
    for k in ('A', 'B'):
        for sc in SCORES:
            rows.append({'detector': f'`TSJEPAOD`, {RUN_TEXT[k]}', 'score': f'`{sc}`',
                         **{f'{grp} ({counts[grp]})': mean(k, sc, grp, col) + ' / ' + mean(k + '0', sc, grp, col)
                            for grp in GROUPS}})
    for m, text in REF.items():
        rows.append({'detector': text, 'score': '', **{f'{grp} ({counts[grp]})': mean('ref', m, grp, col)
                                                         for grp in GROUPS}})
    out.append(f'#### Mean point-wise {title}, trained / untrained, {n_seed} seeds (the default detector is the '
               f'first row; the references have no untrained run)\n\n' + md(pd.DataFrame(rows).set_index('detector')))

# table 3: the synthetic series by kind of anomaly
rows = []
kinds = sorted(raw[(raw.source == 'A') & (raw.group == 'synthetic')].dataset.unique())
picks = [('A', sc, f'`{sc}`') for sc in SCORES] + [('B', 'embed', '`embed`, two tokens a window')] + \
        [('ref', m, text) for m, text in REF.items()]
for source, name, text in picks:
    x = ser(source, name, 'synthetic')
    rows.append({'score': text, **{k.replace('synthetic-', ''): f'{x[x.index.str.startswith(k + "-s")].mean():.3f}'
                                   for k in kinds}})
out.append('#### Synthetic series by kind of anomaly: mean ROC-AUC of the trained detector, five series of each '
           'kind (not in the tests)\n\n' + md(pd.DataFrame(rows).set_index('score')))


# table 4: the planned tests; table 5: the same comparisons on NAB, no test
def comparisons(group):
    rows = []
    for fam in FAMILY:
        for c, (text, run, score, run0) in CANDIDATES.items():
            if fam == 'e' and c != 'W':
                continue
            a = ser(run, score, group)
            b = {'a': ser(*DEFAULT, group), 'b': ser('ref', 'TSOD-KNN', group),
                 'c': ser('ref', 'TSOD-AutoEncoder', group), 'd': ser(run0, score, group),
                 'e': ser('ref', 'raw-window', group)}[fam]
            rows.append({'family': fam, 'cand': c, 'A': text, 'B': FAMILY[fam], 'group': group, **compare(a, b)})
    return rows


def reading(row):
    if not row['holm_'] < 0.05:
        return 'not separated'
    if row['family'] == 'd':
        return 'training helps' if row['diff_'] > 0 else 'training hurts'
    return 'ahead' if row['diff_'] > 0 else 'behind'


def held(row, tested):
    e = EXPECTED.get((row['family'], row['cand'], row['group']), '')
    if e == '':
        return ''
    if e == 'ns':
        return ('yes' if row['reading'] == 'not separated' else 'no') if tested else ''
    return 'yes' if (row['diff_'] > 0) == (e == '+') and row['diff_'] != 0 else 'no'


t4 = pd.DataFrame([r for grp in TESTED for r in comparisons(grp)])
t4['holm_'] = holm(t4['p_raw'].values)
t4['p'], t4['p (Holm)'] = t4['p_raw'].map(fmt_p), t4['holm_'].map(fmt_p)
t4['reading'] = t4.apply(reading, axis=1)
t4['expected'] = [EXPECT_TEXT[EXPECTED.get((r.family, r.cand, r.group), '')] for r in t4.itertuples()]
t4['held'] = [held(r, True) for _, r in t4.iterrows()]
t5 = pd.DataFrame(comparisons('NAB'))
t5['p (uncorrected)'] = t5['p_raw'].map(fmt_p)
t5['expected'] = [EXPECT_TEXT[EXPECTED.get((r.family, r.cand, r.group), '')] for r in t5.itertuples()]
t5['held'] = [held(r, False) for _, r in t5.iterrows()]
show = lambda t: t.drop(columns=[c for c in ('cand', 'diff_', 'p_raw', 'holm_') if c in t.columns])
p4 = show(t4); p4.index = range(1, len(p4) + 1); p4.index.name = ''
out.append(f'#### The {len(t4)} tests of the plan: ROC-AUC, paired by series (two-sided Wilcoxon signed-rank, Holm '
           f'over the {len(t4)}; CI: bootstrap over series)\n\n' + md(p4))
p5 = show(t5); p5.index = range(1, len(p5) + 1); p5.index.name = ''
out.append('#### The same comparisons on the seven NAB series (no test: with seven series the smallest possible '
           'two-sided p is 0.016, which no correction over several comparisons lets through)\n\n' + md(p5))
t4.assign(tested=True).pipe(show).to_csv(os.path.join(R, 'ts_window_tests.csv'), index=False)

# expectations
both = pd.concat([t4, t5])
stated = both[both.held != '']
out.append(f'Expectations written in the plan: {len(stated)}; held: {int((stated.held == "yes").sum())}; '
           'not held: ' + ('; '.join(f'{r.A} against {r.B} on {r.group} (expected: {r.expected})'
                                     for r in stated[stated.held == 'no'].itertuples()) or 'none') + '.')

# the reading the plan fixed for the default score
rows = []
for c in ('W', 'MS'):
    r = {grp: t4[(t4.family == 'a') & (t4.cand == c) & (t4.group == grp)].iloc[0] for grp in TESTED}
    nab = t5[(t5.family == 'a') & (t5.cand == c)].iloc[0]
    reads = [r[grp]['reading'] for grp in TESTED]
    if 'behind' in reads:
        verdict = 'speaks against'
    elif 'ahead' in reads and nab['diff_'] >= 0:
        verdict = 'speaks for'
    else:
        verdict = 'undecided'
    rows.append({'candidate': CANDIDATES[c][0], **{f'{grp}: against `pred`': f"{r[grp]['diff_']:+.3f}, {r[grp]['reading']}"
                                                   for grp in TESTED},
                 'NAB: mean difference': f"{nab['diff_']:+.3f}", 'for the default': verdict})
out.append('#### The reading fixed in the plan: does this run speak for making a candidate the default score?\n\n'
           + md(pd.DataFrame(rows).set_index('candidate')))

# multiscale against its two parts
rows = []
for grp in GROUPS:
    ms = ser('A', 'multiscale', grp)
    for other in ('window', 'embed'):
        c = compare(ms, ser('A', other, grp))
        rows.append({'group': grp, 'against': f'`{other}`', 'series': c['series'],
                     'ROC-AUC `multiscale` / other': c['ROC-AUC A / B'], 'difference [95 % CI]': c['A − B [95 % CI]'],
                     'better / worse': c['A / B better']})
out.append('#### `multiscale` against its two parts, trained (not in the tests)\n\n'
           + md(pd.DataFrame(rows).set_index('group')))

# checks against the stored runs
rows = []
for k, stored in (('A', 'stored'), ('A0', 'stored0')):
    for sc in ('pred', 'embed', 'combined'):
        a = raw[(raw.source == k) & (raw.name == sc)].set_index(['dataset', 'seed'])[['auc', 'ap']]
        b = raw[(raw.source == stored) & (raw.name == sc)].set_index(['dataset', 'seed'])[['auc', 'ap']]
        ok = a.index.intersection(b.index)
        d = (a.loc[ok] - b.loc[ok]).abs()
        rows.append({'check': f'`{sc}` of run {k} against the stored run of Section 7.6', 'pairs': len(ok),
                     'largest difference in ROC-AUC': f'{d.auc.max():.2g}', 'in AP': f'{d.ap.max():.2g}'})
a = raw[(raw.source == 'ref') & (raw.name == 'TSOD-KNN')].set_index(['dataset', 'seed'])[['auc', 'ap']]
b = raw[(raw.source == 'stored_pyod') & (raw.name == 'TSOD-KNN')].set_index(['dataset', 'seed'])[['auc', 'ap']]
ok = a.index.intersection(b.index)
d = (a.loc[ok] - b.loc[ok]).abs()
rows.append({'check': 'PyOD `KNN` against the stored run of Section 7.2', 'pairs': len(ok),
             'largest difference in ROC-AUC': f'{d.auc.max():.2g}', 'in AP': f'{d.ap.max():.2g}'})
out.append('#### Checks (a pair is one series and one seed)\n\n' + md(pd.DataFrame(rows).set_index('check')))

# run time
rows = []
for grp in GROUPS:
    row = {'group': grp, 'fit, default detector, stored (s)': f"{ser('stored', 'pred', grp, 'time').mean():.1f}",
           'fit with the windows calibrated (s)': f"{ser('A', 'pred', grp, 'time').mean():.1f}",
           'fit, two tokens (s)': f"{ser('B', 'pred', grp, 'time').mean():.1f}"}
    for sc in ('pred', 'embed', 'window', 'multiscale'):
        row[f'scoring `{sc}` (s)'] = f"{ser('A', sc, grp, 'time_score').mean():.2f}"
    rows.append(row)
out.append('#### Time per fit and per scored series, trained runs, two threads (the stored fits ran on another day, '
           'with other jobs beside them)\n\n' + md(pd.DataFrame(rows).set_index('group')))

# ---- added after the results were read: not in the plan, no correction ----
rows = []
for grp in GROUPS:
    for col, title in (('auc', 'ROC-AUC'), ('ap', 'AP')):
        for c, (ctext, run, score, run0) in CANDIDATES.items():
            a, b = ser(run, score, grp, col), ser(*DEFAULT, grp, col)
            d = a - b
            rows.append({'group': grp, 'measure': title, 'A': ctext, 'A / `pred`': f'{a.mean():.3f} / {b.mean():.3f}',
                         'difference': f'{d.mean():+.3f}', 'better / worse': f'{int((d > 0).sum())} / {int((d < 0).sum())}',
                         'p (uncorrected)': fmt_p(signed_rank(d))})
out.append('#### Not in the plan: the candidates against `pred` in both measures (the ROC-AUC rows repeat the '
           'comparisons above; average precision was not tested)\n\n' + md(pd.DataFrame(rows).set_index('group')))

rows = []
for grp in GROUPS:
    for score in ('pred', 'embed', 'window', 'multiscale'):
        for col, title in (('auc', 'ROC-AUC'), ('ap', 'AP')):
            a, b = ser('ref', 'raw-patch', grp, col), ser('A', score, grp, col)
            d = a - b
            rows.append({'group': grp, 'score of the trained network': f'`{score}`', 'measure': title,
                         'raw patches / network': f'{a.mean():.3f} / {b.mean():.3f}', 'difference': f'{d.mean():+.3f}',
                         'better / worse': f'{int((d > 0).sum())} / {int((d < 0).sum())}',
                         'p (uncorrected)': fmt_p(signed_rank(d))})
out.append('#### Not in the plan: the Gaussian on raw patches (5 or 10 timestamps, no network) against the scores of '
           'the trained default network\n\n' + md(pd.DataFrame(rows).set_index('group')))

cols = [('A', 'pred', '`pred`'), ('A', 'embed', '`embed`'), ('A', 'window', '`window`'),
        ('A', 'multiscale', '`multiscale`'), ('B', 'embed', '`embed`, two tokens'),
        ('ref', 'raw-patch', 'raw patches'), ('ref', 'raw-window', 'raw windows'), ('ref', 'TSOD-KNN', 'PyOD `KNN`'),
        ('ref', 'TSOD-AutoEncoder', 'PyOD `AutoEncoder`')]
nab = pd.DataFrame({text: ser(source, name, 'NAB') for source, name, text in cols})
nab.index = nab.index.str.replace('NAB-', '')
nab.loc['mean'] = nab.mean()
nab = nab.map(lambda x: f'{x:.3f}')
nab.index.name = 'series'
out.append(f'#### NAB per series: ROC-AUC, mean of {n_seed} seeds (trained)\n\n' + md(nab))

text = '\n\n'.join(out) + '\n'
open(os.path.join(R, 'ts_window_tables.md'), 'w').write(text)
print(text)

narr = os.path.join(R, 'ts_window_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- TSWIN:BEGIN -->', '<!-- TSWIN:END -->'
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section 7.17 refreshed')
