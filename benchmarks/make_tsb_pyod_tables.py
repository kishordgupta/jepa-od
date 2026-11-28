"""Tables for PyOD's own time-series detectors on TSB-AD (REPORT.md section 7.14).

The plan is results/tsb_pyod_plan.md, written before the runs: every detector of benchmarks/bench_tsb_pyod.py at its
class defaults against the default JEPA detector (`lejepa`, trained, score `pred`), paired by series, on the 200
multivariate and the 870 univariate series of TSB-AD (28 tests on VUS-PR, Holm over the 28). Reads
results/tsb/metrics/<list>/pyod_<detector>.csv (benchmarks/eval_tsb.py) and results/tsb/runs/<list>/pyod_<detector>.csv
(the run logs), and TSB-AD's published per-series table. Writes results/tsb_pyod_tables.md and results/tsb_pyod_tests.csv
and refreshes REPORT.md between the PYOD markers.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
PUB = os.path.join(ROOT, 'data', 'tsb_published')
WRAPPED = ('IForest', 'KNN', 'PCA', 'AutoEncoder', 'LOF', 'HBOS', 'ECOD', 'COPOD')
DETECTORS = ['TimeSeriesOD-' + n for n in WRAPPED] + ['LSTMAD', 'AnomalyTransformer', 'MatrixProfile',
                                                      'SpectralResidual', 'KShape', 'SAND']
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
SETS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
NAMES = {'M': 'multivariate', 'U': 'univariate'}
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
DEFAULT = ('lejepa_trained_s42_semi', 'pred')
# the same algorithm in TSB-AD's published tables (its own implementation, tuned on its tuning lists)
PUBLISHED = {'M': {'TimeSeriesOD-IForest': 'IForest', 'TimeSeriesOD-KNN': 'KNN', 'TimeSeriesOD-PCA': 'PCA',
                   'TimeSeriesOD-AutoEncoder': 'AutoEncoder', 'TimeSeriesOD-LOF': 'LOF', 'TimeSeriesOD-HBOS': 'HBOS',
                   'TimeSeriesOD-COPOD': 'COPOD', 'LSTMAD': 'LSTMAD', 'AnomalyTransformer': 'AnomalyTransformer'},
             'U': {'TimeSeriesOD-IForest': 'Sub-IForest', 'TimeSeriesOD-KNN': 'Sub-KNN', 'TimeSeriesOD-PCA': 'Sub-PCA',
                   'TimeSeriesOD-AutoEncoder': 'AutoEncoder', 'TimeSeriesOD-LOF': 'Sub-LOF',
                   'TimeSeriesOD-HBOS': 'Sub-HBOS', 'LSTMAD': 'LSTMAD', 'AnomalyTransformer': 'AnomalyTransformer',
                   'MatrixProfile': 'MatrixProfile', 'SpectralResidual': 'SR', 'KShape': 'KShapeAD', 'SAND': 'SAND'}}
cache = {}


def show(detector):
    return f'`TimeSeriesOD` + `{detector.split("-")[1]}`' if '-' in detector else f'`{detector}`'


def table(lst, tag, kind='metrics'):
    if (lst, tag, kind) not in cache:
        path = os.path.join(R, kind, lst, tag + '.csv')
        cache[lst, tag, kind] = pd.read_csv(path).drop_duplicates(
            'file' if kind == 'runs' else ['file', 'score'], keep='last') if os.path.exists(path) else None
    return cache[lst, tag, kind]


def values(lists, tag, score='score', col='VUS-PR', kind='metrics'):
    """Per-series values of a run over some lists; series without a score are missing from the index."""
    parts = []
    for lst in lists:
        d = table(lst, tag, kind)
        if d is not None:
            parts.append(d[d.score == score].set_index('file')[col].astype(float))
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def jepa(lists, tag=DEFAULT[0], score=DEFAULT[1], col='VUS-PR', kind='metrics'):
    return values(lists, tag, score, col, kind)


def logs(lists, detector):
    parts = [table(lst, 'pyod_' + detector, 'runs') for lst in lists]
    parts = [p for p in parts if p is not None]
    return pd.concat(parts) if parts else pd.DataFrame(columns=['file', 'fit_s', 'score_s', 'rss_gb', 'error'])


size = {s: sum(LISTS[lst] for lst in lists) for s, lists in SETS.items()}
out = []

# 1. what ran
rows = []
for det in DETECTORS:
    row = {'detector': show(det)}
    for s, lists in SETS.items():
        log, done = logs(lists, det), values(lists, 'pyod_' + det)
        err = log.error.astype(object).fillna('').astype(str)
        limit = int(err.str.contains('time limit').sum())
        other = int((err != '').sum()) - limit
        m = pd.concat([table(lst, 'pyod_' + det) for lst in lists if table(lst, 'pyod_' + det) is not None]) \
            if len(done) else pd.DataFrame(columns=['constant', 'nonfinite'])
        flat = int((pd.to_numeric(m.constant, errors='coerce') == 1).sum())
        bad = int((pd.to_numeric(m.nonfinite, errors='coerce') > 0).sum())
        sec = (log.fit_s + log.score_s).dropna()
        row[f'{s}: scored'] = f'{len(done)} of {size[s]}'
        row[f'{s}: time limit / other error'] = f'{limit} / {other}'
        row[f'{s}: non-finite / constant score'] = f'{bad} / {flat}'
        row[f'{s}: seconds, median / max'] = f'{sec.median():.0f} / {sec.max():.0f}' if len(sec) else ''
        row[f'{s}: memory, max (GB)'] = f'{log.rss_gb.max():.0f}' if len(sec) else ''
    rows.append(row)
out.append('#### What ran. Scored: series with a score vector. Time limit: runs stopped at the limit of the plan. '
           'Non-finite: series whose score vector has NaN or infinite values; constant: series whose score is the '
           'same at every timestamp after those are replaced (it then ranks nothing). Seconds: fitting plus scoring '
           'one series, completed runs.\n\n' + md(pd.DataFrame(rows).set_index('detector')))

# 2. the 28 tests
rows = []
for s, lists in SETS.items():
    ours = jepa(lists)
    for det in DETECTORS:
        theirs = values(lists, 'pyod_' + det)
        row = {'set': f'{NAMES[s]} ({size[s]})', 'PyOD detector (B)': show(det), 'series': len(theirs),
               '_p': np.nan, '_d': np.nan, '_share': len(theirs) / size[s], 'detector': det, 'suite': s}
        if len(theirs) >= 10:
            a = ours.reindex(theirs.index)
            d = a - theirs
            lo, hi = boot_ci(d.values)
            row.update({'VUS-PR A / B': f'{a.mean():.3f} / {theirs.mean():.3f}',
                        'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                        'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}', '_p': signed_rank(d),
                        '_d': d.mean(), 'mean_a': a.mean(), 'mean_b': theirs.mean()})
        rows.append(row)
t = pd.DataFrame(rows)
t['p'] = t['_p'].map(fmt_p)
adj = holm(t['_p'].values)
t['p (Holm)'] = [fmt_p(p) for p in adj]
t['reading'] = ['no scores' if np.isnan(p) else ('JEPA ahead' if d > 0 else 'JEPA behind') if p < 0.05
                else 'not separated' for p, d in zip(adj, t['_d'])]
t.loc[t['_share'] < 0.5, 'reading'] = [r + ' (under half of the series: not read)' if r != 'no scores' else r
                                       for r in t.loc[t['_share'] < 0.5, 'reading']]
tests = t.copy()
tests['p_raw'], tests['p_holm'] = tests['_p'], adj
tests[['suite', 'detector', 'series', 'mean_a', 'mean_b', '_d', 'p_raw', 'p_holm', 'reading']].rename(
    columns={'_d': 'difference'}).to_csv(os.path.join(ROOT, 'results', 'tsb_pyod_tests.csv'), index=False)
shown = t.drop(columns=['_p', '_d', '_share', 'detector', 'suite', 'mean_a', 'mean_b'], errors='ignore').fillna('')
shown.index = range(1, len(shown) + 1); shown.index.name = ''
out.append('#### The 28 tests of the plan: A = the default JEPA detector (`lejepa`, trained, `pred`), B = a PyOD '
           'detector at its class defaults; VUS-PR on the series B scored (two-sided Wilcoxon signed-rank over '
           'series, Holm over the 28; CI: bootstrap over series)\n\n' + md(shown))
tally = tests[tests['_share'] >= 0.5].groupby('suite')['reading'].value_counts().unstack(fill_value=0)
tally.index = [NAMES[s] for s in tally.index]; tally.index.name = 'set'
out.append('#### Tally of the tests that are read (detectors that scored at least half of the series of a set)\n\n'
           + md(tally))

# 3. means per list
rows = []
for det in DETECTORS:
    row = {'detector': show(det)}
    for lst, n in LISTS.items():
        x = values([lst], 'pyod_' + det)
        row[lst] = '' if not len(x) else f'{x.mean():.3f}' + ('' if len(x) == n else f' ({len(x)})')
    rows.append(row)
for label, tag, score in (('JEPA default (`lejepa`, `pred`)', *DEFAULT), ('JEPA `lewm`, `pred`', 'lewm_trained_s42_semi', 'pred'),
                          ('JEPA `vicreg`, `pred`', 'vicreg_trained_s42_semi', 'pred'),
                          ('JEPA default, `embed`', DEFAULT[0], 'embed'),
                          ('no network: raw patches, `embed`', 'rawpatch_s42_semi', 'embed')):
    rows.append({'detector': label, **{lst: f'{values([lst], tag, score).mean():.3f}' for lst in LISTS}})
unit = values(['M-Eva'], 'lejepa_trained_s42_semi_unitconst', 'pred')
rows.append({'detector': 'JEPA default, constant training channels at unit scale (Section 7.9)',
             **{lst: (f'{unit.mean():.3f}' if lst == 'M-Eva' and len(unit) else '') for lst in LISTS}})
rows.append({'detector': "TSB-AD's PCA / Sub-PCA, re-run with its tuned settings",
             **{lst: f'{values([lst], "ref_PCA_slidingWindow1" if lst[0] == "M" else "ref_Sub_PCA").mean():.3f}'
                for lst in LISTS}})
out.append('#### Mean VUS-PR per list (in brackets: the number of series scored, when not all). The rows below the '
           'PyOD detectors are from Sections 7.9 and 7.10.\n\n' + md(pd.DataFrame(rows).set_index('detector')))

# 4. nine measures on the pooled sets, on the series every listed detector scored
for s, lists in SETS.items():
    full = [det for det in DETECTORS if len(values(lists, 'pyod_' + det)) == size[s]]
    rows = []
    entries = [(show(det), 'pyod_' + det, 'score') for det in full] + [
        ('**JEPA default (`lejepa`, `pred`)**', *DEFAULT), ('JEPA `lewm`, `pred`', 'lewm_trained_s42_semi', 'pred'),
        ('JEPA `vicreg`, `pred`', 'vicreg_trained_s42_semi', 'pred'), ('JEPA default, `embed`', DEFAULT[0], 'embed'),
        ('no network: raw patches, `embed`', 'rawpatch_s42_semi', 'embed')]
    for label, tag, score in entries:
        rows.append({'detector': label, **{m: values(lists, tag, score, m).mean() for m in MEASURES}})
    d = pd.DataFrame(rows).set_index('detector').sort_values('VUS-PR', ascending=False)
    ours = d.loc['**JEPA default (`lejepa`, `pred`)**', 'VUS-PR']
    place = int((d.loc[[show(det) for det in full], 'VUS-PR'] > ours).sum()) + 1
    best = d.idxmax()
    d = d.apply(lambda col: col.map(lambda v: f'{v:.3f}'))
    partial = [f'{show(det)} ({len(values(lists, "pyod_" + det))})' for det in DETECTORS if det not in full]
    out.append(f'#### All nine measures, {NAMES[s]} series ({size[s]}), sorted by VUS-PR: the PyOD detectors that '
               f'scored every series, and five rows of Sections 7.9 to 7.12. Among those {len(full)} PyOD detectors '
               f'and itself, the default JEPA detector is number {place} of {len(full) + 1}.' + (' Not listed, because they did not score every series: ' + ', '.join(partial) + '.'
                                  if partial else '') + '\n\n' + md(d)
               + '\n\nHighest per measure: ' + '; '.join(f'{m} {best[m].replace("**", "")}' for m in MEASURES) + '.')

# 5. the same algorithm in TSB-AD's published table (evaluation lists)
rows = []
for s, lst in (('M', 'M-Eva'), ('U', 'U-Eva')):
    path = os.path.join(PUB, ('multi' if s == 'M' else 'uni') + '_mergedTable_VUS-PR.csv')
    if not os.path.exists(path):
        continue
    pub = pd.read_csv(path).set_index('file')
    ours = jepa([lst])
    for det, column in PUBLISHED[s].items():
        x = values([lst], 'pyod_' + det)
        if not len(x) or column not in pub:
            continue
        p = pub[column].reindex(x.index)
        d = x - p
        rows.append({'list': lst, 'PyOD class, defaults': show(det), 'published column': column, 'series': len(x),
                     'PyOD / published': f'{x.mean():.3f} / {p.mean():.3f}',
                     'difference': f'{d.mean():+.3f}', 'PyOD better / worse': f'{int((d > 0).sum())} / {int((d < 0).sum())}',
                     'JEPA default on the same series': f'{ours.reindex(x.index).mean():.3f}'})
if rows:
    out.append('#### Not a test: the PyOD class at its defaults next to the column of the same algorithm in '
               "TSB-AD's published table (TSB-AD's own implementation, with the settings it tuned on its tuning "
               'lists; evaluation lists only, the series the PyOD class scored)\n\n'
               + md(pd.DataFrame(rows).set_index('list')))

# 6. per source dataset
for s, lists in SETS.items():
    cols = {'JEPA default': jepa(lists)}
    for det in DETECTORS:
        x = values(lists, 'pyod_' + det)
        if len(x):
            cols[det] = x
    d = pd.DataFrame(cols)
    d['dataset'] = d.index.str.split('_').str[1]
    g = d.groupby('dataset')
    t = g[list(cols)].mean()
    pyod = [c for c in cols if c != 'JEPA default']
    best = t[pyod].idxmax(axis=1)
    view = pd.DataFrame({'series': g.size(), 'JEPA default': t['JEPA default'].map(lambda v: f'{v:.3f}'),
                         'best PyOD detector of the dataset': [f'{t.loc[k, best[k]]:.3f} ({best[k].replace("TimeSeriesOD-", "")})'
                                                               for k in t.index],
                         'PyOD detectors above the JEPA default': [int((t.loc[k, pyod] > t.loc[k, 'JEPA default']).sum())
                                                                   for k in t.index]})
    for det in pyod:
        view[det.replace('TimeSeriesOD-', '')] = t[det].map(lambda v: '' if np.isnan(v) else f'{v:.3f}')
    view = view.sort_values('series', ascending=False)
    out.append(f'#### Mean VUS-PR per source dataset, {NAMES[s]} series (the lists pooled; a PyOD mean is over the '
               f'series of the dataset the detector scored; of {len(pyod)} PyOD detectors)\n\n' + md(view))

# 7. run time
rows = []
ours = {s: pd.concat([table(lst, DEFAULT[0], 'runs') for lst in lists]) for s, lists in SETS.items()}
row = {'detector': 'JEPA default (one shared H100)'}
for s in SETS:
    sec = ours[s].fit_s + ours[s].score_s
    row[f'{s}: median'] = f'{sec.median():.1f}'; row[f'{s}: mean'] = f'{sec.mean():.1f}'; row[f'{s}: max'] = f'{sec.max():.0f}'
    row[f'{s}: hours in all'] = f'{sec.sum() / 3600:.1f}'
rows.append(row)
for det in DETECTORS:
    row = {'detector': show(det)}
    for s, lists in SETS.items():
        log = logs(lists, det)
        sec = (log.fit_s + log.score_s).dropna()
        if len(sec):
            row[f'{s}: median'] = f'{sec.median():.1f}'; row[f'{s}: mean'] = f'{sec.mean():.1f}'
            row[f'{s}: max'] = f'{sec.max():.0f}'; row[f'{s}: hours in all'] = f'{sec.sum() / 3600:.1f}'
    rows.append(row)
out.append('#### Seconds to fit and score one series (completed runs only, so a detector that was stopped on long '
           'series looks faster than it is). The PyOD detectors ran on CPU threads (`AnomalyTransformer` on a shared '
           'H100), several at a time on a shared machine; the numbers are orders of magnitude, not a benchmark of '
           'speed.\n\n' + md(pd.DataFrame(rows).set_index('detector').fillna('')))

# 8. not in the plan: the same comparison on the timestamps after the training prefix
rows, note = [], []
for s, lists in SETS.items():
    after = table(lists[0], DEFAULT[0], 'metrics_after')
    if after is None:
        continue
    info = pd.concat([table(lst, DEFAULT[0], 'metrics_after') for lst in lists])
    info = info[info.score == DEFAULT[1]]
    note.append(f'{int((info.anomalies_prefix > 0).sum())} of the {size[s]} {NAMES[s]} series have labelled anomalies '
                f'inside the training prefix and {int((info.anomalies_after == 0).sum())} have none after it')
    whole, part = jepa(lists), jepa(lists, kind='metrics_after').dropna()
    for det in DETECTORS:
        b_whole = values(lists, 'pyod_' + det)
        b_part = values(lists, 'pyod_' + det, kind='metrics_after').dropna()
        d_whole, d_part = whole.reindex(b_whole.index) - b_whole, part.reindex(b_part.index) - b_part
        rows.append({'set': NAMES[s], 'PyOD detector (B)': show(det), 'series': len(b_part),
                     'whole series: A / B': f'{whole.reindex(b_whole.index).mean():.3f} / {b_whole.mean():.3f}',
                     'whole series: A − B': f'{d_whole.mean():+.3f}',
                     'after the prefix: A / B': f'{part.reindex(b_part.index).mean():.3f} / {b_part.mean():.3f}',
                     'after the prefix: A − B': f'{d_part.mean():+.3f}',
                     'after the prefix: A / B better': f'{int((d_part > 0).sum())} / {int((d_part < 0).sum())}',
                     'p (not corrected)': fmt_p(signed_rank(d_part)),
                     'same sign': 'yes' if d_whole.mean() * d_part.mean() > 0 else 'no'})
if rows:
    out.append('#### Not in the plan: the same comparison on the timestamps after the training prefix only. '
               + '; '.join(note).capitalize() + ' (those are left out here). VUS-PR, A = the default JEPA detector; '
               'the scores are the stored ones, cut at the end of the prefix; p: two-sided Wilcoxon signed-rank, '
               'not corrected for the 28 comparisons.\n\n' + md(pd.DataFrame(rows).set_index('set')))

# 9. not in the plan: where the default JEPA detector loses, by group of source datasets
ECG = ('SVDB', 'MITDB', 'LTDB')
rows = []
for s, lists in SETS.items():
    ours = jepa(lists)
    for det in tests[(tests.suite == s) & (tests.reading == 'JEPA behind')].detector:
        d = (ours - values(lists, 'pyod_' + det)).dropna()
        source = pd.Series(d.index.str.split('_').str[1], index=d.index)
        groups = {'ECG recordings (SVDB, MITDB, LTDB)': source.isin(ECG)}
        if s == 'U':
            groups.update({'UCR': source == 'UCR', 'YAHOO': source == 'YAHOO'})
        groups['all other datasets'] = ~np.logical_or.reduce(list(groups.values()))
        row = {'set': NAMES[s], 'PyOD detector (B)': show(det), 'all series': f'{d.mean():+.3f} ({len(d)})'}
        for name in ('ECG recordings (SVDB, MITDB, LTDB)', 'UCR', 'YAHOO', 'all other datasets'):
            x = d[groups[name]] if name in groups else []
            row[name] = f'{x.mean():+.3f} ({len(x)}; {int((x > 0).sum())} / {int((x < 0).sum())})' if len(x) else ''
        rows.append(row)
if rows:
    out.append('#### Not in the plan: the ten tests in which the default JEPA detector is behind, by group of source '
               'datasets. Mean of A − B (VUS-PR), in brackets the number of series and on how many A / B is '
               'better.\n\n' + md(pd.DataFrame(rows).set_index('set')))

text = '\n\n'.join(out) + '\n'
with open(os.path.join(ROOT, 'results', 'tsb_pyod_tables.md'), 'w') as f:
    f.write(text)
narrative = os.path.join(ROOT, 'results', 'tsb_pyod_narrative.md')
report = os.path.join(ROOT, 'REPORT.md')
s = open(report).read()
if '<!-- PYOD:BEGIN -->' in s:
    head, rest = s.split('<!-- PYOD:BEGIN -->')
    tail = rest.split('<!-- PYOD:END -->')[1]
    body = (open(narrative).read().rstrip() + '\n\n' if os.path.exists(narrative) else '') + text
    open(report, 'w').write(head + '<!-- PYOD:BEGIN -->\n\n' + body + '\n<!-- PYOD:END -->' + tail)
print(text[:3000])
