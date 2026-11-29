"""Tables for the scores of whole windows on all of TSB-AD (REPORT.md section 7.16).

The plan is results/tsb_window_plan.md, committed before the runs: three candidates (`window` and `multiscale` of
the default network, `embed` with patch_len=50) against the default detector, against PyOD's TimeSeriesOD with KNN
and with AutoEncoder, against their untrained runs and, for `window`, against the Gaussian on raw windows; 26 tests
on VUS-PR, paired by series, Holm over the 26. Reads results/tsb/metrics/<list>/<run>.csv and
results/tsb/runs/<list>/<run>.csv. Writes results/tsb_window_tables.md and results/tsb_window_tests.csv and
refreshes REPORT.md between the WIN markers.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
SETS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
NAMES = {'M': 'multivariate', 'U': 'univariate'}
ECG = ('SVDB', 'MITDB', 'LTDB')
KINDS = ('ECG', 'UCR', 'YAHOO', 'other')
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
RUNS = {'A': 'lejepa_trained_s42_semi_win', 'A0': 'lejepa_e0_s42_semi_win',
        'B': 'lejepa_trained_s42_semi_win_p50', 'B0': 'lejepa_e0_s42_semi_win_p50'}
RUN_TEXT = {'A': 'defaults, trained', 'A0': 'defaults, untrained', 'B': '`patch_len=50`, trained',
            'B0': '`patch_len=50`, untrained'}
SCORES = ('pred', 'embed', 'combined', 'window', 'multiscale')
DEFAULT = ('lejepa_trained_s42_semi', 'pred')
KNN, AE = ('pyod_TimeSeriesOD-KNN', 'score'), ('pyod_TimeSeriesOD-AutoEncoder', 'score')
RAW = ('nonet_L100', 'mah_mean')
CANDIDATES = {'W': ('`window`', RUNS['A'], 'window', RUNS['A0']),
              'MS': ('`multiscale`', RUNS['A'], 'multiscale', RUNS['A0']),
              'P50': ('`embed`, `patch_len=50`', RUNS['B'], 'embed', RUNS['B0'])}
# the signs section 7.15 led to expect, as written in the plan ('' where the plan says "not known")
EXPECTED = {('a', c, s): 'ahead' for c in CANDIDATES for s in SETS}
EXPECTED.update({('b', 'W', 'M'): 'ahead in the mean', ('b', 'W', 'U'): 'ahead in the mean',
                 ('b', 'P50', 'M'): 'ahead in the mean', ('b', 'P50', 'U'): 'ahead in the mean',
                 ('c', 'W', 'M'): 'ahead in the mean', ('c', 'W', 'U'): 'ahead in the mean',
                 ('c', 'P50', 'M'): 'level', ('c', 'P50', 'U'): 'ahead in the mean',
                 ('d', 'W', 'M'): 'level', ('d', 'W', 'U'): 'ahead',
                 ('e', 'W', 'M'): 'ahead', ('e', 'W', 'U'): 'not ahead'})
cache = {}


def table(lst, tag, kind='metrics'):
    if (lst, tag, kind) not in cache:
        path = os.path.join(R, kind, lst, tag + '.csv')
        cache[lst, tag, kind] = pd.read_csv(path).drop_duplicates(
            'file' if kind == 'runs' else ['file', 'score'], keep='last') if os.path.exists(path) else None
    return cache[lst, tag, kind]


def values(lists, tag, score, col='VUS-PR'):
    parts = [d[d.score == score].set_index('file')[col].astype(float)
             for d in (table(lst, tag) for lst in lists) if d is not None]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def kinds(index):
    source = pd.Series(index.str.split('_').str[1], index=index)
    return source.where(source.isin(['UCR', 'YAHOO']), 'other').mask(source.isin(ECG), 'ECG')


size = {s: sum(LISTS[lst] for lst in lists) for s, lists in SETS.items()}
sample = {s: set(values(lists, 'win_trained', 'pred').index) for s, lists in SETS.items()}   # of section 7.15
out = []

# 1. what ran
rows = []
for run, tag in RUNS.items():
    row = {'run': f'{run}: {RUN_TEXT[run]}'}
    for s, lists in SETS.items():
        logs = [table(lst, tag, 'runs') for lst in lists]
        log = pd.concat([x for x in logs if x is not None]) if any(x is not None for x in logs) else pd.DataFrame(
            columns=['file', 'fit_s', 'score_s', 'error', 'gpu_peak_mb', 'nonfinite'])
        failed = int(log.error.astype(object).fillna('').astype(str).ne('').sum())
        row[f'{s}: scored'] = f'{len(values(lists, tag, "window"))} of {size[s]}'
        row[f'{s}: failed'] = str(failed)
        row[f'{s}: non-finite scores'] = str(int(pd.to_numeric(log.nonfinite, errors='coerce').fillna(0).gt(0).sum()))
        row[f'{s}: hours to fit / to score'] = f'{log.fit_s.sum() / 3600:.2f} / {log.score_s.sum() / 3600:.2f}'
        row[f'{s}: peak GPU memory (GB)'] = f'{pd.to_numeric(log.gpu_peak_mb, errors="coerce").max() / 1024:.1f}'
    rows.append(row)
stored = {s: pd.concat([table(lst, DEFAULT[0], 'runs') for lst in lists]) for s, lists in SETS.items()}
rows.append({'run': 'stored default run (Sections 7.9 and 7.10), two scores',
             **{f'{s}: hours to fit / to score': f'{stored[s].fit_s.sum() / 3600:.2f} / '
                                                 f'{stored[s].score_s.sum() / 3600:.2f}' for s in SETS}})
out.append('#### What ran. Hours: the sum over the series of a set; ten runs shared four GPUs, and the first 183 '
           'series ran while the processors were oversubscribed, so the times are an upper bound.\n\n' + md(pd.DataFrame(rows).set_index('run').astype(object).fillna('')))

# 2. checks: the old scores again, and the exploratory score of the sample
rows = []
for s, lists in SETS.items():
    for score in ('pred', 'embed'):
        d = (values(lists, RUNS['A'], score) - values(lists, DEFAULT[0], score)).abs()
        rows.append({'check': f'`{score}` of run A against the stored run', 'set': NAMES[s], 'series': len(d),
                     'largest difference in VUS-PR': f'{d.max():.4f}', 'series that differ by more than 0.001':
                         int((d > 1e-3).sum())})
    d = (values(lists, RUNS['A'], 'window') - values(lists, 'win_trained', 'win_mah_mean')).dropna().abs()
    rows.append({'check': '`window` of run A against the exploratory score of Section 7.15', 'set': NAMES[s],
                 'series': len(d), 'largest difference in VUS-PR': f'{d.max():.4f}',
                 'series that differ by more than 0.001': int((d > 1e-3).sum())})
out.append('#### Checks: scores that should be equal to stored ones\n\n' + md(pd.DataFrame(rows).set_index('check')))

# 3. the 26 tests
FAMILIES = [('a', 'the default detector (`pred`)', lambda c, lists: values(lists, *DEFAULT), list(CANDIDATES)),
            ('b', 'PyOD `TimeSeriesOD` + `KNN`', lambda c, lists: values(lists, *KNN), list(CANDIDATES)),
            ('c', 'PyOD `TimeSeriesOD` + `AutoEncoder`', lambda c, lists: values(lists, *AE), list(CANDIDATES)),
            ('d', 'the same score, untrained',
             lambda c, lists: values(lists, CANDIDATES[c][3], CANDIDATES[c][2]), list(CANDIDATES)),
            ('e', 'Gaussian on raw windows of 100 timestamps', lambda c, lists: values(lists, *RAW), ['W'])]
rows = []
for fam, b_text, b_values, cands in FAMILIES:
    for c in cands:
        for s, lists in SETS.items():
            a, b = values(lists, CANDIDATES[c][1], CANDIDATES[c][2]), b_values(c, lists)
            d = (a - b).dropna()
            row = {'family': fam, 'candidate': c, 'suite': s, 'A': f'{c}: {CANDIDATES[c][0]}', 'B': b_text,
                   'set': NAMES[s], 'series': len(d), '_p': np.nan, '_d': np.nan,
                   'expected': EXPECTED.get((fam, c, s), '')}
            if len(d) >= 10:
                lo, hi = boot_ci(d.values)
                unseen = d[~d.index.isin(sample[s])]
                row.update({'VUS-PR A / B': f'{a.reindex(d.index).mean():.3f} / {b.reindex(d.index).mean():.3f}',
                            'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                            'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}',
                            '_p': signed_rank(d), '_d': d.mean(), 'mean_a': a.reindex(d.index).mean(),
                            'mean_b': b.reindex(d.index).mean(), 'unseen_n': len(unseen),
                            'unseen_d': unseen.mean(), 'unseen_p': signed_rank(unseen),
                            'unseen_won': int((unseen > 0).sum()), 'unseen_lost': int((unseen < 0).sum())})
            rows.append(row)
t = pd.DataFrame(rows)
adj = holm(t['_p'].values)
t['p'], t['p (Holm)'] = t['_p'].map(fmt_p), [fmt_p(p) for p in adj]
t['reading'] = ['no scores' if np.isnan(p) else ('A ahead' if d > 0 else 'A behind') if p < 0.05 else 'not separated'
                for p, d in zip(adj, t['_d'])]
t['on the 744 series outside the sample'] = [
    '' if pd.isna(n) else f'{d:+.3f} ({int(n)}; {int(w)} / {int(l)}; p {fmt_p(p)})' + (
        '' if d * full > 0 else ' **other sign**')
    for n, d, w, l, p, full in zip(t.get('unseen_n'), t.get('unseen_d'), t.get('unseen_won'), t.get('unseen_lost'),
                                   t.get('unseen_p'), t['_d'])]
t['p_raw'], t['p_holm'] = t['_p'], adj
t[['family', 'candidate', 'suite', 'series', 'mean_a', 'mean_b', '_d', 'p_raw', 'p_holm', 'reading', 'expected',
   'unseen_n', 'unseen_d', 'unseen_p']].rename(columns={'_d': 'difference'}).to_csv(
    os.path.join(ROOT, 'results', 'tsb_window_tests.csv'), index=False)
shown = t[['family', 'A', 'B', 'set', 'series', 'VUS-PR A / B', 'A − B [95 % CI]', 'A / B better', 'p', 'p (Holm)',
           'reading', 'expected', 'on the 744 series outside the sample']].fillna('')
shown.index = range(1, len(shown) + 1)
shown.index.name = ''
out.append('#### The 26 tests of the plan: VUS-PR, paired by series, two-sided Wilcoxon signed-rank, Holm over the '
           '26; CI: bootstrap over series. Expected: what Section 7.15 led to expect, as written in the plan. Last '
           'column: the same difference on the series that were not in the sample of Section 7.15 (number of '
           'series; won / lost; p not corrected), marked where its sign is not that of the test.\n\n' + md(shown))
tally = t.groupby(['family', 'reading']).size().unstack(fill_value=0)
tally.index = [f'{f}: against {b}' for f, b, _, _ in FAMILIES]
tally.index.name = 'family'
out.append('#### Tally of the readings per family\n\n' + md(tally))

# 4. means per list and per kind
REFS = [('default detector, `pred` (stored)', *DEFAULT), ('default detector, `embed` (stored)', DEFAULT[0], 'embed'),
        ('PyOD `TimeSeriesOD` + `KNN`', *KNN), ('PyOD `TimeSeriesOD` + `AutoEncoder`', *AE),
        ('no network: raw patches of 10, Gaussian (Section 7.9)', 'rawpatch_s42_semi', 'embed'),
        ('no network: raw windows of 100, Gaussian (Section 7.15)', *RAW)]
ENTRIES = [(f'{run}: {RUN_TEXT[run]}, `{score}`', tag, score) for run, tag in RUNS.items() for score in SCORES] + REFS
rows = []
for label, tag, score in ENTRIES:
    rows.append({'score': label, **{lst: f'{values([lst], tag, score).mean():.3f}' for lst in LISTS},
                 **{f'all {NAMES[s]} ({size[s]})': f'{values(lists, tag, score).mean():.3f}'
                    for s, lists in SETS.items()}})
out.append('#### Mean VUS-PR per list and on the two pooled sets\n\n' + md(pd.DataFrame(rows).set_index('score')))
for s, lists in SETS.items():
    frame = pd.DataFrame({label: values(lists, tag, score) for label, tag, score in ENTRIES})
    kind = kinds(frame.index)
    t2 = pd.DataFrame({f'{k} ({int((kind == k).sum())})': frame[kind == k].mean() for k in KINDS if (kind == k).any()})
    t2[f'all ({len(frame)})'] = frame.mean()
    t2 = t2.apply(lambda col: col.map(lambda v: f'{v:.3f}'))
    t2.index.name = 'score'
    out.append(f'#### Mean VUS-PR by kind of series, {NAMES[s]} series (ECG: SVDB, MITDB, LTDB)\n\n' + md(t2))

# 5. multiscale against its two parts
rows = []
for s, lists in SETS.items():
    ms = values(lists, RUNS['A'], 'multiscale')
    kind = kinds(ms.index)
    for other in ('window', 'embed'):
        d = ms - values(lists, RUNS['A'], other)
        row = {'set': NAMES[s], '`multiscale` minus': f'`{other}`',
               'all': f'{d.mean():+.3f} ({int((d > 0).sum())} / {int((d < 0).sum())})'}
        for k in KINDS:
            x = d[kind == k]
            row[k] = f'{x.mean():+.3f} ({int((x > 0).sum())} / {int((x < 0).sum())})' if len(x) else ''
        rows.append(row)
out.append('#### Not a test: `multiscale` against its two parts, run A. Mean difference in VUS-PR, in brackets the '
           'series won / lost.\n\n' + md(pd.DataFrame(rows).set_index('set')))

# 6. nine measures and the place among the PyOD detectors of section 7.14
PYOD = ['TimeSeriesOD-KNN', 'TimeSeriesOD-AutoEncoder', 'TimeSeriesOD-LOF', 'TimeSeriesOD-COPOD', 'TimeSeriesOD-PCA',
        'TimeSeriesOD-ECOD', 'TimeSeriesOD-HBOS', 'TimeSeriesOD-IForest', 'LSTMAD', 'AnomalyTransformer',
        'MatrixProfile', 'SpectralResidual', 'KShape', 'SAND']
for s, lists in SETS.items():
    entries = [(f'**{c}: {text}**', tag, score) for c, (text, tag, score, _) in CANDIDATES.items()] + [
        REFS[0], REFS[1], REFS[4], REFS[5]]
    for det in PYOD:
        if len(values(lists, 'pyod_' + det, 'score')) == size[s]:
            entries.append((f'PyOD `TimeSeriesOD` + `{det.split("-")[1]}`' if '-' in det else f'PyOD `{det}`',
                            'pyod_' + det, 'score'))
    d = pd.DataFrame({label: {m: values(lists, tag, score, m).mean() for m in MEASURES}
                      for label, tag, score in entries}).T.sort_values('VUS-PR', ascending=False)
    pyod = d[d.index.str.startswith('PyOD')]['VUS-PR']
    places = ', '.join(f'{c} number {int((pyod > d.loc[f"**{c}: {CANDIDATES[c][0]}**", "VUS-PR"]).sum()) + 1}'
                       for c in CANDIDATES)
    best = d.idxmax()
    shown = d.apply(lambda col: col.map(lambda v: f'{v:.3f}'))
    shown.index.name = 'detector'
    out.append(f'#### All nine measures, {NAMES[s]} series ({size[s]}), sorted by VUS-PR: the three candidates, four '
               f'rows of earlier sections and the PyOD detectors of Section 7.14 that scored every series. Among '
               f'those {len(pyod)} PyOD detectors and itself: {places} of {len(pyod) + 1}.\n\n' + md(shown)
               + '\n\nHighest per measure: ' + '; '.join(f'{m} {best[m].replace("**", "")}' for m in MEASURES) + '.')

text = '\n\n'.join(out) + '\n'
with open(os.path.join(ROOT, 'results', 'tsb_window_tables.md'), 'w') as f:
    f.write(text)
narrative = os.path.join(ROOT, 'results', 'tsb_window_narrative.md')
report = os.path.join(ROOT, 'REPORT.md')
s = open(report).read()
if '<!-- WIN:BEGIN -->' in s:
    head, rest = s.split('<!-- WIN:BEGIN -->')
    tail = rest.split('<!-- WIN:END -->')[1]
    body = (open(narrative).read().rstrip() + '\n\n' if os.path.exists(narrative) else '') + text
    open(report, 'w').write(head + '<!-- WIN:BEGIN -->\n\n' + body + '\n<!-- WIN:END -->' + tail)
print(text[:1200])
