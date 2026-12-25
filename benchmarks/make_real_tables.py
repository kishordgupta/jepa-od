"""Tables and planned tests for the two real datasets outside TSB-AD, ASD and HAI (results/real_plan.md).

Written and committed before any measure of these runs was read. The plan fixes, for each of the two readings
("unit": a channel that is constant in the training prefix is scaled by 1 when a series is scored; "shipped": the
detector as it is), 17 tests on the 21 series, `pred`, VUS-PR, the value of a series being its mean over the seeds
42, 0 and 1, with one Holm correction per reading:

  (A) rewm, migreg, apjepa, phasejepa and phasejepa [paper], trained, against the default version lejepa: 5;
  (B) each of the five against its zero-epoch control (that of lewm for rewm and migreg), and lejepa against its
      own: 6;
  (C) each of the five against lewm, trained: 5;
  (D) phasejepa [paper] against phasejepa: 1.

Everything else is reported without a test: the means per dataset, the differences of the comparisons per dataset,
the other scores and measures, the means per seed, the scores of whole windows, the controls without a network and
PyOD's detectors, the two readings side by side on every HAI series, time and memory.

Reads results/real/metrics/<list>/<run>.csv and results/real/runs/<list>/<run>.csv (benchmarks/eval_tsb.py and
bench_tsb.py) and results/real/manifest.csv. Writes results/real_tables.md, results/real_tests.csv and, when
results/real_narrative.md is there, results/real_report.md (narrative and tables as one document); refreshes
REPORT.md between the REAL markers when it has them.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'real')
PAPER = 'phasejepa [paper]'
READINGS = ['rewm', 'migreg', 'apjepa', 'phasejepa', PAPER]
SHOWN = ['lejepa', 'lewm'] + READINGS
LEWM_NET = ('rewm', 'migreg')   # they start from the network of `lewm`: its zero-epoch control is theirs
SEEDS = (42, 0, 1)
WAYS = ('unit', 'shipped')
LISTS = {'M-ASD': 'ASD', 'M-HAI21': 'HAI 21.03', 'M-HAI22': 'HAI 22.04'}
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
manifest = pd.read_csv(os.path.join(R, 'manifest.csv'))
FILES = {lst: sorted(manifest[manifest.dataset == lst[2:]].file) for lst in LISTS}
assert [len(FILES[lst]) for lst in LISTS] == [12, 5, 4]
PLACES = {'ASD (12)': ['M-ASD'], 'HAI 21.03 (5)': ['M-HAI21'], 'HAI 22.04 (4)': ['M-HAI22'],
          'all 21 series': list(LISTS)}
ALL = 'all 21 series'
cache = {}


def run(who, trained, seed, way):
    kind = 'trained' if trained else 'e0'
    if who in LEWM_NET and not trained:
        who = 'lewm'
    end = '_unit' if way == 'unit' else ''
    if who == PAPER:
        return f'phasejepa_{kind}_s{seed}_semi_paper{end}'
    return f'{who}_{kind}_s{seed}_semi{end}'


def table(kind, lst, tag):
    if (kind, lst, tag) not in cache:
        path = os.path.join(R, kind, lst, tag + '.csv')
        cache[kind, lst, tag] = pd.read_csv(path) if os.path.exists(path) else None
    return cache[kind, lst, tag]


def metric(lists, tag, score='pred', col='VUS-PR'):
    """The measure of every series of the lists for one run; None when a series is missing."""
    parts = []
    for lst in lists:
        d = table('metrics', lst, tag)
        if d is None:
            return None
        x = d[d.score == score].drop_duplicates('file', keep='last').set_index('file')[col].astype(float)
        if not set(FILES[lst]) <= set(x.index):
            return None
        parts.append(x.reindex(FILES[lst]))
    return pd.concat(parts)


def value(who, trained, way, place, score='pred', col='VUS-PR', seeds=SEEDS):
    """Per series the mean over the seeds; None when a run is missing."""
    parts = [metric(PLACES[place], run(who, trained, s, way), score, col) for s in seeds]
    return None if any(p is None for p in parts) else pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def mean(x, digits=3):
    return 'missing' if x is None else f'{x.mean():.{digits}f}'


def rank_sign(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = rankdata(np.abs(d))
    return float(np.sign(r[d > 0].sum() - r[d < 0].sum()))


def read(p, d, kind):
    if np.isnan(p):
        return 'n/a'
    if p >= 0.05:
        return 'not separated'
    if rank_sign(d) * np.sign(np.mean(d)) < 0:
        return 'mixed'
    up = np.mean(d) > 0
    if kind == 'B':
        return 'training helps' if up else 'training hurts'
    return 'ahead' if up else 'behind'


def comparisons():
    """The 17 comparisons of the plan: (kind, A, label of B, A as (who, trained), B as (who, trained))."""
    pairs = [('A', who, 'the default version `lejepa`, trained', (who, True), ('lejepa', True)) for who in READINGS]
    for who in READINGS + ['lejepa']:
        other = 'its zero-epoch control' + (' (that of `lewm`)' if who in LEWM_NET else '')
        pairs.append(('B', who, other, (who, True), (who, False)))
    pairs += [('C', who, '`lewm`, trained', (who, True), ('lewm', True)) for who in READINGS]
    pairs.append(('D', PAPER, 'the default score of `phasejepa`, trained', (PAPER, True), ('phasejepa', True)))
    return pairs


PAIRS = comparisons()
assert len(PAIRS) == 17


def tests(way):
    rows = []
    for kind, who, other, a_spec, b_spec in PAIRS:
        row = {'': kind, 'A': f'`{who}`', 'B': other, 'reading of the detector': way}
        a, b = value(*a_spec, way, ALL), value(*b_spec, way, ALL)
        if a is None or b is None:
            rows.append(dict(row, _p=np.nan, _d=None))
            continue
        d = (a - b).astype(float)
        d = d[d.notna()]
        lo, hi = boot_ci(d.values)
        rows.append(dict(row, series=len(d), **{'VUS-PR A / B': f'{a.loc[d.index].mean():.3f} / {b.loc[d.index].mean():.3f}',
                                                'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                                                'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}'},
                         _p=signed_rank(d.values), _d=d.values))
    t = pd.DataFrame(rows)
    adj = holm(t['_p'].values)
    t['p'] = t['_p'].map(fmt_p)
    t['p (Holm, 17)'] = [fmt_p(p) for p in adj]
    t['reading'] = [read(p, d, k) for p, d, k in zip(adj, t['_d'], t[''])]
    t['_mean'] = [np.nan if d is None else float(np.mean(d)) for d in t['_d']]
    t['_adj'] = adj
    return t


def show(t):
    t = t.drop(columns=[c for c in t.columns if c.startswith('_')]).fillna('')
    t.index = range(1, len(t) + 1); t.index.name = 'test'
    return md(t)


out = []
# ---------------------------------------------------------------- coverage
OWN = [(who, True) for who in SHOWN] + [('lejepa', False), ('lewm', False), ('apjepa', False), ('phasejepa', False),
                                        (PAPER, False)]   # the 12 runs of a reading, list and seed
have = missing = errors = bad = 0
seconds = peak = 0.0
flags = []
for way in WAYS:
    for lst in LISTS:
        for seed in SEEDS:
            for who, trained in OWN:
                tag = run(who, trained, seed, way)
                log, m = table('runs', lst, tag), table('metrics', lst, tag)
                if log is None or m is None:
                    missing += 1
                    continue
                have += 1
                log = log.drop_duplicates('file', keep='last')
                errors += int(log.error.notna().sum())
                seconds += float(log.fit_s.sum() + log.score_s.sum())
                peak = max(peak, float(log.gpu_peak_mb.max()))
                p = m[m.score == 'pred']
                n_bad = int((p.nonfinite != 0).sum()) if 'nonfinite' in p else 0
                n_const = int((p.constant != 0).sum()) if 'constant' in p else 0
                bad += n_bad
                if n_bad or n_const:
                    flags.append(f'`{tag}` on {LISTS[lst]}: {n_bad} series with a `pred` score that is not finite, '
                                 f'{n_const} with a constant one')
out.append(f'Coverage: {have} of {have + missing} runs of the queue are there (two readings, three lists, the seeds '
           f'42, 0 and 1, twelve runs each); series with an error: {errors}; fitting and scoring took '
           f'{seconds / 3600:.1f} hours in all; largest GPU memory of a run {peak / 1024:.1f} GB.')
out.append('No run has a `pred` score that is not finite or constant.' if not flags else
           'Runs with a `pred` score that is not finite or is constant on a series (their VUS-PR is that of a '
           'score without information): ' + '; '.join(flags) + '.')

# ---------------------------------------------------------------- the data
g = manifest.groupby('dataset', sort=False)
rows = []
for name, d in g:
    rows.append({'dataset': {'ASD': 'ASD', 'HAI21': 'HAI 21.03', 'HAI22': 'HAI 22.04'}[name], 'series': len(d),
                 'timestamps of a series': f'{d.rows.min():,} to {d.rows.max():,}', 'channels': int(d.channels.iloc[0]),
                 'training prefix': f'{d.train_len.min():,} to {d.train_len.max():,}' if d.train_len.nunique() > 1 else f'{d.train_len.iloc[0]:,}',
                 'anomalous timestamps, %': f'{100 * d.share_anomalous.min():.1f} to {100 * d.share_anomalous.max():.1f}',
                 'anomalous stretches of a series': f'{d.anomalous_stretches.min()} to {d.anomalous_stretches.max()}',
                 'channels constant in the prefix': f'{d.channels_constant_in_training.min()} to {d.channels_constant_in_training.max()}'})
out.append('#### The 21 series (`results/real/manifest.csv`)\n\n' + md(pd.DataFrame(rows).set_index('dataset')))

# ---------------------------------------------------------------- means
REFS = [('default version, score `window`', 'lejepa_trained_s42_semi_win{end}', 'window'),
        ('default version, score `multiscale`', 'lejepa_trained_s42_semi_win{end}', 'multiscale'),
        ('no network: Gaussian on raw patches', 'rawpatch_s42_semi{end}', 'embed'),
        ('no network: Gaussian on raw windows of 100 timestamps', 'nonet_L100', 'mah_mean'),
        ('PyOD `TimeSeriesOD` with `KNN`', 'pyod_TimeSeriesOD-KNN', 'score'),
        ('PyOD `TimeSeriesOD` with `AutoEncoder`', 'pyod_TimeSeriesOD-AutoEncoder', 'score'),
        ('PyOD `TimeSeriesOD` with `IForest`', 'pyod_TimeSeriesOD-IForest', 'score')]
for way in WAYS:
    rows = []
    for who in SHOWN:
        for score in ('pred', 'embed', 'combined'):
            row = {'version': who + (' (default)' if who == 'lejepa' else ''), 'score': f'`{score}`'}
            for place in PLACES:
                row[place] = f'{mean(value(who, True, way, place, score))} / {mean(value(who, False, way, place, score))}'
            rows.append(row)
    for label, tag, score in REFS:
        if '{end}' not in tag and way == 'shipped':
            continue   # these have no second reading: they scale a constant channel by 1 by their construction
        row = {'version': label, 'score': ''}
        for place in PLACES:
            row[place] = mean(metric(PLACES[place], tag.format(end='_unit' if way == 'unit' else ''), score))
        rows.append(row)
    what = ('**reading unit** (a channel that is constant in the training prefix is scaled by 1)' if way == 'unit'
            else '**reading shipped** (the detector as it is)')
    out.append(f'#### Mean VUS-PR, {what}: trained / zero epochs, mean of the seeds 42, 0 and 1; the rows below '
               'the versions have one seed and no zero-epoch run\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- the planned tests
T = {way: tests(way) for way in WAYS}
for way in WAYS:
    out.append(f'#### The 17 tests of the plan, reading {way}: `pred`, VUS-PR, all 21 series, the value of a series '
               'is its mean over the three seeds (two-sided Wilcoxon signed-rank; Holm over the 17; CI: bootstrap '
               'over series)\n\n' + show(T[way]))
both = pd.concat([T[way] for way in WAYS], ignore_index=True)
both.drop(columns=[c for c in both.columns if c in ('_d',)]).rename(columns={'_p': 'p_raw', '_adj': 'p_holm', '_mean': 'mean_difference'}).to_csv(
    os.path.join(ROOT, 'results', 'real_tests.csv'), index=False)
rows = []
for (kind, who, other, _, _), u, s in zip(PAIRS, T['unit']['reading'], T['shipped']['reading']):
    rows.append({'comparison': kind, 'version': f'`{who}`', 'against': other, 'reading unit': u, 'reading shipped': s,
                 'the same': 'yes' if u == s else 'no'})
same = sum(r['the same'] == 'yes' for r in rows)
out.append(f'#### The two readings of the detector side by side ({same} of 17 tests read the same)\n\n'
           + md(pd.DataFrame(rows).set_index('comparison')))

# ---------------------------------------------------------------- not tested: per dataset
for way in WAYS:
    rows = []
    for kind, who, other, a_spec, b_spec in PAIRS:
        row = {'': kind, 'A': f'`{who}`', 'B': other}
        for place in PLACES:
            a, b = value(*a_spec, way, place), value(*b_spec, way, place)
            if a is None or b is None:
                row[place] = 'missing'
                continue
            d = a - b
            row[place] = f'{d.mean():+.3f} ({int((d > 0).sum())} / {int((d < 0).sum())})'
        rows.append(row)
    out.append(f'#### Not tested: the comparisons per dataset, reading {way}: mean difference A − B of VUS-PR '
               '(`pred`, mean of three seeds), in brackets the series on which A / B is better\n\n'
               + md(pd.DataFrame(rows).set_index('')))

# ---------------------------------------------------------------- not tested: per seed
rows = []
for way in WAYS:
    for who in SHOWN:
        for trained in (True, False):
            row = {'reading': way, 'version': who, 'run': 'trained' if trained else 'zero epochs'}
            means = []
            for seed in SEEDS:
                x = value(who, trained, way, ALL, seeds=(seed,))
                row[f'seed {seed}'] = mean(x)
                means.append(None if x is None else x.mean())
            row['largest difference between seeds'] = 'missing' if None in means else f'{max(means) - min(means):.3f}'
            rows.append(row)
out.append('#### Not tested: mean VUS-PR of `pred` on all 21 series with each seed\n\n'
           + md(pd.DataFrame(rows).set_index('reading')))

# ---------------------------------------------------------------- not tested: the nine measures
for way in WAYS:
    rows = []
    for who in SHOWN:
        row = {'version': who + (' (default)' if who == 'lejepa' else '')}
        for m in MEASURES:
            row[m] = mean(value(who, True, way, ALL, col=m))
        rows.append(row)
    out.append(f'#### Not tested: the nine measures of TSB-AD, reading {way}: trained, `pred`, all 21 series, mean of '
               'three seeds\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- not tested: every series
info = manifest.set_index('file')
for way in WAYS:
    rows = []
    for lst in LISTS:
        for f in FILES[lst]:
            row = {'series': f'{LISTS[lst]}, {f.split("_")[3]}', 'anomalous, %': f'{100 * info.share_anomalous[f]:.1f}'}
            for who in SHOWN:
                x = value(who, True, way, ALL)
                row[who] = 'missing' if x is None else f'{x[f]:.3f}'
            x = metric(list(LISTS), 'pyod_TimeSeriesOD-KNN', 'score')
            if x is not None:
                row['PyOD `KNN`'] = f'{x[f]:.3f}'
            rows.append(row)
    out.append(f'#### Not tested: every series, reading {way}: VUS-PR of trained `pred`, mean of three seeds\n\n'
               + md(pd.DataFrame(rows).set_index('series')))

# ---------------------------------------------------------------- not tested: the two readings on HAI
rows = []
for lst in ('M-HAI21', 'M-HAI22'):
    for f in FILES[lst]:
        row = {'series': f'{LISTS[lst]}, {f.split("_")[3]}', 'channels constant in the prefix': int(info.channels_constant_in_training[f])}
        for who in SHOWN:
            s, u = value(who, True, 'shipped', ALL), value(who, True, 'unit', ALL)
            row[who] = 'missing' if s is None or u is None else f'{s[f]:.3f} / {u[f]:.3f}'
        rows.append(row)
out.append('#### Not tested: the two readings on every HAI series: VUS-PR of trained `pred`, shipped / unit, mean of '
           'three seeds\n\n' + md(pd.DataFrame(rows).set_index('series')))

# ---------------------------------------------------------------- not tested: time and memory
rows = []
for who in SHOWN:
    row = {'version': who}
    for lst in LISTS:
        logs = [table('runs', lst, run(who, True, s, 'unit')) for s in SEEDS]
        if any(x is None for x in logs):
            row[f'{LISTS[lst]}: fit, s'] = row[f'{LISTS[lst]}: score, s'] = row[f'{LISTS[lst]}: GPU memory, GB'] = 'missing'
            continue
        d = pd.concat(logs)
        row[f'{LISTS[lst]}: fit, s'] = f'{d.fit_s.mean():.1f}'
        row[f'{LISTS[lst]}: score, s'] = f'{d.score_s.mean():.1f}'
        row[f'{LISTS[lst]}: GPU memory, GB'] = f'{d.gpu_peak_mb.max() / 1024:.2f}'
    rows.append(row)
out.append('#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds) and the '
           'largest GPU memory, trained runs of the reading unit (shared GPUs and a busy machine, so rough figures)\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

block = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'real_tables.md'), 'w').write(block)
narr = os.path.join(ROOT, 'results', 'real_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- REAL:BEGIN -->', '<!-- REAL:END -->'
if os.path.exists(narr):
    text = open(narr).read().strip()
    open(os.path.join(ROOT, 'results', 'real_report.md'), 'w').write(
        '# ASD and HAI: two real datasets outside TSB-AD\n\n' + text + '\n\n' + block)
    if B in rep and E in rep:
        rep = rep[:rep.index(B) + len(B)] + '\n\n' + text + '\n\n' + block.strip() + '\n\n' + rep[rep.index(E):]
        open(rp, 'w').write(rep)
        print('REPORT.md refreshed')
print(out[0])
print(out[1][:600])
