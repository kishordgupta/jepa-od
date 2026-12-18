"""Tables for `adajepa`, the version that keeps learning from the series it scores.

The tests were fixed in the addendum of 2026-12-18 for `adajepa` of results/tsb_more_plan.md before the runs. The
version is trained exactly like `straight`; while a series is scored, every new patch gives one update of the end
of the predictor and of the per-patch encoder. `adajepa [e0]` is the run with zero epochs, which only learns while
it scores. Two-sided Wilcoxon signed-rank test paired by series. The comparisons:

  (A) `adajepa` against the default version `lejepa`, both trained;
  (B) `adajepa` against `adajepa [e0]`;
  (C) `adajepa` against `straight`, the same fitted weights without the adaptation;
  (D) `adajepa [e0]` against `lewm [e0]`, the same untrained weights without the adaptation.

* TSB-AD, VUS-PR, seed 42, on each of the five lists: 20 tests, one Holm correction.
* TSB-AD, VUS-PR, seed 42, on the two pooled sets: 8 tests, one Holm correction, with the 95 % interval that
  resamples the source datasets and then the series within each.
* TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets, a series counting with its mean over the two: (A2),
  (B2), (C2) and (D2), 2 tests each, each a family of its own, with the same interval.
* Small benchmarks, ROC-AUC of `block[pred]` in the three groups: 12 tests, one Holm correction.

A significant test whose mean difference and signed ranks have opposite signs is read as "mixed".

Reads results/tsb/metrics, results/tsb/runs, results/tsb/series_info.csv (benchmarks/tsb_series_info.py) and
results/ts_variants. Writes results/tsb_ada_tables.md, results/tsb_ada_tests.csv and, when
results/tsb_ada_narrative.md is there, results/tsb_ada_report.md (narrative and tables as one document); refreshes
REPORT.md between the ADA markers when it has them.
"""
import os, sys, zlib
import numpy as np, pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
BEFORE = ['lejepa', 'ijepa', 'tsjepa', 'tjepa', 'vjepa', 'vjepa21', 'cjepa', 'sjepa', 'salt', 'vicreg', 'kerjepa',
          'lpjepa', 'lambdajepa', 'lenepa', 'lewm', 'cfjepa', 'ststjepa', 'hepa', 'subjepa', 'straight', 'motionjepa',
          'njepa', 'gmmjepa', 'variational', 'phijepa', 'harjepa', 'scjepa', 'logcosh', 'lindjepa', 'svreg', 'sadl',
          'hitsjepa', 'rejepa', 'madjepa', 'midjepa', 'dpc', 'scorejepa', 'glimpse', 'decjepa', 'strokejepa', 'tdcare',
          'intact-4od-jepa']
assert len(BEFORE) == 42
ADA = 'adajepa'
SHOWN = ['lejepa', 'straight', ADA]   # each has a trained run and one with zero epochs
SCORES = ('pred', 'embed', 'combined')
SEEDS, NEW = (42, 0, 1), (0, 1)
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
POOLS = {'M (200)': ['M-Eva', 'M-Tuning'], 'U (870)': ['U-Eva', 'U-Tuning', 'U-Rest']}
cache = {}


def run(who, trained=True, seed=42):
    """Name of the stored run. `straight` starts from the network of `lewm` and has its scores before training,
    so the zero-epoch run of `straight` is that of `lewm`: the untrained network without adaptation."""
    if who == 'straight' and not trained:
        who = 'lewm'
    return f'{who}_{"trained" if trained else "e0"}_s{seed}_semi'


def label(who, trained=True):
    if trained:
        return who
    return {'straight': 'lewm [e0]'}.get(who, who + ' [e0]')


def table(lst, tag):
    if (lst, tag) not in cache:
        path = os.path.join(R, 'metrics', lst, tag + '.csv')
        cache[lst, tag] = pd.read_csv(path) if os.path.exists(path) else None
    return cache[lst, tag]


index = {lst: pd.Index(sorted(set(table(lst, run('lejepa')).file))) for lst in LISTS}
assert all(len(index[lst]) == n for lst, n in LISTS.items())


def metric(lst, tag, score='pred', col='VUS-PR'):
    d = table(lst, tag)
    if d is None:
        return None
    x = d[d.score == score].drop_duplicates('file', keep='last').set_index('file')[col].astype(float)
    return x.reindex(index[lst]) if set(index[lst]) <= set(x.index) else None


def pooled(lists, tag, score='pred'):
    parts = [metric(lst, tag, score) for lst in lists]
    return None if any(p is None for p in parts) else pd.concat(parts)


def over_seeds(lists, who, trained, seeds, score='pred'):
    """Per series the mean over the seeds; None when a run is missing."""
    parts = [pooled(lists, run(who, trained, s), score) for s in seeds]
    return None if any(p is None for p in parts) else pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def mean(x):
    return 'missing' if x is None else f'{x.mean():.3f}'


def log(lst, tag):
    path = os.path.join(R, 'runs', lst, tag + '.csv')
    return pd.read_csv(path).drop_duplicates('file', keep='last') if os.path.exists(path) else None


DRAWS = 10000


def boot_sources(d):
    """95 % interval of the mean of ``d`` (indexed by file name): the source datasets are drawn with replacement,
    then the series within each drawn source."""
    src = np.array([f.split('_')[1] for f in d.index])
    groups = [d.values[src == s] for s in sorted(set(src))]
    rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(np.round(d.values, 12)).tobytes()))
    S = len(groups)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=DRAWS)   # how often each source is drawn in a draw
    total, n = np.zeros(DRAWS), np.zeros(DRAWS)
    for j, g in enumerate(groups):
        c = counts[:, j]
        k = int(c.sum())
        if k:
            sums = g[rng.integers(0, len(g), (k, len(g)))].sum(axis=1)
            np.add.at(total, np.repeat(np.arange(DRAWS), c), sums)
            n += c * len(g)
    return np.percentile(total / n, [2.5, 97.5])


def rank_sign(d):
    """Sign of the Wilcoxon signed-rank statistic W+ - W-."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = rankdata(np.abs(d))
    return float(np.sign(r[d > 0].sum() - r[d < 0].sum()))


def read(p, d, kind):
    """The reading of a test: ``p`` after Holm, ``d`` the paired differences."""
    if np.isnan(p):
        return 'n/a'
    if p >= 0.05:
        return 'not separated'
    if rank_sign(d) * np.sign(np.mean(d)) < 0:
        return 'mixed'
    up = np.mean(d) > 0
    if kind.startswith('B'):
        return 'training helps' if up else 'training hurts'
    if kind.startswith(('C', 'D')):
        return 'adaptation helps' if up else 'adaptation hurts'
    return 'ahead' if up else 'behind'


def comparisons(get, places, mark=''):
    """The four comparisons of the plan at every place. ``get(who, trained, place)`` gives the values of the
    series there. Returns (kind, A, B label, place, a, b)."""
    pairs = []
    for place in places:
        pairs.append(('A' + mark, ADA, 'the default version `lejepa`, trained', place, get(ADA, True, place),
                      get('lejepa', True, place)))
    for place in places:
        pairs.append(('B' + mark, ADA, '`adajepa [e0]`: zero epochs, with adaptation', place, get(ADA, True, place),
                      get(ADA, False, place)))
    for place in places:
        pairs.append(('C' + mark, ADA, '`straight`: the same fitted weights, no adaptation', place,
                      get(ADA, True, place), get('straight', True, place)))
    for place in places:
        pairs.append(('D' + mark, ADA + ' [e0]', '`lewm [e0]`: the same untrained weights, no adaptation', place,
                      get(ADA, False, place), get('straight', False, place)))
    return pairs


def tests(pairs, value, corr_name, per_kind=False, sources=False):
    """One Holm correction over all ``pairs``, or one per kind of comparison with ``per_kind``."""
    rows = []
    for kind, who, other, place, a, b in pairs:
        row = {'': kind, 'A': f'`{who}`', 'B': other, 'where': place}
        if a is None or b is None:
            rows.append(dict(row, _p=np.nan, _d=None, _span=(np.nan, np.nan)))
            continue
        ok = a.index.intersection(b.index)
        d = (a.loc[ok] - b.loc[ok]).astype(float)
        d = d[d.notna()]
        lo, hi = boot_ci(d.values)
        rows.append(dict(row, series=len(d), **{f'{value} A / B': f'{a.loc[d.index].mean():.3f} / {b.loc[d.index].mean():.3f}',
                                                'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                                                'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}'},
                         _p=signed_rank(d.values), _d=d.values, _span=tuple(boot_sources(d)) if sources else (np.nan, np.nan)))
    t = pd.DataFrame(rows)
    if per_kind:
        adj = np.full(len(t), np.nan)
        for kind in t[''].unique():
            where = (t[''] == kind).values
            adj[where] = holm(t.loc[where, '_p'].values)
    else:
        adj = holm(t['_p'].values)
    t['p'] = t['_p'].map(fmt_p)
    t[corr_name] = [fmt_p(p) for p in adj]
    t['reading'] = [read(p, d, k) for p, d, k in zip(adj, t['_d'], t[''])]
    t['_mean'] = [np.nan if d is None else float(np.mean(d)) for d in t['_d']]
    t['_adj'] = adj
    if sources:
        t['over sources [95 % CI]'] = ['n/a' if np.isnan(lo) else f'[{lo:+.3f}, {hi:+.3f}]' for lo, hi in t['_span']]
        t['robust to sources'] = ['n/a' if np.isnan(lo) else ('yes' if lo > 0 or hi < 0 else 'no') for lo, hi in t['_span']]
    return t


def show(t):
    t = t.drop(columns=[c for c in t.columns if c.startswith('_')]).fillna('')
    t.index = range(1, len(t) + 1); t.index.name = 'test'
    return md(t)


def summary(t, places):
    """One line per comparison: the readings over the places."""
    rows = []
    for (who, kind, other), g in t.groupby(['A', '', 'B'], sort=False):
        got = dict(zip(g['where'], g['reading']))
        counts = g['reading'].value_counts()
        rows.append({'': kind, 'A': who, 'against': other, **{p: got.get(p, '') for p in places},
                     'in all': ', '.join(f'{n} {r}' for r, n in counts.items())})
    return md(pd.DataFrame(rows).set_index(''))


out = []
# ---------------------------------------------------------------- coverage
OWN = [(ADA, True), (ADA, False)]   # the 30 runs
errors = seconds = peak = 0
missing = []
for who, t in OWN:
    for seed in SEEDS:
        for lst in LISTS:
            if metric(lst, run(who, t, seed)) is None:
                missing.append(f'{run(who, t, seed)} on {lst}')
            d = log(lst, run(who, t, seed))
            if d is not None:
                errors += int(d.error.notna().sum())
                seconds += d.fit_s.sum() + d.score_s.sum()
                peak = max(peak, d.gpu_peak_mb.max())
out.append(f'Coverage: the version trained and with zero epochs, both with adaptation, with the seeds 42, 0 and 1 on '
           f'{len(LISTS)} lists ({sum(LISTS.values())} series), 30 runs; '
           + ('every run has every series' if not missing else 'MISSING: ' + ', '.join(missing))
           + f'; series with an error: {errors}; fitting and scoring took {seconds / 3600:.1f} hours in all (the fits '
           f'on shared GPUs, the passes that adapt on one CPU core each); largest GPU memory of a run '
           f'{peak / 1024:.1f} GB.')

# series with a score that is not finite at some timestamps (the evaluation puts NaN at the median of the finite
# scores and infinities at the ends of their range, as for every run of the study)
bad = {}
for who, t in OWN:
    for seed in SEEDS:
        for lst in LISTS:
            d = table(lst, run(who, t, seed))
            if d is not None:
                for name, n in d[(d.score == 'pred') & (d.nonfinite > 0)][['file', 'nonfinite']].values:
                    bad.setdefault((label(who, t), name), []).append(int(n))
if bad:
    rows = [{'run': f'`{who}`', 'series': name, 'seeds with such values': f'{len(ns)} of {len(SEEDS)}',
             'values that are not finite, per run': f'{min(ns)} to {max(ns)}' if min(ns) != max(ns) else str(ns[0])}
            for (who, name), ns in sorted(bad.items())]
    out.append(f'#### Series whose `pred` score is not finite at some timestamps ({len(set(n for _, n in bad))} series; '
               'the evaluation sets such a value to the median of the finite scores of the series)\n\n'
               + md(pd.DataFrame(rows).set_index('run')))
else:
    out.append('No run has a `pred` score that is not finite.')

# ---------------------------------------------------------------- means, seed 42
rows = []
for who in SHOWN:
    for s in SCORES:
        row = {'version': who + (' (default)' if who == 'lejepa' else ''), 'score': f'`{s}`'}
        for lst in LISTS:
            row[lst] = f'{mean(metric(lst, run(who), s))} / {mean(metric(lst, run(who, False), s))}'
        for name, lists in POOLS.items():
            row[name] = f'{mean(pooled(lists, run(who), s))} / {mean(pooled(lists, run(who, False), s))}'
        rows.append(row)
# references of the earlier sections: (label, run, score). They are in no test
REFS = [('no network (raw patches)', 'rawpatch_s42_semi', 'embed'),
        ('default version, score `window`', 'lejepa_trained_s42_semi_win', 'window'),
        ('PyOD `TimeSeriesOD` with `KNN`', 'pyod_TimeSeriesOD-KNN', 'score')]
for name, tag, score in REFS:
    rows.append({'version': name, 'score': '`embed`' if score == 'embed' else ('`window`' if score == 'window' else ''),
                 **{lst: mean(metric(lst, tag, score)) for lst in LISTS},
                 **{pool: mean(pooled(lists, tag, score)) for pool, lists in POOLS.items()}})
out.append('#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled. The rows of '
           '`lejepa` and `straight` are the stored runs; the zero-epoch run of `straight` is that of `lewm`, the '
           'untrained network without adaptation. The three reference rows are from Sections 7.10, 7.16 and 7.14'
           '\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- the 20 tests on the lists, seed 42
t20 = tests(comparisons(lambda who, t, lst: metric(lst, run(who, t)), list(LISTS)), 'VUS-PR', 'p (Holm, 20)')
out.append('#### Seed 42: the readings of the 20 tests of the addendum, per comparison and list (`pred`, VUS-PR; '
           'two-sided Wilcoxon signed-rank over series, Holm over the 20)\n\n' + summary(t20, list(LISTS)))
out.append('#### Seed 42: the 20 tests in full (CI: bootstrap over series)\n\n' + show(t20))

# ---------------------------------------------------------------- the 8 tests on the pooled sets, seed 42
t8 = tests(comparisons(lambda who, t, name: pooled(POOLS[name], run(who, t)), list(POOLS)), 'VUS-PR',
           'p (Holm, 8)', sources=True)
out.append('#### Seed 42: the 8 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 8; first CI: bootstrap '
           'over series, second: over source datasets and the series within each). The same runs as the 20, so a '
           'second reading of them\n\n' + show(t8))

# ---------------------------------------------------------------- the seeds 0 and 1 on the pooled sets
t2 = tests(comparisons(lambda who, t, name: over_seeds(POOLS[name], who, t, NEW), list(POOLS), mark='2'), 'VUS-PR',
           'p (Holm, per family)', per_kind=True, sources=True)
out.append('#### The seeds 0 and 1: the 8 tests on the two pooled sets, a series counting with its mean over the '
           'two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction '
           'each; intervals as above)\n\n' + show(t2))
again = t8[['', 'A', 'where', 'reading']].merge(
    t2.assign(**{'': t2[''].str[0]})[['', 'A', 'where', 'reading', '_mean']], on=['', 'A', 'where'],
    suffixes=(' with seed 42', ' with the seeds 0 and 1'))
again['repeated'] = np.where(again['reading with seed 42'] == again['reading with the seeds 0 and 1'], 'yes', 'no')
again = again.drop(columns=['_mean']).rename(columns={'': 'comparison'})
out.append(f'#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 '
           f'({int((again.repeated == "yes").sum())} of {len(again)} repeated)\n\n' + md(again.set_index('comparison')))

# ---------------------------------------------------------------- means per seed
rows = []
for who in SHOWN:
    for trained in (True, False):
        row = {'run': f'`{label(who, trained)}`' + (' (default)' if who == 'lejepa' and trained else '')}
        for name, lists in POOLS.items():
            got = [pooled(lists, run(who, trained, s)) for s in SEEDS]
            for s, x in zip(SEEDS, got):
                row[f'{name}, seed {s}'] = mean(x)
            row[f'{name}, mean of three'] = 'missing' if any(x is None for x in got) else f'{np.mean([x.mean() for x in got]):.3f}'
        rows.append(row)
out.append('#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed\n\n'
           + md(pd.DataFrame(rows).set_index('run')))

# ---------------------------------------------------------------- place among the 42 versions before it
rows = []
for name_, seeds in (('seed 42', (42,)), ('mean of the seeds 42, 0 and 1', SEEDS)):
    row = {'by': name_}
    for name, lists in POOLS.items():
        means = {}
        for u in BEFORE + [ADA]:
            got = [pooled(lists, run(u, True, s)) for s in seeds]
            if all(x is not None for x in got):
                means[u] = float(np.mean([x.mean() for x in got]))
        order = sorted(means, key=means.get, reverse=True)
        row[name] = (f'{means[ADA]:.3f}, {order.index(ADA) + 1} of {len(order)} (first: {order[0]} '
                     f'{means[order[0]]:.3f}; `lejepa` {order.index("lejepa") + 1}., `straight` '
                     f'{order.index("straight") + 1}.)' if ADA in means else 'missing')
    rows.append(row)
# added after the results were read: the optional score of the version before, which is not among the 43 rows
act = [pooled(POOLS['U (870)'], f'intact-4od-jepa_trained_s{s}_semi_action') for s in SEEDS]
note = ('' if any(x is None for x in act) else
        f". Not among them, because it is not a default score: `intact-4od-jepa` with `pred_score='action'`, "
        f'{act[0].mean():.3f} on the univariate set with seed 42 and {np.mean([x.mean() for x in act]):.3f} as the '
        'mean of the three seeds (Section 7.23)')
out.append('#### Not tested: place of `adajepa` among the 42 trained versions before it and itself, score `pred`, '
           'the two pooled sets (mean VUS-PR, place)' + note + '\n\n' + md(pd.DataFrame(rows).set_index('by')))

# ---------------------------------------------------------------- fitting and scoring time
rows = []
for who, trained in [('lejepa', True), ('straight', True), (ADA, True), (ADA, False)]:
    logs = [d for lst in LISTS for d in [log(lst, run(who, trained))] if d is not None]
    fit, n = sum(d.fit_s.sum() for d in logs), sum(len(d) for d in logs)
    rows.append({'run': f'`{label(who, trained)}`', 'series': n, 'fitting, hours': f'{fit / 3600:.2f}',
                 'scoring, hours': f'{sum(d.score_s.sum() for d in logs) / 3600:.2f}',
                 'both, seconds per series': f'{(fit + sum(d.score_s.sum() for d in logs)) / max(n, 1):.1f}',
                 'largest GPU memory, GB': f'{max((d.gpu_peak_mb.max() for d in logs), default=np.nan) / 1024:.2f}'})
out.append('#### Not tested: time to fit and to score the runs with seed 42 on all five lists (rough figures: '
           'shared GPUs, and many runs at a time on the CPU). For `adajepa` the fit includes the adapting pass over '
           'the training part that gives the threshold, and both passes that adapt run on one CPU core; the other '
           'versions are scored on the GPU\n\n' + md(pd.DataFrame(rows).set_index('run')))

# ---------------------------------------------------------------- (C) per source dataset (seed 42)
COLS = [('lejepa', True), ('straight', True), (ADA, True), ('straight', False), (ADA, False)]
for s, lists in (('M', POOLS['M (200)']), ('U', POOLS['U (870)'])):
    cols = {label(who, t): pooled(lists, run(who, t)) for who, t in COLS}
    if any(c is None for c in cols.values()):
        continue
    d = pd.DataFrame(cols)
    names = list(cols)
    d['dataset'] = d.index.str.split('_').str[1]
    d['diff'] = d[ADA] - d['straight']
    g = d.groupby('dataset')
    t = g[names].mean()
    t.insert(0, 'series', g.size())
    t['(C): adajepa − straight'] = g['diff'].mean()
    t['adajepa / straight better'] = [f'{int((x > 0).sum())} / {int((x < 0).sum())}' for _, x in g['diff']]
    t = t.sort_values('series', ascending=False)
    total = pd.DataFrame({**{c: [d[c].mean()] for c in names}, 'series': [len(d)], '(C): adajepa − straight': [d['diff'].mean()],
                          'adajepa / straight better': [f'{int((d["diff"] > 0).sum())} / {int((d["diff"] < 0).sum())}']},
                         index=['all'])[t.columns]
    t = pd.concat([t, total])
    for c in names:
        t[c] = t[c].map(lambda x: f'{x:.3f}')
    t['(C): adajepa − straight'] = t['(C): adajepa − straight'].map(lambda x: f'{x:+.3f}')
    t.index.name = 'dataset'
    out.append(f'#### Not tested: mean VUS-PR of `pred` per source dataset, seed 42, all {len(d)} '
               f'{"multivariate" if s == "M" else "univariate"} series (the lists pooled)\n\n' + md(t))

# ---------------------------------------------------------------- not in the plan: (C) without one source dataset
# Added after the results were read: the intervals over source datasets include zero for (C) on both sets, and the
# tables per source show one dataset with a large difference on each. It changes no test.
rows = []
for name, lists in POOLS.items():
    for seeds, which in (((42,), 'seed 42'), (NEW, 'the seeds 0 and 1')):
        a, b = over_seeds(lists, ADA, True, seeds), over_seeds(lists, 'straight', True, seeds)
        if a is None or b is None:
            continue
        d = a - b
        src = pd.Series(d.index.str.split('_').str[1], index=d.index)
        share = d.groupby(src).sum().abs().sort_values(ascending=False)
        for source in share.index[:2]:   # the two sources that move the sum most
            rest, out_ = d[src != source], d[src == source]
            rows.append({'set': name, 'seeds': which, '(C) on all series': f'{d.mean():+.3f}', 'left out': source,
                         'its series': len(out_), '(C) on its series': f'{out_.mean():+.3f}',
                         '(C) on the other series': f'{rest.mean():+.3f}',
                         'adajepa / straight better on the others': f'{int((rest > 0).sum())} / {int((rest < 0).sum())}',
                         'p on the others (not corrected)': fmt_p(signed_rank(rest.values))})
if rows:
    out.append('#### Not in the plan, added after the results were read: (C) with one source dataset left out, for '
               'the two source datasets that move the sum of the differences most (`pred`, mean difference in '
               'VUS-PR, `adajepa` minus `straight`; the p-values are of a two-sided Wilcoxon signed-rank test, not '
               'corrected, and belong to no family of the plan)\n\n' + md(pd.DataFrame(rows).set_index('set')))

# ---------------------------------------------------------------- (C) by what a series is like (seed 42)
info_path = os.path.join(R, 'series_info.csv')
if os.path.exists(info_path):
    info = pd.read_csv(info_path).drop_duplicates('file', keep='last').set_index('file')
    # the first two views are named in the addendum; the third was added with this script, before any measure of
    # the version was read
    VIEWS = [('n', 'the length of the series (timestamps)', '{:,.0f}'),
             ('anomaly_share', 'the share of anomalous timestamps', '{:.4f}'),
             ('mean_stretch', 'the mean length of an anomalous stretch (timestamps; not named in the addendum, '
                              'added before any measure was read)', '{:,.0f}')]
    for col, what, f in VIEWS:
        rows = []
        for name, lists in POOLS.items():
            a, b = pooled(lists, run(ADA)), pooled(lists, run('straight'))
            if a is None or b is None:
                continue
            x = info[col].reindex(a.index)
            third = pd.qcut(x.rank(method='first'), 3, labels=['lowest third', 'middle third', 'highest third'])
            for part in third.cat.categories:
                keep = third.index[third == part]
                d = a[keep] - b[keep]
                rows.append({'set': name, 'group': part, 'from': f.format(x[keep].min()), 'to': f.format(x[keep].max()),
                             'series': len(keep), '`straight`': f'{b[keep].mean():.3f}', '`adajepa`': f'{a[keep].mean():.3f}',
                             '(C): adajepa − straight': f'{d.mean():+.3f}',
                             'adajepa / straight better': f'{int((d > 0).sum())} / {int((d < 0).sum())}'})
        if rows:
            out.append(f'#### Not tested: (C) by {what}, in three groups of equal size per set (seed 42, `pred`, '
                       'mean VUS-PR)\n\n' + md(pd.DataFrame(rows).set_index('set')))
else:
    out.append('The views of (C) by what a series is like: results/tsb/series_info.csv IS NOT THERE.')

# ---------------------------------------------------------------- small benchmarks
V = os.path.join(ROOT, 'results', 'ts_variants')
GROUPS = ['synthetic', 'SKAB', 'NAB']
SMALL = {(ADA, True): 'adajepa_trained', (ADA, False): 'adajepa_untrained', ('straight', True): 'straight_trained',
         ('straight', False): 'lewm_untrained'}


def small(who, trained, group, score='block[pred]'):
    path = (os.path.join(ROOT, 'results', f'ts_control_{"trained" if trained else "untrained"}.csv') if who == 'lejepa'
            else os.path.join(V, SMALL[who, trained] + '.csv'))
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d['group'] = d.dataset.str.split('-').str[0]
    d['series'] = np.where(d.group == 'synthetic', d.dataset + '-s' + d.seed.astype(str), d.dataset)
    d['score'] = d.model.str.split('-').str[-1]
    d = d.groupby(['group', 'series', 'score'])['auc'].mean().reset_index()
    x = d[(d.group == group) & (d.score == score)].set_index('series')['auc']
    return x if len(x) else None


if all(small(who, t, 'NAB') is not None for who, t in OWN):
    rows = []
    for who in SHOWN:
        row = {'version': who + (' (default)' if who == 'lejepa' else '')}
        for grp in GROUPS:
            for s in SCORES:
                row[f'{grp} `{s}`'] = f"{mean(small(who, True, grp, f'block[{s}]'))} / {mean(small(who, False, grp, f'block[{s}]'))}"
        rows.append(row)
    out.append('#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero epochs; the '
               'zero-epoch run of `straight` is that of `lewm`\n\n' + md(pd.DataFrame(rows).set_index('version')))
    t12 = tests(comparisons(lambda who, t, grp: small(who, t, grp), GROUPS), 'ROC-AUC', 'p (Holm, 12)')
    out.append('#### Small benchmarks: the readings of the 12 tests of the addendum (`block[pred]`, ROC-AUC; Holm '
               'over the 12)\n\n' + summary(t12, GROUPS))
    out.append('#### Small benchmarks: the 12 tests in full\n\n' + show(t12))
else:
    t12 = None
    out.append('Small benchmarks: NOT ALL RUNS ARE THERE.')

keep = ['', 'A', 'B', 'where', 'series', '_mean', '_p', '_adj', 'reading', 'robust to sources']
frames = [t20.assign(benchmark='TSB-AD lists, seed 42, VUS-PR'), t8.assign(benchmark='TSB-AD pooled, seed 42, VUS-PR'),
          t2.assign(benchmark='TSB-AD pooled, seeds 0 and 1, VUS-PR')]
if t12 is not None:
    frames.append(t12.assign(benchmark='small, ROC-AUC'))
csv = pd.concat(frames).reindex(columns=['benchmark'] + keep).rename(
    columns={'': 'comparison', '_mean': 'mean_difference', '_p': 'p', '_adj': 'p_holm'})
csv.to_csv(os.path.join(ROOT, 'results', 'tsb_ada_tests.csv'), index=False)

text = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'tsb_ada_tables.md'), 'w').write(text)
print(text)
narr = os.path.join(ROOT, 'results', 'tsb_ada_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- ADA:BEGIN -->', '<!-- ADA:END -->'
if os.path.exists(narr):   # the section as a document of its own
    head = '''# `adajepa` on TSB-AD and the small benchmarks

AdaJEPA (arXiv 2606.32026) is a latent world model for control that adapts while it is used: after every step of the
controller, one gradient step on the prediction loss of the five most recent transitions updates the end of the
predictor and of the encoder, and every episode starts from the trained model. The model that the paper adapts is
that of temporal straightening, `straight` in this library. `adajepa` is trained exactly like `straight`; while a
series is scored it reads the windows in the order of time and takes one such update after every new patch. There
are no actions and no planner, and a series has thousands of patches where an episode of the paper has at most 30
steps: nothing here is a result about AdaJEPA. The tests were fixed in the addendum of 2026-12-18 for `adajepa` of
`results/tsb_more_plan.md` before the runs.

| key in the tables | the run | what it is |
|---|---|---|
| `adajepa` | 10 epochs, adaptation while scoring | the version |
| `adajepa [e0]` | zero epochs, adaptation while scoring | the untrained network of `lewm`, which only learns while it scores |
| `straight` | 10 epochs, no adaptation | the same fitted weights, frozen |
| `lewm [e0]` | zero epochs, no adaptation | the same untrained network, frozen |

The default version is `lejepa`.

'''
    open(os.path.join(ROOT, 'results', 'tsb_ada_report.md'), 'w').write(
        head + open(narr).read().strip() + '\n\n' + text.strip() + '\n')
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section refreshed')
