"""Tables for the four versions from papers of the second half of December 2026: `rewm`, `migreg`, `apjepa` and
`phasejepa`.

The tests were fixed in the addendum of 2026-12-24 of results/tsb_more_plan.md before the runs. `phasejepa` is read in
two ways: with its default `pred` score (the prediction error) and with the score of its paper
(`variant_params={'pred_score': 'paper'}`, the rows marked [paper]), so there are five readings. Two-sided Wilcoxon
signed-rank test paired by series. The comparisons:

  (A) each reading, trained, against the default version `lejepa`, trained;
  (B) each reading, trained, against its zero-epoch control (`lewm` with zero epochs for `rewm` and `migreg`);
  (C) each reading, trained, against `lewm`, trained;
  (C') `migreg` against `subjepa`, trained;
  (D) `phasejepa [paper]` against `phasejepa`, both trained.

* TSB-AD, VUS-PR, seed 42, on each of the five lists: 85 tests, one Holm correction.
* TSB-AD, VUS-PR, seed 42, on the two pooled sets: 34 tests, one Holm correction, with the 95 % interval that
  resamples the source datasets and then the series within each.
* TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets, a series counting with its mean over the two: (A2) 10,
  (B2) 10, (C2) with (C'2) 12 and (D2) 2 tests, each a family of its own, with the same interval.
* Small benchmarks, ROC-AUC of `block[pred]` in the three groups: 51 tests, one Holm correction.

A significant test whose mean difference and signed ranks have opposite signs is read as "mixed".

Reads results/tsb/metrics, results/tsb/runs and results/ts_variants. Writes results/tsb_late_tables.md,
results/tsb_late_tests.csv and, when results/tsb_late_narrative.md is there, results/tsb_late_report.md
(narrative and tables as one document); refreshes REPORT.md between the LATE markers when it has them.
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
          'intact-4od-jepa', 'adajepa']
assert len(BEFORE) == 43
VERSIONS = ['rewm', 'migreg', 'apjepa', 'phasejepa']
PAPER = 'phasejepa [paper]'
READINGS = VERSIONS + [PAPER]
LEWM_NET = ('rewm', 'migreg', 'subjepa')   # they start from the network of `lewm`: its zero-epoch control is theirs
SHOWN = ['lejepa', 'lewm', 'subjepa'] + READINGS
SCORES = ('pred', 'embed', 'combined')
SEEDS, NEW = (42, 0, 1), (0, 1)
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
POOLS = {'M (200)': ['M-Eva', 'M-Tuning'], 'U (870)': ['U-Eva', 'U-Tuning', 'U-Rest']}
PAPER_M = 0.167   # what the paper of PhaseJEPA reports on the 200 multivariate series, under its own protocol
cache = {}


def run(who, trained=True, seed=42):
    """Name of the stored run. `rewm` and `migreg` (and `subjepa`) start from the network of `lewm` and have its
    scores before training, so their zero-epoch control is the run of `lewm`."""
    kind = 'trained' if trained else 'e0'
    if who in LEWM_NET and not trained:
        who = 'lewm'
    if who == PAPER:
        return f'phasejepa_{kind}_s{seed}_semi_paper'
    return f'{who}_{kind}_s{seed}_semi'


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
    return 'ahead' if up else 'behind'


def comparisons(get, places, mark=''):
    """The 17 comparisons of the plan at every place. ``get(who, trained, place)`` gives the values of the series
    there. Returns (kind, A, B label, place, a, b)."""
    pairs = []
    for who in READINGS:
        for place in places:
            pairs.append(('A' + mark, who, 'the default version `lejepa`, trained', place, get(who, True, place),
                          get('lejepa', True, place)))
    for who in READINGS:
        other = 'its zero-epoch control' + (' (that of `lewm`)' if who in LEWM_NET else '')
        for place in places:
            pairs.append(('B' + mark, who, other, place, get(who, True, place), get(who, False, place)))
    for who in READINGS:
        for place in places:
            pairs.append(('C' + mark, who, '`lewm`, trained', place, get(who, True, place), get('lewm', True, place)))
    for place in places:
        pairs.append(("C'" + mark, 'migreg', '`subjepa`, trained', place, get('migreg', True, place),
                      get('subjepa', True, place)))
    for place in places:
        pairs.append(('D' + mark, PAPER, 'the default score of `phasejepa`, trained', place, get(PAPER, True, place),
                      get('phasejepa', True, place)))
    return pairs


def tests(pairs, value, corr_name, per_kind=False, sources=False):
    """One Holm correction over all ``pairs``, or one per family with ``per_kind``: (C') belongs to the family of (C)."""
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
        family = t[''].str.replace("'", '')
        adj = np.full(len(t), np.nan)
        for kind in family.unique():
            where = (family == kind).values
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
    """One line per reading and comparison: the readings over the places."""
    rows = []
    for (who, kind, other), g in t.groupby(['A', '', 'B'], sort=False):
        got = dict(zip(g['where'], g['reading']))
        counts = g['reading'].value_counts()
        rows.append({'version': who, '': kind, 'against': other, **{p: got.get(p, '') for p in places},
                     'in all': ', '.join(f'{n} {r}' for r, n in counts.items())})
    return md(pd.DataFrame(rows).set_index('version'))


out = []
# ---------------------------------------------------------------- coverage
OWN = [(who, True) for who in READINGS] + [('apjepa', False), ('phasejepa', False), (PAPER, False)]   # 8 runs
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
out.append(f'Coverage: the four versions trained, `apjepa` and `phasejepa` with zero epochs, and `phasejepa` with the '
           f"paper's score trained and with zero epochs, with the seeds 42, 0 and 1 on {len(LISTS)} lists "
           f'({sum(LISTS.values())} series), {len(OWN) * len(SEEDS) * len(LISTS)} runs; '
           + ('every run has every series' if not missing else 'MISSING: ' + ', '.join(missing))
           + f'; series with an error: {errors}; fitting and scoring took {seconds / 3600:.1f} hours in all; largest '
           f'GPU memory of a run {peak / 1024:.1f} GB.')

# series whose `pred` score had values that are not finite (the evaluation puts NaN at the median of the finite
# scores and infinities at the ends of their range, as for every run of the study)
bad = {}
for who, t in OWN:
    for seed in SEEDS:
        for lst in LISTS:
            d = table(lst, run(who, t, seed))
            if d is not None:
                for name, n in d[(d.score == 'pred') & (d.nonfinite > 0)][['file', 'nonfinite']].values:
                    bad.setdefault((who, name), []).append(int(n))
if bad:
    rows = [{'reading': f'`{who}`', 'series': name, 'runs with such values': f'{len(ns)} of {sum(1 for w, t in OWN if w == who) * len(SEEDS)}',
             'values that are not finite, per run': f'{min(ns)} to {max(ns)}' if min(ns) != max(ns) else str(ns[0])}
            for (who, name), ns in sorted(bad.items())]
    out.append(f'#### Series whose `pred` score is not finite at some timestamps ({len(set(n for _, n in bad))} series; '
               'the evaluation sets such a value to the median of the finite scores of the series)\n\n'
               + md(pd.DataFrame(rows).set_index('reading')))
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
# references of the earlier sections: (label, run, score); they are in no test
REFS = [('no network (raw patches)', 'rawpatch_s42_semi', 'embed'),
        ('default version, score `window`', 'lejepa_trained_s42_semi_win', 'window'),
        ('PyOD `TimeSeriesOD` with `KNN`', 'pyod_TimeSeriesOD-KNN', 'score')]
for label, tag, score in REFS:
    rows.append({'version': label, 'score': '`embed`' if score == 'embed' else ('`window`' if score == 'window' else ''),
                 **{lst: mean(metric(lst, tag, score)) for lst in LISTS},
                 **{name: mean(pooled(lists, tag, score)) for name, lists in POOLS.items()}})
gaps = [(pooled(lists, run('phasejepa', True, s), 'embed'), pooled(lists, run(PAPER, True, s), 'embed'))
        for lists in POOLS.values() for s in SEEDS]
gap = max((float((a - b).abs().max()) for a, b in gaps if a is not None and b is not None), default=np.nan)
out.append('#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of '
           '`lejepa`, `lewm` and `subjepa` are the stored runs, the three reference rows are from Sections 7.10, 7.16 '
           'and 7.14. The two readings of `phasejepa` are one network after the same training, fitted in two runs: '
           f'over all series and the three seeds their `embed` measures differ by at most {gap:.4f}'
           '\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- the 85 tests on the lists, seed 42
t85 = tests(comparisons(lambda who, t, lst: metric(lst, run(who, t)), list(LISTS)), 'VUS-PR', 'p (Holm, 85)')
out.append('#### Seed 42: the readings of the 85 tests of the addendum, per comparison and list (`pred`, VUS-PR; '
           'two-sided Wilcoxon signed-rank over series, Holm over the 85)\n\n' + summary(t85, list(LISTS)))
out.append('#### Seed 42: the 85 tests in full (CI: bootstrap over series)\n\n' + show(t85))

# ---------------------------------------------------------------- the 34 tests on the pooled sets, seed 42
t34 = tests(comparisons(lambda who, t, name: pooled(POOLS[name], run(who, t)), list(POOLS)), 'VUS-PR',
            'p (Holm, 34)', sources=True)
out.append('#### Seed 42: the 34 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 34; first CI: bootstrap '
           'over series, second: over source datasets and the series within each). The same runs as the 85, so a '
           'second reading of them\n\n' + show(t34))

# ---------------------------------------------------------------- the seeds 0 and 1 on the pooled sets
t2 = tests(comparisons(lambda who, t, name: over_seeds(POOLS[name], who, t, NEW), list(POOLS), mark='2'), 'VUS-PR',
           'p (Holm, per family)', per_kind=True, sources=True)
out.append('#### The seeds 0 and 1: the 34 tests on the two pooled sets, a series counting with its mean over the '
           "two seeds (`pred`, VUS-PR; (A2), (B2), (C2) with (C'2), and (D2) are families of their own with a Holm "
           'correction each; intervals as above)\n\n' + show(t2))
again = t34[['', 'A', 'B', 'where', 'reading']].merge(
    t2.assign(**{'': t2[''].str[:-1]})[['', 'A', 'where', 'reading', '_mean']], on=['', 'A', 'where'],
    suffixes=(' with seed 42', ' with the seeds 0 and 1'))
again['repeated'] = np.where(again['reading with seed 42'] == again['reading with the seeds 0 and 1'], 'yes', 'no')
again = again.drop(columns=['_mean']).rename(columns={'': 'comparison', 'A': 'version', 'B': 'against'})
out.append(f'#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 '
           f'({int((again.repeated == "yes").sum())} of {len(again)} repeated)\n\n' + md(again.set_index('comparison')))

# ---------------------------------------------------------------- means per seed
rows = []
for who in SHOWN:
    for trained in (True, False):
        row = {'version': who + (' (default)' if who == 'lejepa' else ''), 'run': 'trained' if trained else 'zero epochs'}
        for name, lists in POOLS.items():
            got = [pooled(lists, run(who, trained, s)) for s in SEEDS]
            for s, x in zip(SEEDS, got):
                row[f'{name}, seed {s}'] = mean(x)
            row[f'{name}, mean of three'] = 'missing' if any(x is None for x in got) else f'{np.mean([x.mean() for x in got]):.3f}'
        rows.append(row)
out.append('#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- the paper's own number
got = [pooled(POOLS['M (200)'], run(PAPER, True, s)) for s in SEEDS]
if all(x is not None for x in got):
    out.append(f"Not tested: `phasejepa [paper]` has a mean VUS-PR of {got[0].mean():.3f} on the 200 multivariate "
               f'series with seed 42 and {np.mean([x.mean() for x in got]):.3f} over the three seeds. The paper of '
               f'PhaseJEPA reports {PAPER_M:.3f} there for its own score. The two are not comparable as numbers: the '
               'paper trains for 1,000 updates on stretches of 16 timestamps with its own encoder, and its way of '
               'putting the two terms of the score together is not known.')

# ---------------------------------------------------------------- place among the 43 versions before them
rows = []
for label, seeds in (('seed 42', (42,)), ('mean of the seeds 42, 0 and 1', SEEDS)):
    for who in READINGS:
        row = {'version': f'`{who}`', 'by': label}
        for name, lists in POOLS.items():
            means = {}
            for u in BEFORE + [who]:
                got = [pooled(lists, run(u, True, s)) for s in seeds]
                if all(x is not None for x in got):
                    means[u] = float(np.mean([x.mean() for x in got]))
            order = sorted(means, key=means.get, reverse=True)
            row[name] = (f'{means[who]:.3f}, {order.index(who) + 1} of {len(order)} (first: {order[0]} '
                         f'{means[order[0]]:.3f}; `lejepa` {order.index("lejepa") + 1}., `lewm` {order.index("lewm") + 1}.)'
                         if who in means else 'missing')
        rows.append(row)
out.append('#### Not tested: place of each reading among the 43 trained versions before it and itself, score '
           '`pred`, the two pooled sets (mean VUS-PR, place)\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- fitting time
rows = []
for who in SHOWN:
    logs = [d for lst in LISTS for d in [log(lst, run(who))] if d is not None]
    sec, n = sum(d.fit_s.sum() for d in logs), sum(len(d) for d in logs)
    rows.append({'version': f'`{who}`', 'series': n, 'fitting, hours': f'{sec / 3600:.2f}',
                 'seconds per series': f'{sec / max(n, 1):.1f}',
                 'scoring, hours': f'{sum(d.score_s.sum() for d in logs) / 3600:.2f}',
                 'largest GPU memory, GB': f'{max((d.gpu_peak_mb.max() for d in logs), default=np.nan) / 1024:.2f}'})
ref = float(rows[0]['fitting, hours']) or np.nan
for r in rows:
    r['relative to lejepa'] = f"{float(r['fitting, hours']) / ref:.2f}"
out.append('#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, '
           'so rough figures)\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- per source dataset (seed 42)
for s, lists in (('M', POOLS['M (200)']), ('U', POOLS['U (870)'])):
    cols = {who: pooled(lists, run(who)) for who in SHOWN}
    if any(c is None for c in cols.values()):
        continue
    d = pd.DataFrame(cols)
    d['dataset'] = d.index.str.split('_').str[1]
    g = d.groupby('dataset')
    t = g[SHOWN].mean()
    t.insert(0, 'series', g.size())
    t = t.sort_values('series', ascending=False)
    total = pd.DataFrame({**{who: [d[who].mean()] for who in SHOWN}, 'series': [len(d)]}, index=['all'])[t.columns]
    t = pd.concat([t, total])
    best = t[SHOWN].astype(float).idxmax(axis=1)
    for who in SHOWN:
        t[who] = t[who].map(lambda x: f'{x:.3f}')
    t['highest'] = best
    t.index.name = 'dataset'
    out.append(f'#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all {len(d)} '
               f'{"multivariate" if s == "M" else "univariate"} series (the lists pooled)\n\n' + md(t))

# ---------------------------------------------------------------- small benchmarks
V = os.path.join(ROOT, 'results', 'ts_variants')
GROUPS = ['synthetic', 'SKAB', 'NAB']
SMALL = {('rewm', True): 'rewm_trained', ('rewm', False): 'lewm_untrained',
         ('migreg', True): 'migreg_trained', ('migreg', False): 'lewm_untrained',
         ('apjepa', True): 'apjepa_trained', ('apjepa', False): 'apjepa_untrained',
         ('phasejepa', True): 'phasejepa_trained', ('phasejepa', False): 'phasejepa_untrained',
         (PAPER, True): 'phasejepa_paper', (PAPER, False): 'phasejepa_paper0',
         ('lewm', True): 'lewm_trained', ('lewm', False): 'lewm_untrained',
         ('subjepa', True): 'subjepa_trained', ('subjepa', False): 'lewm_untrained'}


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
    out.append('#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch '
               'control\n\n' + md(pd.DataFrame(rows).set_index('version')))
    t51 = tests(comparisons(lambda who, t, grp: small(who, t, grp), GROUPS), 'ROC-AUC', 'p (Holm, 51)')
    out.append('#### Small benchmarks: the readings of the 51 tests of the addendum (`block[pred]`, ROC-AUC; Holm '
               'over the 51)\n\n' + summary(t51, GROUPS))
    out.append('#### Small benchmarks: the 51 tests in full\n\n' + show(t51))
else:
    t51 = None
    out.append('Small benchmarks: NOT ALL RUNS ARE THERE.')

keep = ['', 'A', 'B', 'where', 'series', '_mean', '_p', '_adj', 'reading', 'robust to sources']
frames = [t85.assign(benchmark='TSB-AD lists, seed 42, VUS-PR'), t34.assign(benchmark='TSB-AD pooled, seed 42, VUS-PR'),
          t2.assign(benchmark='TSB-AD pooled, seeds 0 and 1, VUS-PR')]
if t51 is not None:
    frames.append(t51.assign(benchmark='small, ROC-AUC'))
csv = pd.concat(frames).reindex(columns=['benchmark'] + keep).rename(
    columns={'': 'comparison', '_mean': 'mean_difference', '_p': 'p', '_adj': 'p_holm'})
csv.to_csv(os.path.join(ROOT, 'results', 'tsb_late_tests.csv'), index=False)

text = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'tsb_late_tables.md'), 'w').write(text)
print(text)
narr = os.path.join(ROOT, 'results', 'tsb_late_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- LATE:BEGIN -->', '<!-- LATE:END -->'
if os.path.exists(narr):   # the section as a document of its own
    head = '''# `rewm`, `migreg`, `apjepa` and `phasejepa` on TSB-AD and the small benchmarks

Four versions from papers of the second half of December 2026, each written from its paper with the parts for
actions and planning left out. The tests were fixed in the addendum of 2026-12-24 of `results/tsb_more_plan.md`
before the runs; that addendum also says what was seen of the four before, and that the loss of `apjepa` and of
`phasejepa` was changed after diagnostics on synthetic series.

| key in the tables | paper | what it does |
|---|---|---|
| `rewm` | ReWorldModel, arXiv 2612.34388 | `lewm` whose predictor also learns to predict the previous patch |
| `migreg` | MIGReg, arXiv 2612.32733 | `lewm` with SIGReg replaced by a Gaussian test in subspaces that do not overlap |
| `apjepa` | AP-JEPA with PairSIGReg, arXiv 2612.24874 | no predictor network: every coordinate is predicted from the same coordinate of the patch before it, with a coefficient in closed form |
| `phasejepa` | PhaseJEPA, arXiv 2612.26644 | complex latents for every channel; the predictor is a rotation by learned frequencies; `pred` is the prediction error |
| `phasejepa [paper]` | the same network and training | `pred_score='paper'`: the prediction error plus the squared norm of the latent, the anomaly score of the paper |

The default version is `lejepa`; `lewm` is the version that `rewm` and `migreg` change, and `subjepa` the one that
MIGReg sets out to improve. A zero-epoch control is the same network without training; `rewm` and `migreg` have
that of `lewm`.

'''
    open(os.path.join(ROOT, 'results', 'tsb_late_report.md'), 'w').write(
        head + open(narr).read().strip() + '\n\n' + text.strip() + '\n')
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section refreshed')
