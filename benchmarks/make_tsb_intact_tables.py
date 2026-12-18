"""Tables for `intact-4od-jepa`, INTACT carried over to series without actions.

The tests were fixed in the addendum of 2026-12-18 of results/tsb_more_plan.md before the runs. The version is read
in two ways: with its default `pred` score (the next-embedding error) and with the score of its operator
(`variant_params={'pred_score': 'action'}`, the rows marked [action]). Two-sided Wilcoxon signed-rank test paired by
series. The comparisons:

  (A) trained, against the default version `lejepa`, trained;
  (B) trained, against its zero-epoch control (`lewm` with zero epochs for the default score; its own for [action]);
  (C) trained, against `lewm`, trained;
  (D) [action] against the default score of the version, both trained.

* TSB-AD, VUS-PR, seed 42, on each of the five lists: 35 tests, one Holm correction.
* TSB-AD, VUS-PR, seed 42, on the two pooled sets: 14 tests, one Holm correction, with the 95 % interval that
  resamples the source datasets and then the series within each.
* TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets, a series counting with its mean over the two: (A2) 4,
  (B2) 4, (C2) 4 and (D2) 2 tests, each a family of its own, with the same interval.
* Small benchmarks, ROC-AUC of `block[pred]` in the three groups: 21 tests, one Holm correction.

A significant test whose mean difference and signed ranks have opposite signs is read as "mixed".

Reads results/tsb/metrics, results/tsb/runs and results/ts_variants. Writes results/tsb_intact_tables.md,
results/tsb_intact_tests.csv and, when results/tsb_intact_narrative.md is there, results/tsb_intact_report.md
(narrative and tables as one document); refreshes REPORT.md between the INTACT markers when it has them.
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
          'hitsjepa', 'rejepa', 'madjepa', 'midjepa', 'dpc', 'scorejepa', 'glimpse', 'decjepa', 'strokejepa', 'tdcare']
assert len(BEFORE) == 41
NAME = 'intact-4od-jepa'
LATENT, ACTION = NAME, NAME + ' [action]'
SUFFIX = {LATENT: '', ACTION: '_action'}   # what the name of a run of the reading ends in
SHOWN = ['lejepa', 'lewm', LATENT, ACTION]
SCORES = ('pred', 'embed', 'combined')
SEEDS, NEW = (42, 0, 1), (0, 1)
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
POOLS = {'M (200)': ['M-Eva', 'M-Tuning'], 'U (870)': ['U-Eva', 'U-Tuning', 'U-Rest']}
cache = {}


def run(who, trained=True, seed=42):
    """Name of the stored run. With its default score the version starts from the network of `lewm` and has the
    scores of `lewm` before training, so that zero-epoch control is the run of `lewm`."""
    kind = 'trained' if trained else 'e0'
    if who == LATENT and not trained:
        who = 'lewm'
    if who in SUFFIX:
        return f'{NAME}_{kind}_s{seed}_semi{SUFFIX[who]}'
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
    """The seven comparisons of the plan at every place. ``get(who, trained, place)`` gives the values of the
    series there. Returns (kind, A, B label, place, a, b)."""
    pairs = []
    for who in (LATENT, ACTION):
        for place in places:
            pairs.append(('A' + mark, who, 'the default version `lejepa`, trained', place, get(who, True, place),
                          get('lejepa', True, place)))
    for who in (LATENT, ACTION):
        other = 'its zero-epoch control' + (' (that of `lewm`)' if who == LATENT else '')
        for place in places:
            pairs.append(('B' + mark, who, other, place, get(who, True, place), get(who, False, place)))
    for who in (LATENT, ACTION):
        for place in places:
            pairs.append(('C' + mark, who, '`lewm`, trained', place, get(who, True, place), get('lewm', True, place)))
    for place in places:
        pairs.append(('D' + mark, ACTION, 'the default score of the version, trained', place, get(ACTION, True, place),
                      get(LATENT, True, place)))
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
OWN = [(who, t) for who in (LATENT, ACTION) for t in (True, False) if not (who == LATENT and not t)]   # the 45 runs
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
out.append(f'Coverage: the version trained, trained with the score `action`, and with zero epochs and the score '
           f'`action`, with the seeds 42, 0 and 1 on {len(LISTS)} lists ({sum(LISTS.values())} series), 45 runs; '
           + ('every run has every series' if not missing else 'MISSING: ' + ', '.join(missing))
           + f'; series with an error: {errors}; fitting and scoring took {seconds / 3600:.1f} hours in all; largest '
           f'GPU memory of a run {peak / 1024:.1f} GB.')

# series whose `pred` score had values that are not finite (the evaluation puts NaN at the median of the finite
# scores and infinities at the ends of their range, as for every run of the study). Added after the runs, when the
# run records showed such values; it changes no test.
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
# references of the earlier sections: (label, run, score). Added after the results were read; they change no test
REFS = [('no network (raw patches)', 'rawpatch_s42_semi', 'embed'),
        ('default version, score `window`', 'lejepa_trained_s42_semi_win', 'window'),
        ('PyOD `TimeSeriesOD` with `KNN`', 'pyod_TimeSeriesOD-KNN', 'score')]
for label, tag, score in REFS:
    rows.append({'version': label, 'score': '`embed`' if score == 'embed' else ('`window`' if score == 'window' else ''),
                 **{lst: mean(metric(lst, tag, score)) for lst in LISTS},
                 **{name: mean(pooled(lists, tag, score)) for name, lists in POOLS.items()}})
gaps = [(pooled(lists, run(LATENT, True, s), 'embed'), pooled(lists, run(ACTION, True, s), 'embed'))
        for lists in POOLS.values() for s in SEEDS]
gap = max((float((a - b).abs().max()) for a, b in gaps if a is not None and b is not None), default=np.nan)
out.append('#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of '
           '`lejepa` and `lewm` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The two readings of the version are one network after the same '
           f'training, fitted in two runs: over all series and the three seeds their `embed` measures differ by at most {gap:.4f}'
           '\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- the 35 tests on the lists, seed 42
t35 = tests(comparisons(lambda who, t, lst: metric(lst, run(who, t)), list(LISTS)), 'VUS-PR', 'p (Holm, 35)')
out.append('#### Seed 42: the readings of the 35 tests of the addendum, per comparison and list (`pred`, VUS-PR; '
           'two-sided Wilcoxon signed-rank over series, Holm over the 35)\n\n' + summary(t35, list(LISTS)))
out.append('#### Seed 42: the 35 tests in full (CI: bootstrap over series)\n\n' + show(t35))

# ---------------------------------------------------------------- the 14 tests on the pooled sets, seed 42
t14 = tests(comparisons(lambda who, t, name: pooled(POOLS[name], run(who, t)), list(POOLS)), 'VUS-PR',
            'p (Holm, 14)', sources=True)
out.append('#### Seed 42: the 14 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 14; first CI: bootstrap '
           'over series, second: over source datasets and the series within each). The same runs as the 35, so a '
           'second reading of them\n\n' + show(t14))

# ---------------------------------------------------------------- the seeds 0 and 1 on the pooled sets
t2 = tests(comparisons(lambda who, t, name: over_seeds(POOLS[name], who, t, NEW), list(POOLS), mark='2'), 'VUS-PR',
           'p (Holm, per family)', per_kind=True, sources=True)
out.append('#### The seeds 0 and 1: the 14 tests on the two pooled sets, a series counting with its mean over the '
           'two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction '
           'each; intervals as above)\n\n' + show(t2))
again = t14[['', 'A', 'where', 'reading']].merge(
    t2.assign(**{'': t2[''].str[0]})[['', 'A', 'where', 'reading', '_mean']], on=['', 'A', 'where'],
    suffixes=(' with seed 42', ' with the seeds 0 and 1'))
again['repeated'] = np.where(again['reading with seed 42'] == again['reading with the seeds 0 and 1'], 'yes', 'no')
again = again.drop(columns=['_mean']).rename(columns={'': 'comparison', 'A': 'version'})
out.append(f'#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 '
           f'({int((again.repeated == "yes").sum())} of {len(again)} repeated)\n\n' + md(again.set_index('comparison')))

# ---------------------------------------------------------------- not in the plan: the series with such scores
BAD = sorted(set(name for _, name in bad))
if BAD:
    rows = []
    M = POOLS['M (200)']
    for seeds, label in (((42,), 'seed 42'), (NEW, 'the seeds 0 and 1')):
        for trained in (True, False):
            a, b = over_seeds(M, ACTION, trained, seeds), over_seeds(M, LATENT, trained, seeds)
            c = over_seeds(M, 'lewm', trained, seeds)
            keep = [i for i in a.index if i not in BAD]
            rows.append({'seeds': label, 'run': 'trained' if trained else 'zero epochs',
                         f'[action], the {len(BAD)} series': f'{a.loc[BAD].mean():.3f}',
                         f'default score, the {len(BAD)} series': f'{b.loc[BAD].mean():.3f}',
                         f'[action], the other {len(keep)}': f'{a.loc[keep].mean():.3f}',
                         f'default score, the other {len(keep)}': f'{b.loc[keep].mean():.3f}',
                         f'`lewm`, the other {len(keep)}': f'{c.loc[keep].mean():.3f}'})
    out.append(f'#### Not in the plan: mean VUS-PR of `pred` on the {len(BAD)} multivariate series where the score '
               '`action` is not finite at some timestamps, and on the other multivariate series\n\n'
               + md(pd.DataFrame(rows).set_index('seeds')))
    # exploratory: the same runs after the score was made finite (results/tsb_more_plan.md, note of 2026-12-18)
    FIN = lambda trained, seed: f'{NAME}_{"trained" if trained else "e0"}_s{seed}_semi_action_finite'
    if all(metric(lst, FIN(t, s)) is not None for lst in M for t in (True, False) for s in SEEDS):
        rows, changed, left = [], set(), 0
        for seed in SEEDS:
            for trained in (True, False):
                a, b = pooled(M, run(ACTION, trained, seed)), pooled(M, FIN(trained, seed))
                changed |= set(a.index[(a - b).abs() > 1e-9])
                left += int(sum((table(lst, FIN(trained, seed)).query("score == 'pred'").nonfinite > 0).sum() for lst in M))
                rows.append({'seed': seed, 'run': 'trained' if trained else 'zero epochs',
                             f'as planned, the {len(BAD)} series': f'{a.loc[BAD].mean():.3f}',
                             f'finite, the {len(BAD)} series': f'{b.loc[BAD].mean():.3f}',
                             'as planned, all 200': f'{a.mean():.3f}', 'finite, all 200': f'{b.mean():.3f}',
                             'series whose measure differs': int(((a - b).abs() > 1e-9).sum())})
        out.append('#### Exploratory, after the results were read: the multivariate runs with the score `action` '
                   'repeated after that score was made finite (a patch at which the operator overflows now gets a '
                   f'large finite score). Mean VUS-PR of `pred`; {len(changed)} series differ in some run, of which '
                   f'{len(changed & set(BAD))} are among the {len(BAD)}; series with a score that is not finite in '
                   f'the repeated runs: {left}\n\n' + md(pd.DataFrame(rows).set_index('seed')))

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

# ---------------------------------------------------------------- place among the 41 versions before it
rows = []
for label, seeds in (('seed 42', (42,)), ('mean of the seeds 42, 0 and 1', SEEDS)):
    for who in (LATENT, ACTION):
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
out.append('#### Not tested: place of each reading among the 41 trained versions before it and itself, score '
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
SMALL = {(LATENT, True): f'{NAME}_trained', (LATENT, False): 'lewm_untrained', (ACTION, True): f'{NAME}_action',
         (ACTION, False): f'{NAME}_action0', ('lewm', True): 'lewm_trained', ('lewm', False): 'lewm_untrained'}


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
    t21 = tests(comparisons(lambda who, t, grp: small(who, t, grp), GROUPS), 'ROC-AUC', 'p (Holm, 21)')
    out.append('#### Small benchmarks: the readings of the 21 tests of the addendum (`block[pred]`, ROC-AUC; Holm '
               'over the 21)\n\n' + summary(t21, GROUPS))
    out.append('#### Small benchmarks: the 21 tests in full\n\n' + show(t21))
else:
    t21 = None
    out.append('Small benchmarks: NOT ALL RUNS ARE THERE.')

keep = ['', 'A', 'B', 'where', 'series', '_mean', '_p', '_adj', 'reading', 'robust to sources']
frames = [t35.assign(benchmark='TSB-AD lists, seed 42, VUS-PR'), t14.assign(benchmark='TSB-AD pooled, seed 42, VUS-PR'),
          t2.assign(benchmark='TSB-AD pooled, seeds 0 and 1, VUS-PR')]
if t21 is not None:
    frames.append(t21.assign(benchmark='small, ROC-AUC'))
csv = pd.concat(frames).reindex(columns=['benchmark'] + keep).rename(
    columns={'': 'comparison', '_mean': 'mean_difference', '_p': 'p', '_adj': 'p_holm'})
csv.to_csv(os.path.join(ROOT, 'results', 'tsb_intact_tests.csv'), index=False)

text = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'tsb_intact_tables.md'), 'w').write(text)
print(text)
narr = os.path.join(ROOT, 'results', 'tsb_intact_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- INTACT:BEGIN -->', '<!-- INTACT:END -->'
if os.path.exists(narr):   # the section as a document of its own
    head = '''# `intact-4od-jepa` on TSB-AD and the small benchmarks

INTACT (arXiv 2607.26056) is a world model for robot control: to the two terms of LeWorldModel it adds one operator
that gives a Gaussian law of the action from the embedding of a frame and a move in latent space, to the next frame
or to the last frame of the clip. Everything it adds is trained on recorded actions. A series has none, so in
`intact-4od-jepa` the change of the series from one patch to the next stands in for the action. That is this
library's choice and the paper did not test it: nothing here is a result about INTACT. The tests were fixed in the
addendum of 2026-12-18 of `results/tsb_more_plan.md` before the runs.

| key in the tables | `variant_params` | the `pred` score |
|---|---|---|
| `intact-4od-jepa` | none | the next-embedding error, as for `lewm` |
| `intact-4od-jepa [action]` | `pred_score='action'` | the negative log-likelihood of the observed change under the operator, called with the move that the predictor expects |

The two are the same network after the same training. The default version is `lejepa`; `lewm` is the version that
this one extends. A zero-epoch control is the same network without training; with its default score the version
has that of `lewm`.

'''
    open(os.path.join(ROOT, 'results', 'tsb_intact_report.md'), 'w').write(
        head + open(narr).read().strip() + '\n\n' + text.strip() + '\n')
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section refreshed')
