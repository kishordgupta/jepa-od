"""Tables for the seven versions of 0.7.0 (REPORT.md section 7.18).

The tests were fixed in the addendum of 2026-12-06 of results/tsb_more_plan.md before the runs. Default score `pred`,
two-sided Wilcoxon signed-rank test paired by series:

* TSB-AD, VUS-PR, on each of the five lists: (A) each of the seven, trained, against the default version, trained;
  (B) against its zero-epoch control; (C) the four that change `lewm`, trained, against `lewm`, trained. 90 tests, Holm
  over the 90.
* Small benchmarks, ROC-AUC of `block[pred]`: the same comparisons in the three groups, 54 tests, Holm over the 54.

A significant test whose mean difference and signed ranks have opposite signs is read as "mixed".

Reads the same files as benchmarks/make_tsb_more_tables.py. Writes results/tsb_seven_tables.md and
results/tsb_seven_tests.csv, and refreshes REPORT.md between the SEVEN markers.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
OLD = ['lejepa', 'ijepa', 'tsjepa', 'tjepa', 'vjepa', 'vjepa21', 'cjepa', 'sjepa', 'salt', 'vicreg', 'kerjepa',
       'lpjepa', 'lambdajepa', 'lenepa', 'lewm', 'cfjepa', 'ststjepa', 'hepa', 'subjepa', 'straight', 'motionjepa',
       'njepa', 'gmmjepa', 'variational', 'phijepa', 'harjepa', 'scjepa']
SEVEN = ['logcosh', 'lindjepa', 'svreg', 'sadl', 'hitsjepa', 'rejepa', 'madjepa']
ON_LEWM = ['logcosh', 'lindjepa', 'svreg', 'sadl']     # the versions that change `lewm` (comparison C)
ALL = OLD + SEVEN
CONTROL = {'subjepa': 'lewm', 'straight': 'lewm', 'motionjepa': 'lewm', 'logcosh': 'lewm'}
SCORES = ('pred', 'embed', 'combined')
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
POOLS = {'M (200)': ['M-Eva', 'M-Tuning'], 'U (870)': ['U-Eva', 'U-Tuning', 'U-Rest']}
cache = {}


def run(version, trained=True):
    if not trained:
        version = CONTROL.get(version, version)
    return f'{version}_{"trained" if trained else "e0"}_s42_semi'


def table(lst, tag):
    if (lst, tag) not in cache:
        path = os.path.join(R, 'metrics', lst, tag + '.csv')
        cache[lst, tag] = pd.read_csv(path) if os.path.exists(path) else None
    return cache[lst, tag]


index = {lst: pd.Index(sorted(set(table(lst, run('lejepa')).file))) for lst in LISTS}


def metric(lst, tag, score='pred', col='VUS-PR'):
    d = table(lst, tag)
    if d is None:
        return None
    x = d[d.score == score].drop_duplicates('file').set_index('file')[col].astype(float)
    return x.reindex(index[lst]) if set(index[lst]) <= set(x.index) else None


def pooled(lists, tag, score='pred'):
    parts = [metric(lst, tag, score) for lst in lists]
    return None if any(p is None for p in parts) else pd.concat(parts)


def mean(x):
    return 'missing' if x is None else f'{x.mean():.3f}'


def log(lst, tag):
    path = os.path.join(R, 'runs', lst, tag + '.csv')
    return pd.read_csv(path).drop_duplicates('file', keep='last') if os.path.exists(path) else None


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
    if kind == 'B':
        return 'training helps' if up else 'training hurts'
    return 'ahead' if up else 'behind'


def tests(pairs, value, corr_name):
    """``pairs``: (kind, version, other label, place, a, b). One Holm correction over all of them."""
    rows = []
    for kind, v, other, place, a, b in pairs:
        row = {'': kind, 'A': f'`{v}`', 'B': other, 'where': place}
        if a is None or b is None:
            rows.append(dict(row, _p=np.nan, _d=None))
            continue
        ok = a.index.intersection(b.index)
        d = (a.loc[ok] - b.loc[ok]).astype(float)
        lo, hi = boot_ci(d.values)
        rows.append(dict(row, series=len(d), **{f'{value} A / B': f'{a.loc[ok].mean():.3f} / {b.loc[ok].mean():.3f}',
                                                'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                                                'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}'},
                         _p=signed_rank(d), _d=d.values))
    t = pd.DataFrame(rows)
    adj = holm(t['_p'].values)
    t['p'] = t['_p'].map(fmt_p)
    t[corr_name] = [fmt_p(p) for p in adj]
    t['reading'] = [read(p, d, k) for p, d, k in zip(adj, t['_d'], t[''])]
    t['_mean'] = [np.nan if d is None else float(np.mean(d)) for d in t['_d']]
    t['_adj'] = adj
    return t


def show(t):
    t = t.drop(columns=[c for c in t.columns if c.startswith('_')]).fillna('')
    t.index = range(1, len(t) + 1); t.index.name = 'test'
    return md(t)


def summary(t, places):
    """One line per version and comparison: the readings over the places."""
    rows = []
    for (v, kind, other), g in t.groupby(['A', '', 'B'], sort=False):
        got = dict(zip(g['where'], g['reading']))
        counts = g['reading'].value_counts()
        rows.append({'version': v, 'against': other,
                     **{p: got.get(p, '') for p in places},
                     'in all': ', '.join(f'{n} {r}' for r, n in counts.items())})
    return md(pd.DataFrame(rows).set_index('version'))


out = []
errors = seconds = peak = 0
per_version = {}
for v in SEVEN:
    sec = 0.0
    for lst in LISTS:
        for t in (True, False):
            if not t and v in CONTROL:
                continue
            d = log(lst, run(v, t))
            if d is not None:
                errors += int(d.error.notna().sum())
                seconds += d.fit_s.sum() + d.score_s.sum()
                peak = max(peak, d.gpu_peak_mb.max())
                if t:
                    sec += d.fit_s.sum()
    per_version[v] = sec
missing = [f'{v} {lst} {"trained" if t else "untrained"}' for v in SEVEN for lst in LISTS for t in (True, False)
           if metric(lst, run(v, t)) is None]
out.append(f'Coverage: the seven versions, trained and with zero epochs (`logcosh` shares the zero-epoch control of '
           f'`lewm`), on {len(LISTS)} lists ({sum(LISTS.values())} series); '
           + ('every run has every series' if not missing else 'MISSING: ' + ', '.join(missing))
           + f'; series with an error: {errors}; fitting and scoring took {seconds / 3600:.1f} hours in all; largest '
           f'GPU memory of a run {peak / 1024:.1f} GB.')

# means per list
rows = []
for v in ['lejepa', 'lewm'] + SEVEN:
    for s in SCORES:
        row = {'version': v + (' (default)' if v == 'lejepa' else ''), 'score': f'`{s}`'}
        for lst in LISTS:
            row[lst] = f'{mean(metric(lst, run(v), s))} / {mean(metric(lst, run(v, False), s))}'
        for name, lists in POOLS.items():
            row[name] = f'{mean(pooled(lists, run(v), s))} / {mean(pooled(lists, run(v, False), s))}'
        rows.append(row)
rows.append({'version': 'no network (raw patches)', 'score': '`embed`',
             **{lst: mean(metric(lst, 'rawpatch_s42_semi', 'embed')) for lst in LISTS},
             **{name: mean(pooled(lists, 'rawpatch_s42_semi', 'embed')) for name, lists in POOLS.items()}})
out.append('#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled (`logcosh` shares the '
           'zero-epoch control of `lewm`); the rows of `lejepa` and `lewm` are from Sections 7.9 to 7.11\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

# the 90 tests
pairs = []
for v in SEVEN:
    for lst in LISTS:
        pairs.append(('A', v, 'the default version `lejepa`, trained', lst, metric(lst, run(v)),
                      metric(lst, run('lejepa'))))
for v in SEVEN:
    for lst in LISTS:
        pairs.append(('B', v, 'its zero-epoch control', lst, metric(lst, run(v)), metric(lst, run(v, False))))
for v in ON_LEWM:
    for lst in LISTS:
        pairs.append(('C', v, '`lewm`, trained', lst, metric(lst, run(v)), metric(lst, run('lewm'))))
t90 = tests(pairs, 'VUS-PR', 'p (Holm, 90)')
out.append('#### The readings of the 90 tests of the addendum, per version and list (trained, `pred`, VUS-PR; '
           'two-sided Wilcoxon signed-rank over series, Holm over the 90)\n\n' + summary(t90, list(LISTS)))
out.append('#### The 90 tests in full (CI: bootstrap over series)\n\n' + show(t90))

# place among the 34
rows = []
for v in SEVEN:
    row = {'version': f'`{v}`'}
    for lst in LISTS:
        means = {u: metric(lst, run(u)).mean() for u in ALL if metric(lst, run(u)) is not None}
        order = sorted(means, key=means.get, reverse=True)
        row[lst] = f'{means[v]:.3f}, {order.index(v) + 1} of {len(order)}' if v in order else 'missing'
    rows.append(row)
first = {'version': 'first of the 34'}
for lst in LISTS:
    means = {u: metric(lst, run(u)).mean() for u in ALL if metric(lst, run(u)) is not None}
    best = max(means, key=means.get)
    first[lst] = f'{best} {means[best]:.3f}'
rows.append(first)
out.append('#### Not tested: place of each version among the 34 trained versions, score `pred` (mean VUS-PR, place)'
           '\n\n' + md(pd.DataFrame(rows).set_index('version')))

# fitting time
rows = []
for v in ['lejepa', 'lewm'] + SEVEN:
    sec = sum(d.fit_s.sum() for lst in LISTS for d in [log(lst, run(v))] if d is not None)
    n = sum(len(d) for lst in LISTS for d in [log(lst, run(v))] if d is not None)
    rows.append({'version': f'`{v}`', 'series': n, 'fitting, hours': f'{sec / 3600:.2f}',
                 'seconds per series': f'{sec / max(n, 1):.1f}'})
ref = float(rows[0]['fitting, hours']) or np.nan
for r in rows:
    r['relative to lejepa'] = f"{float(r['fitting, hours']) / ref:.2f}"
out.append('#### Not tested: time to fit the trained runs on all five lists (shared GPUs, so a rough figure)\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

# per source dataset (not in the plan)
for s, lists in (('M', ['M-Eva', 'M-Tuning']), ('U', ['U-Eva', 'U-Tuning', 'U-Rest'])):
    shown = ['lejepa', 'lewm'] + SEVEN
    cols = {v: pooled(lists, run(v)) for v in shown}
    if any(c is None for c in cols.values()):
        continue
    d = pd.DataFrame(cols)
    d['dataset'] = d.index.str.split('_').str[1]
    g = d.groupby('dataset')
    t = g[shown].mean()
    t.insert(0, 'series', g.size())
    t = t.sort_values('series', ascending=False)
    total = pd.DataFrame({**{v: [d[v].mean()] for v in shown}, 'series': [len(d)]}, index=['all'])[t.columns]
    t = pd.concat([t, total])
    best = t[shown].astype(float).idxmax(axis=1)
    for v in shown:
        t[v] = t[v].map(lambda x: f'{x:.3f}')
    t['highest'] = best
    t.index.name = 'dataset'
    out.append(f'#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all {len(d)} '
               f'{"multivariate" if s == "M" else "univariate"} series (the lists pooled)\n\n' + md(t))

# small benchmarks
V = os.path.join(ROOT, 'results', 'ts_variants')
GROUPS = ['synthetic', 'SKAB', 'NAB']


def small(version, trained, group, score='block[pred]'):
    kind = 'trained' if trained else 'untrained'
    if not trained:
        version = CONTROL.get(version, version)
    path = (os.path.join(ROOT, 'results', f'ts_control_{kind}.csv') if version == 'lejepa'
            else os.path.join(V, f'{version}_{kind}.csv'))
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d['group'] = d.dataset.str.split('-').str[0]
    d['series'] = np.where(d.group == 'synthetic', d.dataset + '-s' + d.seed.astype(str), d.dataset)
    d['score'] = d.model.str.split('-').str[-1]
    d = d.groupby(['group', 'series', 'score'])['auc'].mean().reset_index()
    x = d[(d.group == group) & (d.score == score)].set_index('series')['auc']
    return x if len(x) else None


have = all(small(v, t, 'NAB') is not None for v in SEVEN for t in (True, False))
if have:
    rows = []
    for v in ['lejepa', 'lewm'] + SEVEN:
        row = {'version': v + (' (default)' if v == 'lejepa' else '')}
        for grp in GROUPS:
            for s in SCORES:
                a, b = small(v, True, grp, f'block[{s}]'), small(v, False, grp, f'block[{s}]')
                row[f'{grp} `{s}`'] = f'{mean(a)} / {mean(b)}'
        rows.append(row)
    out.append('#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch '
               'control\n\n' + md(pd.DataFrame(rows).set_index('version')))
    pairs = []
    for v in SEVEN:
        for grp in GROUPS:
            pairs.append(('A', v, 'the default version `lejepa`, trained', grp, small(v, True, grp),
                          small('lejepa', True, grp)))
    for v in SEVEN:
        for grp in GROUPS:
            pairs.append(('B', v, 'its zero-epoch control', grp, small(v, True, grp), small(v, False, grp)))
    for v in ON_LEWM:
        for grp in GROUPS:
            pairs.append(('C', v, '`lewm`, trained', grp, small(v, True, grp), small('lewm', True, grp)))
    t54 = tests(pairs, 'ROC-AUC', 'p (Holm, 54)')
    out.append('#### Small benchmarks: the readings of the 54 tests of the addendum (trained, `block[pred]`, '
               'ROC-AUC; Holm over the 54)\n\n' + summary(t54, GROUPS))
    out.append('#### Small benchmarks: the 54 tests in full\n\n' + show(t54))
else:
    t54 = None
    out.append('Small benchmarks: NOT ALL RUNS ARE THERE.')

keep = ['', 'A', 'B', 'where', 'series', '_mean', '_p', '_adj', 'reading']
frames = [t90.assign(benchmark='TSB-AD, VUS-PR')] + ([t54.assign(benchmark='small, ROC-AUC')] if t54 is not None else [])
csv = pd.concat(frames)[['benchmark'] + keep].rename(columns={'': 'comparison', '_mean': 'mean_difference',
                                                             '_p': 'p', '_adj': 'p_holm'})
csv.to_csv(os.path.join(ROOT, 'results', 'tsb_seven_tests.csv'), index=False)

text = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'tsb_seven_tables.md'), 'w').write(text)
print(text)
narr = os.path.join(ROOT, 'results', 'tsb_seven_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- SEVEN:BEGIN -->', '<!-- SEVEN:END -->'
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section 7.18 refreshed')
