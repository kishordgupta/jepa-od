"""Tables for the three versions of December 2026 (REPORT.md section 7.19): midjepa, dpc, scorejepa.

The tests were fixed in the addendum of 2026-12-10 of results/tsb_more_plan.md before the runs. Default score `pred`,
two-sided Wilcoxon signed-rank test paired by series:

* TSB-AD, VUS-PR, on each of the five lists: (A) each of the three, trained, against the default version, trained;
  (B) against its zero-epoch control; (C) against `lewm`, trained. 45 tests, Holm over the 45.
* Small benchmarks, ROC-AUC of `block[pred]`: the same comparisons in the three groups, 27 tests, Holm over the 27.

A significant test whose mean difference and signed ranks have opposite signs is read as "mixed".

Reads the same files as benchmarks/make_tsb_seven_tables.py. Writes results/tsb_three_tables.md,
results/tsb_three_tests.csv and results/tsb_three_report.md (narrative and tables as one document), and refreshes
REPORT.md between the THREE markers.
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
THREE = ['midjepa', 'dpc', 'scorejepa']
ALL = OLD + SEVEN + THREE
# references of the earlier sections: (label, run, score)
REFS = [('no network (raw patches)', 'rawpatch_s42_semi', 'embed'),
        ('default version, score `window`', 'lejepa_trained_s42_semi_win', 'window'),
        ('PyOD `TimeSeriesOD` with `KNN`', 'pyod_TimeSeriesOD-KNN', 'score')]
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
for v in THREE:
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
missing = [f'{v} {lst} {"trained" if t else "untrained"}' for v in THREE for lst in LISTS for t in (True, False)
           if metric(lst, run(v, t)) is None]
out.append(f'Coverage: the three versions, trained and with zero epochs (each has its own network), '
           f'on {len(LISTS)} lists ({sum(LISTS.values())} series); '
           + ('every run has every series' if not missing else 'MISSING: ' + ', '.join(missing))
           + f'; series with an error: {errors}; fitting and scoring took {seconds / 3600:.1f} hours in all; largest '
           f'GPU memory of a run {peak / 1024:.1f} GB.')

# means per list
rows = []
for v in ['lejepa', 'lewm'] + THREE:
    for s in SCORES:
        row = {'version': v + (' (default)' if v == 'lejepa' else ''), 'score': f'`{s}`'}
        for lst in LISTS:
            row[lst] = f'{mean(metric(lst, run(v), s))} / {mean(metric(lst, run(v, False), s))}'
        for name, lists in POOLS.items():
            row[name] = f'{mean(pooled(lists, run(v), s))} / {mean(pooled(lists, run(v, False), s))}'
        rows.append(row)
for label, tag, score in REFS:
    rows.append({'version': label, 'score': '`embed`' if score == 'embed' else ('`window`' if score == 'window' else ''),
                 **{lst: mean(metric(lst, tag, score)) for lst in LISTS},
                 **{name: mean(pooled(lists, tag, score)) for name, lists in POOLS.items()}})
out.append('#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and '
           '`lewm` are from Sections 7.9 to 7.11, the three reference rows from Sections 7.10, 7.16 and 7.14\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

# the 90 tests
pairs = []
for v in THREE:
    for lst in LISTS:
        pairs.append(('A', v, 'the default version `lejepa`, trained', lst, metric(lst, run(v)),
                      metric(lst, run('lejepa'))))
for v in THREE:
    for lst in LISTS:
        pairs.append(('B', v, 'its zero-epoch control', lst, metric(lst, run(v)), metric(lst, run(v, False))))
for v in THREE:
    for lst in LISTS:
        pairs.append(('C', v, '`lewm`, trained', lst, metric(lst, run(v)), metric(lst, run('lewm'))))
t45 = tests(pairs, 'VUS-PR', 'p (Holm, 45)')
out.append('#### The readings of the 45 tests of the addendum, per version and list (trained, `pred`, VUS-PR; '
           'two-sided Wilcoxon signed-rank over series, Holm over the 45)\n\n' + summary(t45, list(LISTS)))
out.append('#### The 45 tests in full (CI: bootstrap over series)\n\n' + show(t45))

# place among the 37
rows = []
for v in THREE:
    row = {'version': f'`{v}`'}
    for lst in LISTS:
        means = {u: metric(lst, run(u)).mean() for u in ALL if metric(lst, run(u)) is not None}
        order = sorted(means, key=means.get, reverse=True)
        row[lst] = f'{means[v]:.3f}, {order.index(v) + 1} of {len(order)}' if v in order else 'missing'
    for name, lists in POOLS.items():
        means = {u: pooled(lists, run(u)).mean() for u in ALL if pooled(lists, run(u)) is not None}
        order = sorted(means, key=means.get, reverse=True)
        row[name] = f'{means[v]:.3f}, {order.index(v) + 1} of {len(order)}' if v in order else 'missing'
    rows.append(row)
for label, who in (('first of the 37', None), ('the default version `lejepa`', 'lejepa'), ('`lewm`', 'lewm')):
    extra = {'version': label}
    for name, getter in [(lst, lambda u, lst=lst: metric(lst, run(u))) for lst in LISTS] + \
                        [(name, lambda u, lists=lists: pooled(lists, run(u))) for name, lists in POOLS.items()]:
        means = {u: getter(u).mean() for u in ALL if getter(u) is not None}
        order = sorted(means, key=means.get, reverse=True)
        extra[name] = (f'{order[0]} {means[order[0]]:.3f}' if who is None
                       else f'{means[who]:.3f}, {order.index(who) + 1} of {len(order)}')
    rows.append(extra)
out.append('#### Not tested: place of each version among the 37 trained versions, score `pred` (mean VUS-PR, place)'
           '\n\n' + md(pd.DataFrame(rows).set_index('version')))

# fitting time
rows = []
for v in ['lejepa', 'lewm'] + THREE:
    sec = sum(d.fit_s.sum() for lst in LISTS for d in [log(lst, run(v))] if d is not None)
    n = sum(len(d) for lst in LISTS for d in [log(lst, run(v))] if d is not None)
    score_sec = sum(d.score_s.sum() for lst in LISTS for d in [log(lst, run(v))] if d is not None)
    mem = max((d.gpu_peak_mb.max() for lst in LISTS for d in [log(lst, run(v))] if d is not None), default=np.nan)
    rows.append({'version': f'`{v}`', 'series': n, 'fitting, hours': f'{sec / 3600:.2f}',
                 'seconds per series': f'{sec / max(n, 1):.1f}', 'scoring, hours': f'{score_sec / 3600:.2f}',
                 'largest GPU memory, GB': f'{mem / 1024:.2f}'})
ref = float(rows[0]['fitting, hours']) or np.nan
for r in rows:
    r['relative to lejepa'] = f"{float(r['fitting, hours']) / ref:.2f}"
out.append('#### Not tested: time to fit and to score the trained runs on all five lists (shared GPUs, so rough figures)\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

# per source dataset (not in the plan)
for s, lists in (('M', ['M-Eva', 'M-Tuning']), ('U', ['U-Eva', 'U-Tuning', 'U-Rest'])):
    shown = ['lejepa', 'lewm'] + THREE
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


have = all(small(v, t, 'NAB') is not None for v in THREE for t in (True, False))
if have:
    rows = []
    for v in ['lejepa', 'lewm'] + THREE:
        row = {'version': v + (' (default)' if v == 'lejepa' else '')}
        for grp in GROUPS:
            for s in SCORES:
                a, b = small(v, True, grp, f'block[{s}]'), small(v, False, grp, f'block[{s}]')
                row[f'{grp} `{s}`'] = f'{mean(a)} / {mean(b)}'
        rows.append(row)
    out.append('#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch '
               'control\n\n' + md(pd.DataFrame(rows).set_index('version')))
    pairs = []
    for v in THREE:
        for grp in GROUPS:
            pairs.append(('A', v, 'the default version `lejepa`, trained', grp, small(v, True, grp),
                          small('lejepa', True, grp)))
    for v in THREE:
        for grp in GROUPS:
            pairs.append(('B', v, 'its zero-epoch control', grp, small(v, True, grp), small(v, False, grp)))
    for v in THREE:
        for grp in GROUPS:
            pairs.append(('C', v, '`lewm`, trained', grp, small(v, True, grp), small('lewm', True, grp)))
    t27 = tests(pairs, 'ROC-AUC', 'p (Holm, 27)')
    out.append('#### Small benchmarks: the readings of the 27 tests of the addendum (trained, `block[pred]`, '
               'ROC-AUC; Holm over the 27)\n\n' + summary(t27, GROUPS))
    out.append('#### Small benchmarks: the 27 tests in full\n\n' + show(t27))
else:
    t27 = None
    out.append('Small benchmarks: NOT ALL RUNS ARE THERE.')

keep = ['', 'A', 'B', 'where', 'series', '_mean', '_p', '_adj', 'reading']
frames = [t45.assign(benchmark='TSB-AD, VUS-PR')] + ([t27.assign(benchmark='small, ROC-AUC')] if t27 is not None else [])
csv = pd.concat(frames)[['benchmark'] + keep].rename(columns={'': 'comparison', '_mean': 'mean_difference',
                                                             '_p': 'p', '_adj': 'p_holm'})
csv.to_csv(os.path.join(ROOT, 'results', 'tsb_three_tests.csv'), index=False)

text = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', 'tsb_three_tables.md'), 'w').write(text)
print(text)
narr = os.path.join(ROOT, 'results', 'tsb_three_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- THREE:BEGIN -->', '<!-- THREE:END -->'
if os.path.exists(narr):   # the section as a document of its own
    head = '''# Three further JEPA versions on TSB-AD and the small benchmarks: `midjepa`, `dpc`, `scorejepa`

This is Section 7.19 of `REPORT.md` as a document of its own. Section 4.13 of the report says for each version what
is the paper's and what is ours; the tests were fixed in the addendum of 2026-12-10 of `results/tsb_more_plan.md`
before the runs.

| `variant` | paper | what trains the network | `pred` score |
|---|---|---|---|
| `midjepa` | Mid-JEPA, arXiv 2612.03235, without its action heads | the embedding of the middle patch of an interval is predicted from those of its two ends, recursively; SIGReg | squared error of the predicted embedding of every patch but the first and the last of a window |
| `dpc` | Denoising Predictive Coding, arXiv 2612.07941, forecasting case | a denoiser estimates the latent of a patch from a noised copy and the clean latents before it; the encoder learns through the clean context only | squared error of the estimate from pure noise |
| `scorejepa` | "Planning as Likelihood Evaluation" (its S-JEPA), arXiv 2611.39990, without actions and language | a conditional denoiser of the target representation of the next patches; EMA targets, a variance hinge | the paper's energy of the observed next patch at two noise levels |

All three papers train on videos with actions; here a patch takes the place of a frame and there are no actions. The
default version is `lejepa`; `lewm` predicts the next embedding by regression on the same per-patch encoder. A
zero-epoch control is the same network without training.

'''
    open(os.path.join(ROOT, 'results', 'tsb_three_report.md'), 'w').write(
        head + open(narr).read().strip() + '\n\n' + text.strip() + '\n')
if os.path.exists(narr) and B in rep and E in rep:
    block = open(narr).read().strip() + '\n\n' + text.strip()
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + block + '\n\n' + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section 7.19 refreshed')
