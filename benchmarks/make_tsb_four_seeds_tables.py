"""Tables for the addendum of 2026-12-15 to results/tsb_seeds_plan.md: the four versions added after that plan
(glimpse, decjepa, strokejepa, tdcare) with the seeds 0 and 1 on all of TSB-AD.

Written before any of these runs was evaluated. Same measure, value of a series, sets, test, reading and interval as
benchmarks/make_tsb_seeds_tables.py, whose helper functions are repeated here:

* (A2) each of the four, trained, against the default version, trained: 8 tests, Holm over the 8.
* (B2) each of the four, trained, against its zero-epoch control with the same seeds: 8 tests, Holm over the 8.

Without a test: the same on seed 42 alone; Holm over (A) and (A2) and over (B) and (B2) together; the means with each
seed; places and rank correlations among the 41 versions.

Writes results/tsb_four_seeds_tables.md, tsb_four_seeds_tests.csv and tsb_four_seeds_means.csv (the last two with the
columns of tsb_seeds_tests.csv and tsb_seeds_means.csv). To try it: --seeds 42,42 --out <a scratch folder>.
"""
import argparse, os, sys, zlib
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='0,1', help='the new seeds (to try the script: 42,42)')
ap.add_argument('--out', default=None, help='folder for the output files; default: results/')
args = ap.parse_args()
NEW = [int(s) for s in args.seeds.split(',')]
OLD = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
OUT = args.out or os.path.join(ROOT, 'results')
FOUR = ['glimpse', 'decjepa', 'strokejepa', 'tdcare']
CONTROL = {'tdcare': 'lewm'}
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
SETS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
DRAWS = 10000
cache = {}


def tag(version, trained, seed):
    if not trained:
        version = CONTROL.get(version, version)
    return f'{version}_{"trained" if trained else "e0"}_s{seed}_semi'


def metric(lst, run, score='pred', col='VUS-PR'):
    if (lst, run) not in cache:
        cache[lst, run] = pd.read_csv(os.path.join(R, 'metrics', lst, run + '.csv'))
    d = cache[lst, run]
    x = d[d.score == score].drop_duplicates('file', keep='last').set_index('file')[col].astype(float)
    return x.reindex(index[lst])


index = {}
for _l in LISTS:
    index[_l] = pd.Index(sorted(set(pd.read_csv(os.path.join(R, 'metrics', _l, tag('lejepa', True, OLD) + '.csv')).file)))
assert all(len(index[lst]) == n for lst, n in LISTS.items())


def series(where, version, trained, seed, score='pred'):
    return pd.concat([metric(lst, tag(version, trained, seed), score) for lst in SETS.get(where, [where])])


def value(where, version, trained, seeds):
    """Per series the mean over the seeds; NaN when one of them is missing."""
    return pd.concat([series(where, version, trained, s) for s in seeds], axis=1).mean(axis=1, skipna=False)


def source(name):
    return name.split('_')[1]


def boot_sources(d):
    """95 % interval of the mean of ``d`` (indexed by file name): the source datasets are drawn with replacement,
    then the series within each drawn source."""
    src = np.array([source(f) for f in d.index])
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


def compare(a, b):
    ok = a.notna() & b.notna()
    out = dict(series=int(ok.sum()), left_out=int((~ok).sum()))
    if not ok.any():
        return dict(out, mean_a=np.nan, mean_b=np.nan, diff=np.nan, lo=np.nan, hi=np.nan, better=0, worse=0, p=np.nan,
                    wsign=0.0)
    d = a[ok] - b[ok]
    lo, hi = boot_sources(d)
    return dict(out, mean_a=float(a[ok].mean()), mean_b=float(b[ok].mean()), diff=float(d.mean()), lo=float(lo),
                hi=float(hi), better=int((d > 0).sum()), worse=int((d < 0).sum()), p=float(signed_rank(d.values)),
                wsign=rank_sign(d.values))


def reading(p, diff, wsign, kind):
    if np.isnan(p):
        return 'n/a'
    if p >= 0.05:
        return 'not separated'
    if wsign * np.sign(diff) < 0:
        return 'mixed'
    if kind == 'B':
        return 'training helps' if diff > 0 else 'training hurts'
    return 'ahead' if diff > 0 else 'behind'


def family(seeds):
    rows = []
    for kind in 'AB':
        for where in SETS:
            for v in FOUR:
                a = value(where, v, True, seeds)
                b = value(where, 'lejepa', True, seeds) if kind == 'A' else value(where, v, False, seeds)
                rows.append(dict(test=kind, version=v, set=where, **compare(a, b)))
    t = pd.DataFrame(rows)
    t['p_holm'] = np.nan
    for kind in 'AB':
        t.loc[t.test == kind, 'p_holm'] = holm(t.loc[t.test == kind, 'p'].values)
    t['reading'] = [reading(p, d, w, k) for p, d, w, k in zip(t.p_holm, t['diff'], t.wsign, t.test)]
    t['robust'] = (t.lo > 0) | (t.hi < 0)
    return t


new, old = family(NEW), family([OLD])
key = ['test', 'version', 'set']
both = new.merge(old[key + ['diff', 'p_holm', 'reading', 'robust']], on=key, suffixes=('', '_s42'))
both['repeated'] = both.reading == both.reading_s42
both['read_before'] = False
# the correction over the tests of the 37 and these together
first = pd.read_csv(os.path.join(ROOT, 'results', 'tsb_seeds_tests.csv'))
changes = []
both['p_holm_together'] = np.nan
for kind in 'AB':
    f, g = first[first.test == kind], both[both.test == kind]
    adj = holm(np.concatenate([f.p.values, g.p.values]))
    both.loc[g.index, 'p_holm_together'] = adj[len(f):]
    for row, p in list(zip(f.itertuples(), adj[:len(f)])) + list(zip(g.itertuples(), adj[len(f):])):
        now = reading(p, row.diff, row.wsign, kind)
        if now != row.reading:
            changes.append(f'{kind} {row.version} {row.set}: {row.reading} -> {now}')
both.to_csv(os.path.join(OUT, 'tsb_four_seeds_tests.csv'), index=False)

rows = []
for where in list(SETS) + list(LISTS):
    for v in FOUR:
        for trained in (True, False):
            row = dict(where=where, version=v, run='trained' if trained else 'untrained')
            for s in dict.fromkeys([OLD] + NEW):
                x = series(where, v, trained, s)
                row[f'seed {s}'] = float(x.mean()) if x.notna().all() else np.nan
                row[f'series seed {s}'] = int(x.notna().sum())
            x = value(where, v, trained, NEW)
            row['mean of the new seeds'] = float(x.mean()) if x.notna().all() else np.nan
            x = value(where, v, trained, [OLD] + NEW)
            row['mean of the three seeds'] = float(x.mean()) if x.notna().all() else np.nan
            rows.append(row)
means = pd.DataFrame(rows)
means.to_csv(os.path.join(OUT, 'tsb_four_seeds_means.csv'), index=False)

NAME = {'M': 'multivariate (200 series)', 'U': 'univariate (870 series)'}
out = [f'# Four further versions with the seeds {NEW[0]} and {NEW[1]}: tables\n',
       'Made by `benchmarks/make_tsb_four_seeds_tables.py` from `results/tsb/metrics/`. The tests are those of the '
       'addendum of 2026-12-15 to `results/tsb_seeds_plan.md`. VUS-PR of the score `pred`.\n']
for kind, title in (('A', 'against the default version, trained'), ('B', 'against the zero-epoch control')):
    s = both[both.test == kind]
    out.append(f'## ({kind}2) The four, trained, {title}: 8 tests\n')
    out.append(md(pd.DataFrame({
        'version': [f'`{v}`' for v in s.version], 'set': s.set.values, 'mean A / B': [f'{a:.3f} / {b:.3f}' for a, b in zip(s.mean_a, s.mean_b)],
        'difference [95 % over sources]': [f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]' for d, lo, hi in zip(s['diff'], s.lo, s.hi)],
        'better / worse': [f'{a} / {b}' for a, b in zip(s.better, s.worse)], 'p (Holm, 8)': [fmt_p(p) for p in s.p_holm],
        'reading': s.reading.values, 'robust to sources': ['yes' if r else 'no' for r in s.robust],
        'seed 42: difference, reading': [f'{d:+.3f}, {r}' for d, r in zip(s.diff_s42, s.reading_s42)],
    }).set_index('version')) + '\n')
out.append(f'{int(both.repeated.sum())} of the 16 readings are those of the same tests on seed 42 alone. With one Holm '
           'correction over (A) and (A2) together (80 tests) and over (B) and (B2) together (82), '
           + ('no reading of either plan changes.' if not changes else 'these readings change: ' + '; '.join(changes) + '.') + '\n')
m37 = pd.read_csv(os.path.join(ROOT, 'results', 'tsb_seeds_means.csv'))
if NEW == [0, 1]:
    allm = pd.concat([m37, means], ignore_index=True)
    for where in SETS:
        t = allm[(allm['where'] == where) & (allm.run == 'trained')].set_index('version')
        assert len(t) == 41
        place = t['mean of the three seeds'].rank(ascending=False, method='min').astype(int)
        rho = spearmanr(t['seed 42'], t['mean of the new seeds'])[0], spearmanr(t['seed 0'], t['seed 1'])[0]
        out.append(f'## Means with each seed, {NAME[where]}\n')
        out.append(md(pd.DataFrame({'version': [f'`{v}`' for v in FOUR + ['lejepa']],
                                    **{c: [f'{t.loc[v, c]:.3f}' for v in FOUR + ['lejepa']]
                                       for c in ('seed 42', 'seed 0', 'seed 1', 'mean of the three seeds')},
                                    'place of 41': [int(place[v]) for v in FOUR + ['lejepa']]}).set_index('version')) + '\n')
        out.append(f'Rank correlation of the 41 means: {rho[0]:.3f} between seed 42 and the mean of the new seeds, '
                   f'{rho[1]:.3f} between the seeds 0 and 1.\n')
text = '\n'.join(out)
open(os.path.join(OUT, 'tsb_four_seeds_tables.md'), 'w').write(text)
print(text)
