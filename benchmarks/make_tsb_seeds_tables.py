"""Tables for results/tsb_seeds_plan.md: all 37 versions with the seeds 0 and 1 on all of TSB-AD.

Written on 2026-12-11 while the runs of the plan were going and before any of their measures was computed; tried on
the stored runs of seed 42 only (``--seeds 42,42 --out <a scratch folder>``).

Tests fixed in the plan. Measure: VUS-PR of the default score `pred`. Value of a series: the mean of its two runs
with the seeds 0 and 1. Sets: the 200 multivariate and the 870 univariate series. Two-sided Wilcoxon signed-rank test
on the differences that are not zero, paired by series.

* (A) each of the 36 other versions, trained, against the default version, trained: 72 tests, Holm over the 72.
* (B) each of the 37 versions, trained, against its zero-epoch control with the same seeds: 74 tests, Holm over the 74.

Reading: ahead / behind (training helps / hurts for B) when the corrected p is below 0.05, by the sign of the mean
difference; "mixed" when the signed ranks have the other sign; otherwise not separated. The 95 % interval resamples
the source datasets (the second field of the file name) and then the series within each, 10 000 draws; a difference
is "robust to sources" when the interval excludes zero. A series without a value for one of the seeds is left out of
that test and named.

Without a test, as the plan defines them: the same tests on seed 42 alone and how many of their readings are
repeated; rank correlations of the 37 means between seeds; the three means of every version and the sign of its
difference to the default with each seed; the five lists; the scores `embed` and `combined`; the nine measures.

Reads results/tsb/metrics/<list>/<run>.csv. Writes results/tsb_seeds_tables.md, tsb_seeds_tests.csv,
tsb_seeds_means.csv and tsb_seeds_sources.csv.
    python benchmarks/make_tsb_seeds_tables.py
"""
import argparse, os, sys, zlib
import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='0,1', help='the new seeds (to try the script: 42,42)')
ap.add_argument('--out', default=None, help='folder for the output files; default: results/')
args = ap.parse_args()
NEW = [int(s) for s in args.seeds.split(',')]
OLD = 42
THREE = [OLD] + NEW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
OUT = args.out or os.path.join(ROOT, 'results')
ALL = ['lejepa', 'ijepa', 'tsjepa', 'tjepa', 'vjepa', 'vjepa21', 'cjepa', 'sjepa', 'salt', 'vicreg', 'kerjepa',
       'lpjepa', 'lambdajepa', 'lenepa', 'lewm', 'cfjepa', 'ststjepa', 'hepa', 'subjepa', 'straight', 'motionjepa',
       'njepa', 'gmmjepa', 'variational', 'phijepa', 'harjepa', 'scjepa', 'logcosh', 'lindjepa', 'svreg', 'sadl',
       'hitsjepa', 'rejepa', 'madjepa', 'midjepa', 'dpc', 'scorejepa']
assert len(ALL) == 37 and len(set(ALL)) == 37
CONTROL = {'subjepa': 'lewm', 'straight': 'lewm', 'motionjepa': 'lewm', 'logcosh': 'lewm'}
KNOWN = {'straight'}   # its runs with the seeds 0 and 1 had been read before the plan
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
SETS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
DRAWS = 10000
cache = {}


def tag(version, trained, seed):
    if not trained:
        version = CONTROL.get(version, version)
    return f'{version}_{"trained" if trained else "e0"}_s{seed}_semi'


def table(lst, run):
    if (lst, run) not in cache:
        path = os.path.join(R, 'metrics', lst, run + '.csv')
        cache[lst, run] = pd.read_csv(path) if os.path.exists(path) else None
    return cache[lst, run]


index = {lst: pd.Index(sorted(set(table(lst, tag('lejepa', True, OLD)).file))) for lst in LISTS}
assert all(len(index[lst]) == n for lst, n in LISTS.items())


def metric(lst, run, score='pred', col='VUS-PR'):
    """The measure of every series of one list for one run; NaN where the run has no value."""
    d = table(lst, run)
    if d is None:
        return pd.Series(np.nan, index=index[lst])
    x = d[d.score == score].drop_duplicates('file', keep='last').set_index('file')[col].astype(float)
    return x.reindex(index[lst])


def series(where, version, trained, seed, score='pred', col='VUS-PR'):
    """``where``: a set (M, U) or one list."""
    return pd.concat([metric(lst, tag(version, trained, seed), score, col) for lst in SETS.get(where, [where])])


def value(where, version, trained, seeds, score='pred', col='VUS-PR'):
    """Per series the mean over the seeds; NaN when one of them is missing."""
    runs = [series(where, version, trained, s, score, col) for s in seeds]
    return pd.concat(runs, axis=1).mean(axis=1, skipna=False)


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
    """The 72 tests (A) and the 74 tests (B) on the mean of ``seeds``, each with its own Holm correction."""
    rows = []
    for kind in 'AB':
        for where in SETS:
            for v in ALL:
                if kind == 'A' and v == 'lejepa':
                    continue
                a = value(where, v, True, seeds)
                b = value(where, 'lejepa', True, seeds) if kind == 'A' else value(where, v, False, seeds)
                rows.append(dict(test=kind, version=v, set=where, **compare(a, b)))
    t = pd.DataFrame(rows)
    assert (t.test == 'A').sum() == 72 and (t.test == 'B').sum() == 74
    t['p_holm'] = np.nan
    for kind in 'AB':
        t.loc[t.test == kind, 'p_holm'] = holm(t.loc[t.test == kind, 'p'].values)
    t['reading'] = [reading(p, d, w, k) for p, d, w, k in zip(t.p_holm, t['diff'], t.wsign, t.test)]
    t['robust'] = (t.lo > 0) | (t.hi < 0)
    return t


def f3(x):
    return 'missing' if x is None or np.isnan(x) else f'{x:.3f}'


def places(means):
    """Place 1 for the highest mean; NaN stays NaN."""
    s = pd.Series(means)
    return s.rank(ascending=False, method='min')


new, old = family(NEW), family([OLD])
key = ['test', 'version', 'set']
both = new.merge(old[key + ['diff', 'p_holm', 'reading', 'robust']], on=key, suffixes=('', '_s42'))
both['repeated'] = both.reading == both.reading_s42
both['read_before'] = both.version.isin(KNOWN) & (both.test == 'A')
both.to_csv(os.path.join(OUT, 'tsb_seeds_tests.csv'), index=False)

# ---- means of every version, set and seed --------------------------------------------------------------------
rows = []
for where in list(SETS) + list(LISTS):
    for v in ALL:
        for trained in (True, False):
            row = dict(where=where, version=v, run='trained' if trained else 'untrained')
            for s in dict.fromkeys(THREE):
                x = series(where, v, trained, s)
                row[f'seed {s}'] = float(x.mean()) if x.notna().all() else np.nan
                row[f'series seed {s}'] = int(x.notna().sum())
            x = value(where, v, trained, NEW)
            row['mean of the new seeds'] = float(x.mean()) if x.notna().all() else np.nan
            x = value(where, v, trained, THREE)
            row['mean of the three seeds'] = float(x.mean()) if x.notna().all() else np.nan
            rows.append(row)
means = pd.DataFrame(rows)
means.to_csv(os.path.join(OUT, 'tsb_seeds_means.csv'), index=False)
M = means.set_index(['where', 'version', 'run'])

# ---- by source dataset: difference to the default version, mean of the new seeds ------------------------------
rows = []
for where in SETS:
    base = value(where, 'lejepa', True, NEW)
    src = np.array([source(f) for f in base.index])
    for v in ALL:
        a = value(where, v, True, NEW)
        for s in sorted(set(src)):
            pick = src == s
            d = (a[pick] - base[pick]).dropna()
            rows.append(dict(set=where, version=v, source=s, series=int(pick.sum()), with_values=len(d),
                             mean=float(a[pick].mean()), default=float(base[pick].mean()),
                             diff=float(d.mean()) if len(d) else np.nan,
                             better=int((d > 0).sum()), worse=int((d < 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'tsb_seeds_sources.csv'), index=False)

# ---- the document ---------------------------------------------------------------------------------------------
NAME = {'M': 'multivariate (200 series)', 'U': 'univariate (870 series)'}
seeds_txt = ' and '.join(str(s) for s in NEW)
out = [f'# All 37 versions with the seeds {seeds_txt}: tables\n',
       'Made by `benchmarks/make_tsb_seeds_tables.py` from `results/tsb/metrics/`. The tests are those of '
       '`results/tsb_seeds_plan.md`. VUS-PR of the score `pred` unless a table says otherwise.\n']

# runs and series without a value
missing = []
for lst in LISTS:
    for v in ALL:
        for trained in (True, False):
            if not trained and v in CONTROL:
                continue
            for s in NEW:
                x = metric(lst, tag(v, trained, s))
                if x.isna().any():
                    missing.append(dict(list=lst, run=tag(v, trained, s), missing=int(x.isna().sum()),
                                        series='; '.join(x.index[x.isna()][:6]) + (' ...' if x.isna().sum() > 6 else '')))
out.append('## Runs\n')
n_runs = 2 * 5 * (37 + 33)
out.append(f'{n_runs} runs were planned for the seeds {seeds_txt} (37 trained and 33 untrained networks, five lists). '
           + ('Every run has a value for every series.\n' if not missing else
              f'{len(missing)} of them lack values:\n\n' + md(pd.DataFrame(missing).set_index('list')) + '\n'))

for where in SETS:
    out.append(f'## Leaderboard, {NAME[where]}\n')
    out.append(f'Mean VUS-PR with each seed and over the three seeds; place by the mean of the three seeds and with '
               f'each seed alone; (A) and (B) are the readings of the planned tests on the seeds {seeds_txt}. The '
               'difference of (A) is to the default version, with the interval over sources; * marks a difference '
               'that is robust to sources.\n')
    t = pd.DataFrame({'version': ALL})
    for s in dict.fromkeys(THREE):
        t[f'seed {s}'] = [M.loc[(where, v, 'trained'), f'seed {s}'] for v in ALL]
    t['three seeds'] = [M.loc[(where, v, 'trained'), 'mean of the three seeds'] for v in ALL]
    t['range'] = t[[f'seed {s}' for s in dict.fromkeys(THREE)]].max(axis=1) - t[[f'seed {s}' for s in dict.fromkeys(THREE)]].min(axis=1)
    t['place'] = places(t['three seeds'].values).values
    for s in dict.fromkeys(THREE):
        t[f'place, seed {s}'] = places(t[f'seed {s}'].values).values
    t['untrained, new seeds'] = [M.loc[(where, v, 'untrained'), 'mean of the new seeds'] for v in ALL]
    A = both[(both.test == 'A') & (both.set == where)].set_index('version')
    Bt = both[(both.test == 'B') & (both.set == where)].set_index('version')
    t['(A) difference'] = ['reference' if v == 'lejepa' else
                           f'{A.loc[v, "diff"]:+.3f} [{A.loc[v, "lo"]:+.3f}, {A.loc[v, "hi"]:+.3f}]'
                           + ('*' if A.loc[v, 'robust'] else '') for v in ALL]
    t['(A)'] = ['reference' if v == 'lejepa' else A.loc[v, 'reading'] for v in ALL]
    t['(B) gain'] = [f'{Bt.loc[v, "diff"]:+.3f}' for v in ALL]
    t['(B)'] = [Bt.loc[v, 'reading'] for v in ALL]
    t = t.sort_values('three seeds', ascending=False, na_position='last').set_index('version')
    for c in t.columns:
        if c.startswith('seed') or c in ('three seeds', 'range', 'untrained, new seeds'):
            t[c] = t[c].map(f3)
        elif c.startswith('place'):
            t[c] = t[c].map(lambda x: '' if np.isnan(x) else str(int(x)))
    t.index = [f'`{v}`' for v in t.index]; t.index.name = 'version'
    out.append(md(t) + '\n')

# counts
out.append('## The planned tests: counts\n')
for kind, words in (('A', ['ahead', 'behind', 'not separated', 'mixed']),
                    ('B', ['training helps', 'training hurts', 'not separated', 'mixed'])):
    rows = []
    for where in SETS:
        sel = both[(both.test == kind) & (both.set == where)]
        row = {'tests': f'({kind}) {NAME[where]}', 'n': len(sel)}
        for w in words:
            row[w] = int((sel.reading == w).sum())
        for w in words[:2]:
            row[f'{w}, robust to sources'] = int((sel.robust & (sel.reading == w)).sum())
        rows.append(row)
    out.append(md(pd.DataFrame(rows).set_index('tests')) + '\n')

# replication of the seed-42 reading
out.append('## Are the readings of seed 42 repeated?\n')
out.append('The same tests on seed 42 alone (rows) against the planned tests on the new seeds (columns).\n')
for kind in 'AB':
    for where in SETS:
        sel = both[(both.test == kind) & (both.set == where)]
        ct = pd.crosstab(sel.reading_s42, sel.reading)
        ct.index.name = f'({kind}) {NAME[where]}: seed 42 \\ new seeds'
        out.append(md(ct) + '\n')
        sep = sel[sel.reading_s42.isin(['ahead', 'behind', 'training helps', 'training hurts'])]
        out.append(f'Of the {len(sep)} leads and deficits of seed 42, {int(sep.repeated.sum())} are repeated; of all '
                   f'{len(sel)} readings, {int(sel.repeated.sum())}.\n')
changed = both[~both.repeated]
if len(changed):
    c = changed[['test', 'version', 'set', 'diff_s42', 'reading_s42', 'diff', 'reading']].copy()
    c['version'] = c.version.map(lambda v: f'`{v}`')
    for col in ('diff_s42', 'diff'):
        c[col] = c[col].map(lambda x: f'{x:+.3f}')
    c.columns = ['test', 'version', 'set', 'difference, seed 42', 'reading, seed 42', 'difference, new seeds',
                 'reading, new seeds']
    out.append('Readings that changed:\n\n' + md(c.set_index('test')) + '\n')

# the order
out.append('## The order of the 37 versions between seeds\n')
rows = []
for where in SETS:
    col = {s: np.array([M.loc[(where, v, 'trained'), f'seed {s}'] for v in ALL]) for s in dict.fromkeys(THREE)}
    col['new'] = np.array([M.loc[(where, v, 'trained'), 'mean of the new seeds'] for v in ALL])
    pairs = [(f'seed {OLD} and the mean of the new seeds', col[OLD], col['new'])]
    pairs += [(f'seed {OLD} and seed {s}', col[OLD], col[s]) for s in dict.fromkeys(NEW)]
    if len(set(NEW)) > 1:
        pairs.append((f'seed {NEW[0]} and seed {NEW[1]}', col[NEW[0]], col[NEW[1]]))
    for label, x, y in pairs:
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.sum() > 2:
            rows.append({'set': NAME[where], 'between': label, 'versions': int(ok.sum()),
                         'Spearman': f'{spearmanr(x[ok], y[ok])[0]:.3f}', 'Kendall': f'{kendalltau(x[ok], y[ok])[0]:.3f}',
                         'largest change of a mean': f'{np.abs(x[ok] - y[ok]).max():.3f}',
                         'largest change of a place': int(np.abs(rankdata(-x[ok], method="min") - rankdata(-y[ok], method="min")).max())})
out.append(md(pd.DataFrame(rows).set_index('set')) + '\n')

# the size of the seed's effect
out.append("## The seed's effect on a version's mean and on its difference to the default\n")
out.append('Difference to the default version with the same seed, for each seed; "one sign": the three differences '
           'have the same sign.\n')
for where in SETS:
    rows = []
    for v in ALL:
        vals = [M.loc[(where, v, 'trained'), f'seed {s}'] for s in dict.fromkeys(THREE)]
        row = {'version': f'`{v}`', 'standard deviation of the mean': f3(float(np.std(vals, ddof=1))) if len(vals) > 1 else ''}
        if v != 'lejepa':
            d = [M.loc[(where, v, 'trained'), f'seed {s}'] - M.loc[(where, 'lejepa', 'trained'), f'seed {s}']
                 for s in dict.fromkeys(THREE)]
            for s, x in zip(dict.fromkeys(THREE), d):
                row[f'difference, seed {s}'] = 'missing' if np.isnan(x) else f'{x:+.3f}'
            row['one sign'] = '' if np.isnan(d).any() else ('yes' if len({np.sign(x) for x in d}) == 1 else 'no')
        rows.append(row)
    t = pd.DataFrame(rows).set_index('version').fillna('')
    out.append(f'### {NAME[where]}\n\n' + md(t) + '\n')

# the five lists
out.append('## The five lists: mean VUS-PR over the new seeds, trained\n')
t = pd.DataFrame({lst: [M.loc[(lst, v, 'trained'), 'mean of the new seeds'] for v in ALL] for lst in LISTS},
                 index=[f'`{v}`' for v in ALL])
t.index.name = 'version'
out.append(md(t.map(f3)) + '\n')

# embed and combined
out.append('## The scores `embed` and `combined`: mean VUS-PR over the new seeds, trained\n')
rows = []
for v in ALL:
    row = {'version': f'`{v}`'}
    for where in SETS:
        for score in ('pred', 'embed', 'combined'):
            x = value(where, v, True, NEW, score)
            row[f'{where}: {score}'] = f3(float(x.mean()) if x.notna().all() else np.nan)
    rows.append(row)
out.append(md(pd.DataFrame(rows).set_index('version')) + '\n')

# the nine measures
out.append('## The nine measures: mean over the three seeds, score `pred`, trained\n')
for where in SETS:
    rows = []
    for v in ALL:
        row = {'version': f'`{v}`'}
        for col in MEASURES:
            x = value(where, v, True, THREE, 'pred', col)
            row[col] = f3(float(x.mean()) if x.notna().all() else np.nan)
        rows.append(row)
    out.append(f'### {NAME[where]}\n\n' + md(pd.DataFrame(rows).set_index('version')) + '\n')

# the tests in full
for kind, title in (('A', 'against the default version'), ('B', 'against the zero-epoch control')):
    out.append(f'## The tests ({kind}) in full: each version, trained, {title}\n')
    sel = both[both.test == kind]
    t = pd.DataFrame({
        'version': [f'`{v}`' + (' (read before)' if r else '') for v, r in zip(sel.version, sel.read_before)],
        'set': sel.set.values, 'series': sel.series.values, 'left out': sel.left_out.values,
        'means': [f'{a:.3f} / {b:.3f}' for a, b in zip(sel.mean_a, sel.mean_b)],
        'difference [95 % over sources]': [f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]' for d, lo, hi in zip(sel['diff'], sel.lo, sel.hi)],
        'better / worse': [f'{b} / {w}' for b, w in zip(sel.better, sel.worse)],
        'p': sel.p.map(fmt_p).values, 'p, Holm': sel.p_holm.map(fmt_p).values, 'reading': sel.reading.values,
        'robust to sources': ['yes' if r else 'no' for r in sel.robust],
        'reading, seed 42': sel.reading_s42.values})
    t.index = range(1, len(t) + 1); t.index.name = 'test'
    out.append(md(t) + '\n')

with open(os.path.join(OUT, 'tsb_seeds_tables.md'), 'w') as f:
    f.write('\n'.join(out))
print('written:', os.path.join(OUT, 'tsb_seeds_tables.md'))
for kind in 'AB':
    sel = both[both.test == kind]
    print(kind, sel.reading.value_counts().to_dict(), 'repeated', int(sel.repeated.sum()), 'of', len(sel))
