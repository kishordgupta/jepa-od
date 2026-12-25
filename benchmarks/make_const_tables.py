"""Tables and planned tests for the three rules for a channel that is constant in the training data
(results/const_plan.md).

Written and committed before any measure of these runs was read. A run fits ``TSJEPAOD(constant_channels='alarm')``
and saves three readings of the `pred` score of the one fitted network: "alarm" (what the class returns), "unit"
(the same without the alarm) and "amplify" (every channel divided by its standard deviation in the prefix plus
1e-8, the default of the class). The plan fixes 16 tests, VUS-PR of `pred`, the value of a series being its mean
over the seeds 42, 0 and 1, two-sided Wilcoxon signed-rank over series, one Holm correction:

  for each of lejepa, lewm, apjepa and phasejepa: alarm against unit, and alarm against amplify,
  on the 71 series of the list M-Const (TSB-AD-M), and on the 21 series of ASD and HAI together.

It also fixes when the alarm is recommended as the default (``rule`` below). Everything else is reported without a
test: unit against amplify, the means by source dataset and by list, the means without one source dataset, the
tuning list on its own, the series on which a rule is the best, the means per seed, the other measures, how far the
readings are from the stored runs that were fitted with the default, time.

``python benchmarks/make_const_tables.py multiscale`` is the addendum of the plan: the same 16 tests and tables for
the runs that were fitted with ``score='multiscale'`` (``<version>_trained_s<seed>_semi_win_const``), the three
readings being those of that score, and a table of the two scores side by side. It writes
results/const_tables_multiscale.md and results/const_tests_multiscale.csv; the report holds both sets of tables.

Reads results/const/metrics/<list>/<run>.csv and results/const/runs/<list>/<run>.csv (benchmarks/eval_tsb.py and
bench_tsb.py), results/const/series_tsb.csv and series_real.csv (benchmarks/prepare_const_list.py), and the stored
runs in results/tsb/metrics and results/real/metrics. Writes results/const_tables.md, results/const_tests.csv and,
when results/const_narrative.md is there, results/const_report.md (narrative and tables as one document);
refreshes REPORT.md between the CONST markers when it has them.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md, fmt_p, signed_rank, holm, boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'const')
VERSIONS = ['lejepa', 'lewm', 'apjepa', 'phasejepa']
SEEDS = (42, 0, 1)
SCORE = sys.argv[1] if len(sys.argv) > 1 else 'pred'
assert SCORE in ('pred', 'multiscale')
ENDS = {'pred': '_const', 'multiscale': '_win_const'}          # the end of the name of a run
SUFFIX = '' if SCORE == 'pred' else '_' + SCORE                  # of the files this call writes


def names(score):
    """The name of the saved score of each rule in a run."""
    return {'amplify': score + '_amplify', 'unit': score + '_unit', 'alarm': score}


RULES = names(SCORE)
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
tsb = pd.read_csv(os.path.join(R, 'series_tsb.csv'))
tsb = tsb[tsb.moving > 0]
real = pd.read_csv(os.path.join(R, 'series_real.csv'))
FILES = {'M-Const': list(tsb.file), 'M-ASD': list(real[real.list == 'ASD'].file),
         'M-HAI21': list(real[real.list == 'HAI21'].file), 'M-HAI22': list(real[real.list == 'HAI22'].file)}
assert [len(v) for v in FILES.values()] == [71, 12, 5, 4]
SOURCE = dict(zip(tsb.file, tsb.source))
SOURCES = sorted(set(SOURCE.values()))
EVA = set(tsb[tsb.list == 'Eva'].file)
TSB, REAL = 'the 71 series of TSB-AD-M', 'the 21 series of ASD and HAI'
PLACES = {TSB: ['M-Const'], REAL: ['M-ASD', 'M-HAI21', 'M-HAI22']}
PARTS = {'TSB-AD-M, 71': ['M-Const'], 'ASD (12)': ['M-ASD'], 'HAI 21.03 (5)': ['M-HAI21'],
         'HAI 22.04 (4)': ['M-HAI22'], 'ASD and HAI, 21': ['M-ASD', 'M-HAI21', 'M-HAI22']}
cache = {}


def run(who, seed, score=SCORE):
    return f'{who}_trained_s{seed}_semi{ENDS[score]}'


def table(kind, lst, tag, base=R):
    if (base, kind, lst, tag) not in cache:
        path = os.path.join(base, kind, lst, tag + '.csv')
        cache[base, kind, lst, tag] = pd.read_csv(path) if os.path.exists(path) else None
    return cache[base, kind, lst, tag]


def metric(lists, tag, score, col='VUS-PR'):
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


def value(who, rule, lists, col='VUS-PR', seeds=SEEDS, score=SCORE):
    """Per series the mean over the seeds; None when a run is missing."""
    parts = [metric(lists, run(who, s, score), names(score)[rule], col) for s in seeds]
    return None if any(p is None for p in parts) else pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def rank_sign(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = rankdata(np.abs(d))
    return float(np.sign(r[d > 0].sum() - r[d < 0].sum()))


def read(p, d):
    if np.isnan(p):
        return 'n/a'
    if p >= 0.05:
        return 'not separated'
    if rank_sign(d) * np.sign(np.mean(d)) < 0:
        return 'mixed'
    return 'ahead' if np.mean(d) > 0 else 'behind'


def three(x):
    return 'missing' if any(v is None for v in x) else ' / '.join(f'{v.mean():.3f}' for v in x)


PAIRS = [(who, other, place) for place in PLACES for who in VERSIONS for other in ('unit', 'amplify')]
assert len(PAIRS) == 16


def tests():
    rows = []
    for who, other, place in PAIRS:
        row = {'version': f'`{who}`', 'A': 'alarm', 'B': other, 'series': place}
        a, b = value(who, 'alarm', PLACES[place]), value(who, other, PLACES[place])
        if a is None or b is None:
            rows.append(dict(row, _p=np.nan, _d=None))
            continue
        d = (a - b).astype(float)
        lo, hi = boot_ci(d.values)
        rows.append(dict(row, **{'VUS-PR A / B': f'{a.mean():.3f} / {b.mean():.3f}',
                                 'A − B [95 % CI]': f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]',
                                 'A / B better': f'{int((d > 0).sum())} / {int((d < 0).sum())}'},
                         _p=signed_rank(d.values), _d=d.values))
    t = pd.DataFrame(rows)
    adj = holm(t['_p'].values)
    t['p'] = t['_p'].map(fmt_p)
    t['p (Holm, 16)'] = [fmt_p(p) for p in adj]
    t['reading'] = [read(p, d) for p, d in zip(adj, t['_d'])]
    t['_mean'] = [np.nan if d is None else float(np.mean(d)) for d in t['_d']]
    t['_adj'] = adj
    return t


def show(t):
    t = t.drop(columns=[c for c in t.columns if c.startswith('_')]).fillna('')
    t.index = range(1, len(t) + 1); t.index.name = 'test'
    return md(t)


out = []
# ---------------------------------------------------------------- coverage
have = missing = errors = bad = 0
for lst in FILES:
    for seed in SEEDS:
        for who in VERSIONS:
            log, m = table('runs', lst, run(who, seed)), table('metrics', lst, run(who, seed))
            if log is None or m is None:
                missing += 1
                continue
            have += 1
            errors += int(log['error'].notna().sum()) if 'error' in log else 0
            bad += int((m['nonfinite'] > 0).sum())
out.append(f'Runs read: {have} of {len(FILES) * len(SEEDS) * len(VERSIONS)}; missing: {missing}; series with an error: '
           f'{errors}; score vectors with a value that is not finite: {bad}.')

# ---------------------------------------------------------------- the planned tests
T = tests()
out.append(f'#### The 16 planned tests: VUS-PR of `{SCORE}`, the three rules on the one fitted network, the value of a '
           'series being its mean over the seeds 42, 0 and 1; two-sided Wilcoxon signed-rank over series, Holm over '
           'the 16\n\n' + show(T))
T.drop(columns=['_d']).to_csv(os.path.join(ROOT, 'results', f'const_tests{SUFFIX}.csv'), index=False)

# ---------------------------------------------------------------- the rule of the plan for the default
def test_row(who, other, place):
    return T[(T.version == f'`{who}`') & (T.B == other) & (T.series == place)].iloc[0]


def loso(who):
    """Mean of alarm minus mean of amplify on M-Const without one source dataset at a time."""
    a, b = value(who, 'alarm', ['M-Const']), value(who, 'amplify', ['M-Const'])
    if a is None or b is None:
        return None
    src = pd.Series(SOURCE).reindex(a.index)
    return {s: float(a[src != s].mean() - b[src != s].mean()) for s in SOURCES}


if not T['_p'].isna().all():
    rule = []
    u, a = test_row('lejepa', 'unit', TSB), test_row('lejepa', 'amplify', TSB)
    ok1 = u['reading'] == 'ahead' and a['_mean'] >= 0 and a['reading'] != 'behind'
    rule.append(('1', 'On the 71 series of TSB-AD-M, default version: alarm ahead of unit after the correction, its '
                 'mean not below that of amplify, not behind amplify after the correction',
                 f"against unit: {u['reading']} ({u['_mean']:+.3f}, Holm p {fmt_p(u['_adj'])}); against amplify: "
                 f"{a['_mean']:+.3f}, {a['reading']} (Holm p {fmt_p(a['_adj'])})", ok1))
    a = test_row('lejepa', 'amplify', REAL)
    ok2 = a['_mean'] >= 0 and a['reading'] != 'behind'
    rule.append(('2', 'On the 21 series of ASD and HAI, default version: mean of alarm not below that of amplify, not '
                 'behind amplify after the correction',
                 f"against amplify: {a['_mean']:+.3f}, {a['reading']} (Holm p {fmt_p(a['_adj'])})", ok2))
    lo = loso('lejepa')
    worst = min(lo, key=lo.get)
    ok3 = lo[worst] >= -0.010
    rule.append(('3', 'Without any one source dataset of TSB-AD-M, default version: mean of alarm not more than 0.010 '
                 'below that of amplify', f'smallest difference {lo[worst]:+.3f}, without {worst}', ok3))
    behind = [f"`{w}` on {p}" for w in VERSIONS[1:] for p in PLACES if test_row(w, 'amplify', p)['reading'] == 'behind']
    ok4 = not behind
    rule.append(('4', 'For none of `lewm`, `apjepa` and `phasejepa` is alarm behind amplify after the correction, on '
                 'either group of series', 'behind: ' + (', '.join(behind) if behind else 'none'), ok4))
    verdict = ('All four hold: by the rule of the plan the alarm is recommended as the default.'
               if all(r[3] for r in rule) else
               'Not all four hold: by the rule of the plan the default stays, and `alarm` stays an option.')
    out.append('#### The rule of the plan for the default: the alarm is recommended only if all four hold\n\n'
               + md(pd.DataFrame([{'': n, 'condition': c, 'found': f, 'holds': 'yes' if ok else 'no'}
                                  for n, c, f, ok in rule]).set_index('')) + '\n\n' + verdict)

# ---------------------------------------------------------------- not tested: the means
rows = []
for who in VERSIONS:
    row = {'version': who}
    for part, lists in PARTS.items():
        row[part] = three([value(who, r, lists) for r in RULES])
    rows.append(row)
out.append(f'#### Not tested: mean VUS-PR of `{SCORE}`, amplify / unit / alarm, mean of the three seeds\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

rows = []
for who in VERSIONS:
    for place, lists in PARTS.items():
        v = {r: value(who, r, lists) for r in RULES}
        if any(x is None for x in v.values()):
            continue
        row = {'version': who, 'series': place}
        for x, y in (('alarm', 'unit'), ('alarm', 'amplify'), ('unit', 'amplify')):
            d = v[x] - v[y]
            row[f'{x} − {y}'] = f'{d.mean():+.3f}'
            row[f'{x} / {y} better'] = f'{int((d > 1e-12).sum())} / {int((d < -1e-12).sum())}'
        best = pd.concat(v, axis=1)
        top = best.max(axis=1)
        alone = {r: int(((best[r] == top) & (best.drop(columns=r).max(axis=1) < top)).sum()) for r in RULES}
        row['best alone: amplify / unit / alarm'] = ' / '.join(str(alone[r]) for r in RULES)
        rows.append(row)
out.append('#### Not tested: the differences of the means and the number of series on which a rule is better, and '
           'on which it is the best of the three alone\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- not tested: by source dataset, and without one
rows = []
src = pd.Series(SOURCE)
for s in SOURCES + ['evaluation list', 'tuning list']:
    files = [f for f in FILES['M-Const'] if (SOURCE[f] == s if s in SOURCES else (f in EVA) == (s == 'evaluation list'))]
    row = {'series': s, 'n': len(files)}
    for who in VERSIONS:
        v = [value(who, r, ['M-Const']) for r in RULES]
        row[who] = 'missing' if any(x is None for x in v) else ' / '.join(f'{x[files].mean():.3f}' for x in v)
    rows.append(row)
out.append(f'#### Not tested: the 71 series of TSB-AD-M by source dataset and by list: mean VUS-PR of `{SCORE}`, '
           'amplify / unit / alarm\n\n' + md(pd.DataFrame(rows).set_index('series')))

rows = []
for s in SOURCES:
    row = {'without': s, 'series left': int((src.reindex(FILES['M-Const']) != s).sum())}
    for who in VERSIONS:
        v = {r: value(who, r, ['M-Const']) for r in RULES}
        if any(x is None for x in v.values()):
            row[who] = 'missing'
            continue
        keep = [f for f in FILES['M-Const'] if SOURCE[f] != s]
        row[who] = (f"{v['alarm'][keep].mean() - v['amplify'][keep].mean():+.3f} / "
                    f"{v['alarm'][keep].mean() - v['unit'][keep].mean():+.3f}")
    rows.append(row)
out.append('#### Not tested: the 71 series of TSB-AD-M without one source dataset: mean of alarm minus mean of '
           'amplify / minus mean of unit\n\n' + md(pd.DataFrame(rows).set_index('without')))

# ---------------------------------------------------------------- not tested: per seed
rows = []
for who in VERSIONS:
    for seed in SEEDS:
        row = {'version': who, 'seed': seed}
        for place, lists in (('TSB-AD-M, 71', ['M-Const']), ('ASD and HAI, 21', PLACES[REAL])):
            row[place] = three([value(who, r, lists, seeds=(seed,)) for r in RULES])
        rows.append(row)
out.append('#### Not tested: the means per seed, amplify / unit / alarm\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- not tested: the other measures, default version
rows = []
for col in MEASURES:
    row = {'measure': col}
    for place, lists in (('TSB-AD-M, 71', ['M-Const']), ('ASD and HAI, 21', PLACES[REAL])):
        row[place] = three([value('lejepa', r, lists, col) for r in RULES])
    rows.append(row)
out.append(f'#### Not tested: the nine measures of TSB-AD for the default version, `{SCORE}`, amplify / unit / alarm, '
           'mean of the three seeds\n\n' + md(pd.DataFrame(rows).set_index('measure')))

# ---------------------------------------------------------------- not tested: every series of ASD and HAI
rows = []
facts = real.set_index('file')
for lst in ('M-ASD', 'M-HAI21', 'M-HAI22'):
    for f in FILES[lst]:
        row = {'series': f.split('_tr_')[0], 'constant channels with another value later': int(facts.moving[f]),
               'rows after the prefix in a raised window, %': f'{100 * facts.raised_rows[f] / facts.rows_after[f]:.1f}'}
        for who in VERSIONS:
            v = [value(who, r, [lst]) for r in RULES]
            row[who] = 'missing' if any(x is None for x in v) else ' / '.join(f'{x[f]:.3f}' for x in v)
        rows.append(row)
out.append(f'#### Not tested: every series of ASD and HAI: VUS-PR of `{SCORE}`, amplify / unit / alarm, mean of three '
           'seeds\n\n' + md(pd.DataFrame(rows).set_index('series')))

# ---------------------------------------------------------------- not tested: against the stored runs
if SCORE == 'pred':
    OLD_TSB, OLD_REAL = os.path.join(ROOT, 'results', 'tsb'), os.path.join(ROOT, 'results', 'real')


    def stored(base, lst, tag, files):
        d = table('metrics', lst, tag, base)
        if d is None:
            return None
        x = d[d.score == 'pred'].drop_duplicates('file', keep='last').set_index('file')['VUS-PR'].astype(float)
        return x.reindex(files) if set(files) <= set(x.index) else None


    def stored_mean(who, lists_of, tag_of):
        """Per series the mean over the seeds of a stored run; lists_of: (base, list, files) parts."""
        seeds = []
        for s in SEEDS:
            parts = [stored(base, lst, tag_of(who, s), files) for base, lst, files in lists_of]
            if any(p is None for p in parts):
                return None
            seeds.append(pd.concat(parts))
        return pd.concat(seeds, axis=1).mean(axis=1)


    TSB_OLD = [(OLD_TSB, 'M-Eva', [f for f in FILES['M-Const'] if f in EVA]),
               (OLD_TSB, 'M-Tuning', [f for f in FILES['M-Const'] if f not in EVA])]
    REAL_OLD = [(OLD_REAL, lst, FILES[lst]) for lst in PLACES[REAL]]
    rows = []
    for who in VERSIONS:
        for place, lists, parts in (('TSB-AD-M, 71', ['M-Const'], TSB_OLD), ('ASD and HAI, 21', PLACES[REAL], REAL_OLD)):
            row = {'version': who, 'series': place}
            new = value(who, 'amplify', lists)
            old = stored_mean(who, parts, lambda w, s: f'{w}_trained_s{s}_semi')
            if new is None or old is None:
                row['amplify: these runs / stored'] = 'missing'
            else:
                d = new - old.reindex(new.index)
                row['amplify: these runs / stored'] = f'{new.mean():.3f} / {old.mean():.3f}'
                row['amplify: mean and largest absolute difference of a series'] = f'{d.abs().mean():.3f}, {d.abs().max():.3f}'
            if place.startswith('ASD'):
                new = value(who, 'unit', lists)
                old = stored_mean(who, parts, lambda w, s: f'{w}_trained_s{s}_semi_unit')
                if new is not None and old is not None:
                    d = new - old.reindex(new.index)
                    row['unit: these runs / stored'] = f'{new.mean():.3f} / {old.mean():.3f}'
                    row['unit: mean and largest absolute difference of a series'] = f'{d.abs().mean():.3f}, {d.abs().max():.3f}'
            rows.append(row)
    out.append('#### Not tested: the readings of these runs next to the stored runs of Sections 7.9, 7.12, 7.25 and 7.26, '
               'which were fitted with the default rule (another fit of the same version and seed; on TSB-AD the stored '
               'runs are those of the evaluation and the tuning list)\n\n' + md(pd.DataFrame(rows).fillna('').set_index('version')))
    eva63 = [f for f in FILES['M-Const'] if f in EVA]
    new, old = metric(['M-Const'], run('lejepa', 42), 'pred_unit'), stored(OLD_TSB, 'M-Eva', 'lejepa_trained_s42_semi_unitconst', eva63)
    if new is not None and old is not None:
        d = new[eva63] - old
        out.append(f'The reading unit of the default version with seed 42 on the 63 series of the evaluation list: '
                   f'{new[eva63].mean():.3f} in these runs, {old.mean():.3f} in the stored run of Section 7.9 (fitted with the '
                   f'default rule, such channels divided by 1 when scoring); mean absolute difference of a series '
                   f'{d.abs().mean():.3f}, largest {d.abs().max():.3f}.')

else:
    # stored: the default version with seed 42 and the window scores, fitted with the default rule (Sections 7.16
    # and 7.26); on ASD and HAI also with such channels divided by 1 when scoring
    def old(base, lst, tag, files):
        d = table('metrics', lst, tag, base)
        if d is None:
            return None
        x = d[d.score == 'multiscale'].drop_duplicates('file', keep='last').set_index('file')['VUS-PR'].astype(float)
        return x.reindex(files) if set(files) <= set(x.index) else None

    OLD_TSB, OLD_REAL = os.path.join(ROOT, 'results', 'tsb'), os.path.join(ROOT, 'results', 'real')
    rows = []
    for place, lists, parts in (
            ('TSB-AD-M, 71', ['M-Const'], [(OLD_TSB, 'M-Eva', [f for f in FILES['M-Const'] if f in EVA]),
                                           (OLD_TSB, 'M-Tuning', [f for f in FILES['M-Const'] if f not in EVA])]),
            ('ASD and HAI, 21', PLACES[REAL], [(OLD_REAL, lst, FILES[lst]) for lst in PLACES[REAL]])):
        row = {'series': place}
        for rule, end in (('amplify', '_win'), ('unit', '_win_unit')):
            new = value('lejepa', rule, lists, seeds=(42,))
            stored = [old(base, lst, 'lejepa_trained_s42_semi' + end, files) for base, lst, files in parts]
            if new is None or any(x is None for x in stored):
                continue
            stored = pd.concat(stored)
            d = new - stored.reindex(new.index)
            row[f'{rule}: these runs / stored'] = f'{new.mean():.3f} / {stored.mean():.3f}'
            row[f'{rule}: mean and largest absolute difference of a series'] = f'{d.abs().mean():.3f}, {d.abs().max():.3f}'
        rows.append(row)
    out.append('#### Not tested: the readings of these runs next to the stored runs with the score `multiscale`, which '
               'exist for the default version with seed 42 (Sections 7.16 and 7.26; fitted with the default rule and '
               'the score `pred`, the Gaussian of whole windows fitted afterwards)\n\n'
               + md(pd.DataFrame(rows).fillna('').set_index('series')))

    # the two scores side by side
    rows = []
    for who in VERSIONS:
        for place, lists in PARTS.items():
            row = {'version': who, 'series': place}
            for score in ('pred', 'multiscale'):
                row[f'`{score}`'] = three([value(who, r, lists, score=score) for r in RULES])
            rows.append(row)
    out.append('#### Not tested: the two scores side by side: mean VUS-PR, amplify / unit / alarm, mean of the three '
               'seeds\n\n' + md(pd.DataFrame(rows).set_index('version')))

# ---------------------------------------------------------------- not tested: time
rows = []
for who in VERSIONS:
    row = {'version': who}
    for place, lists in (('TSB-AD-M, 71', ['M-Const']), ('ASD (12)', ['M-ASD']), ('HAI (9)', ['M-HAI21', 'M-HAI22'])):
        logs = [table('runs', lst, run(who, s)) for lst in lists for s in SEEDS]
        if any(x is None for x in logs):
            row[f'{place}: fit, s'] = row[f'{place}: score, s'] = 'missing'
            continue
        d = pd.concat(logs)
        row[f'{place}: fit, s'] = f'{d.fit_s.mean():.1f}'
        row[f'{place}: score, s'] = f'{d.score_s.mean():.1f}'
    rows.append(row)
out.append('#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds; the '
           'score is the pass for unit and alarm, the pass for amplify is not in it; shared GPUs, so rough figures)\n\n'
           + md(pd.DataFrame(rows).set_index('version')))

block = '\n\n'.join(out) + '\n'
open(os.path.join(ROOT, 'results', f'const_tables{SUFFIX}.md'), 'w').write(block)
# the report holds the tables of `pred` and, once they exist, those of the addendum
block = open(os.path.join(ROOT, 'results', 'const_tables.md')).read()
more = os.path.join(ROOT, 'results', 'const_tables_multiscale.md')
if os.path.exists(more):
    block += ('\n**The tables below are those of the addendum: the same runs fitted with the score `multiscale`, the '
              'three rules read from that score.**\n\n' + open(more).read())
narr = os.path.join(ROOT, 'results', 'const_narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- CONST:BEGIN -->', '<!-- CONST:END -->'
if os.path.exists(narr):
    text = open(narr).read().strip()
    open(os.path.join(ROOT, 'results', 'const_report.md'), 'w').write(
        '# Three rules for a channel that is constant in the training data\n\n' + text + '\n\n' + block)
    if B in rep and E in rep:
        rep = rep[:rep.index(B) + len(B)] + '\n\n' + text + '\n\n' + block.strip() + '\n\n' + rep[rep.index(E):]
        open(rp, 'w').write(rep)
        print('REPORT.md refreshed')
print(out[0])
