"""Leaderboard of every TSJEPAOD version on TSB-AD with all nine measures (LEADERBOARD.md, REPORT.md section 7.12).

Reads results/tsb/metrics/<list>/<run>.csv (benchmarks/eval_tsb.py: one row per series and score type with the nine
measures of jepa_od/metrics.py) for the five lists, which together are all 200 multivariate and all 870 univariate
series of TSB-AD, and TSB-AD's published per-series VUS-PR (data/tsb_published/). Writes

* results/leaderboard/tsb_nine_measures.csv: the mean of every measure for every run, score type and list, and for
  the two sets pooled ("M-all", "U-all");
* results/leaderboard/tsb_three_seeds.csv: the mean VUS-PR of the default score of every version with the seeds 42,
  0 and 1 and with zero epochs, for the two sets pooled;
* LEADERBOARD.md: the tables below.
"""
import os, re, sys, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
PUB = os.path.join(ROOT, 'data', 'tsb_published')
VERSIONS = ['lejepa', 'ijepa', 'tsjepa', 'tjepa', 'vjepa', 'vjepa21', 'cjepa', 'sjepa', 'salt', 'vicreg', 'kerjepa',
            'lpjepa', 'lambdajepa', 'lenepa', 'lewm', 'cfjepa', 'ststjepa', 'hepa', 'subjepa', 'straight',
            'motionjepa', 'njepa', 'gmmjepa', 'variational', 'phijepa', 'harjepa', 'scjepa',
            # the seven of Section 7.18, the three of Section 7.19, the four of Section 7.21, the two of
            # Sections 7.23 and 7.24, the four of Section 7.25 and the four of Section 7.28
            'logcosh', 'lindjepa', 'svreg', 'sadl', 'hitsjepa', 'rejepa', 'madjepa', 'midjepa', 'dpc', 'scorejepa',
            'glimpse', 'decjepa', 'strokejepa', 'tdcare', 'intact-4od-jepa', 'adajepa',
            'rewm', 'migreg', 'apjepa', 'phasejepa',
            'pireg', 'atlas', 'l2wm', 'ananke']
assert len(VERSIONS) == 51 and len(set(VERSIONS)) == 51
# same untrained network. adajepa is not here: with zero epochs it still learns while it scores, and has runs of its own
CONTROL = {'subjepa': 'lewm', 'straight': 'lewm', 'motionjepa': 'lewm', 'logcosh': 'lewm', 'tdcare': 'lewm',
           'intact-4od-jepa': 'lewm', 'rewm': 'lewm', 'migreg': 'lewm', 'atlas': 'lewm', 'pireg': 'lejepa'}
MEASURES = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
            'Affiliation-F']
LISTS = {'M-Eva': 180, 'M-Tuning': 20, 'U-Eva': 350, 'U-Tuning': 48, 'U-Rest': 472}
SETS = {'M-all': ['M-Eva', 'M-Tuning'], 'U-all': ['U-Eva', 'U-Tuning', 'U-Rest']}
REF = {'M': ('ref_PCA_slidingWindow1', "TSB-AD's PCA (window 1), re-run"),
       'U': ('ref_Sub_PCA', "TSB-AD's Sub-PCA, re-run")}
SCORES = ('pred', 'embed', 'combined')
# PyOD's own time-series detectors at their class defaults (benchmarks/bench_tsb_pyod.py, REPORT.md section 7.14)
# the scores of whole windows of 0.6.0 (section 7.16) and the no-network score of section 7.15
WINDOW = {'lejepa_trained_s42_semi_win': 'lejepa 0.6.0', 'lejepa_trained_s42_semi_win_p50': 'lejepa patch_len=50',
          'nonet_L100': 'no network (raw windows)'}
PYOD = ['TimeSeriesOD-KNN', 'TimeSeriesOD-AutoEncoder', 'TimeSeriesOD-LOF', 'TimeSeriesOD-COPOD', 'TimeSeriesOD-PCA',
        'TimeSeriesOD-ECOD', 'TimeSeriesOD-HBOS', 'TimeSeriesOD-IForest', 'LSTMAD', 'AnomalyTransformer',
        'MatrixProfile', 'SpectralResidual', 'KShape', 'SAND']

frames = []
for lst, n in LISTS.items():
    for path in sorted(glob.glob(os.path.join(R, 'metrics', lst, '*.csv'))):
        tag = os.path.basename(path)[:-4]
        d = pd.read_csv(path).drop_duplicates(['file', 'score'])
        d['list'], d['run'] = lst, tag
        frames.append(d[['list', 'run', 'file', 'score'] + MEASURES])
per_file = pd.concat(frames, ignore_index=True)
for m in MEASURES:
    per_file[m] = pd.to_numeric(per_file[m], errors='coerce')


def describe(tag):
    """(version, training) of a run name; None for the runs that are not part of the leaderboard."""
    if tag == 'rawpatch_s42_semi':
        return 'no network (raw patches)', '-'
    if tag.startswith('ref_'):
        return {'ref_PCA_slidingWindow1': REF['M'][1], 'ref_Sub_PCA': REF['U'][1]}.get(tag), '-'
    if tag.startswith('pyod_'):
        return ('PyOD ' + tag[5:], '-') if tag[5:] in PYOD else (None, None)
    if tag in WINDOW:
        return WINDOW[tag], '-'
    m = re.fullmatch(r'([a-z0-9-]+)_(trained|e0)_s42_semi', tag)
    return (m.group(1), 'trained' if m.group(2) == 'trained' else 'untrained') if m else (None, None)


per_file['version'], per_file['training'] = zip(*per_file.run.map(describe))
per_file = per_file[per_file.version.notna()]
# the versions on the network of lewm share its untrained control, and pireg that of lejepa
extra = []
for v, source in CONTROL.items():
    d = per_file[(per_file.version == source) & (per_file.training == 'untrained')].copy()
    d['version'] = v
    extra.append(d)
per_file = pd.concat([per_file] + extra, ignore_index=True)
complete = per_file.groupby(['list', 'version', 'training', 'score']).file.nunique().reset_index(name='n')
complete = complete[complete.n == complete.list.map(LISTS)]
per_file = per_file.merge(complete[['list', 'version', 'training', 'score']], on=['list', 'version', 'training', 'score'])
by_list = per_file.groupby(['list', 'version', 'training', 'score'])[MEASURES].mean()
by_list['series'] = per_file.groupby(['list', 'version', 'training', 'score']).file.nunique()
pooled = []
for name, lists in SETS.items():
    d = per_file[per_file.list.isin(lists)]
    g = d.groupby(['version', 'training', 'score'])
    t = g[MEASURES].mean()
    t['series'] = g.file.nunique()
    t = t[t.series == sum(LISTS[l] for l in lists)].reset_index()
    t.insert(0, 'list', name)
    pooled.append(t)
table = pd.concat([by_list.reset_index()] + pooled, ignore_index=True)
os.makedirs(os.path.join(ROOT, 'results', 'leaderboard'), exist_ok=True)
table.to_csv(os.path.join(ROOT, 'results', 'leaderboard', 'tsb_nine_measures.csv'), index=False, float_format='%.4f')
T = table.set_index(['list', 'version', 'training', 'score'])


def row(lst, version, training, score):
    key = (lst, version, training, score)
    return T.loc[key] if key in T.index else None


def fmt(values, bold=None):
    return [f'**{v:.3f}**' if bold is not None and b else f'{v:.3f}' for v, b in zip(
        values, bold if bold is not None else [False] * len(values))]


out = ['# Leaderboard: every `TSJEPAOD` version on TSB-AD, nine measures', '',
       'Generated by `benchmarks/make_leaderboard.py` from `results/tsb/metrics/`. Do not edit by hand.', '',
       'Benchmark: TSB-AD (Liu and Paparrizos, NeurIPS 2024), all 200 multivariate and all 870 univariate series '
       '(its evaluation lists, its tuning lists and the 472 univariate series in neither). Protocol of '
       '`REPORT.md` Section 7.9: class defaults, no tuning, one seed (42), fit on the training prefix of each '
       'series, score the whole series. Measures: `jepa_od/metrics.py`, which gives the numbers of TSB-AD\'s own '
       'evaluation code (`benchmarks/check_metrics_tsb.py`). All 51 versions of `TSJEPAOD` have a row. VUS-PR is the '
       'measure TSB-AD ranks by. The five F '
       'measures are the best over 100 thresholds, chosen with the labels; PA-F1 counts an anomaly as found in '
       'full after one hit and is close to 1 for many detectors.', '',
       'What the tables do not show: the differences between neighbouring rows are mostly not significant '
       '(tests: `REPORT.md` Sections 7.9 to 7.11, 7.13, 7.18, 7.19, 7.21, 7.23 to 7.25 and 7.28), the versions were not tuned, and the control without any network '
       'is a row of its own because it is hard to beat on univariate series. The tables of the versions are '
       "followed by PyOD's own time-series detectors on the same series (tests: Section 7.14).", '',
       'Four rows need a note. `adajepa` keeps learning from a series while it scores it, so its scoring took 19 '
       'times as long as that of `straight`, which has the same fitted weights (Section 7.24). `intact-4od-jepa` '
       "has a second `pred` score, read from its operator (`variant_params={'pred_score': 'action'}`): it is not "
       'in these tables, and Section 7.23 has its numbers. `phasejepa` has one as well, the anomaly score of its '
       "paper (`variant_params={'pred_score': 'paper'}`): it is not in these tables either, and Section 7.25 has "
       "its numbers. `atlas` was also run without its relational term (`variant_params={'relational_weight': 0}`): "
       'that reading is not in these tables, and Section 7.28 has its numbers.', '',
       'These tables have one seed. The section "Three seeds" after them has the default score of every '
       'version with the seeds 0 and 1 as well.', '']

report = []
for name, lists in SETS.items():
    n = sum(LISTS[l] for l in lists)
    s = name[0]
    for score in ('pred', 'embed', 'combined'):
        rows = []
        for v in VERSIONS:
            r = row(name, v, 'trained', score)
            if r is not None:
                rows.append((f'`{v}`' + (' (default)' if v == 'lejepa' else ''), r))
        if score == 'pred':
            r = row(name, 'lejepa', 'untrained', 'pred')
            rows.append(('`lejepa`, untrained', r))
            r = row(name, REF[s][1], '-', 'score')
            if r is not None:
                rows.append((REF[s][1], r))
        if score == 'embed':
            r = row(name, 'no network (raw patches)', '-', 'embed')
            if r is not None:
                rows.append(('no network (raw patches)', r))
            r = row(name, 'lejepa', 'untrained', 'embed')
            rows.append(('`lejepa`, untrained', r))
        rows = [x for x in rows if x[1] is not None]
        rows.sort(key=lambda x: -x[1]['VUS-PR'])
        d = pd.DataFrame([r[MEASURES].astype(float) for _, r in rows], index=[k for k, _ in rows])
        best = d.eq(d.max())
        shown = pd.DataFrame({m: fmt(d[m].values, best[m].values) for m in MEASURES}, index=d.index)
        shown.insert(0, 'place', range(1, len(shown) + 1))
        shown.index.name = 'version'
        what = {'pred': 'the default score `pred` (latent prediction error)',
                'embed': 'the score `embed` (Mahalanobis distance of patch embeddings)',
                'combined': 'the score `combined`'}[score]
        out += [f'## TSB-AD-{s}, all {n} series: {what}', '',
                f'Mean over the {n} series, trained versions unless a row says otherwise, sorted by VUS-PR; the '
                'highest value of a column is bold.', '', md(shown), '']
        if score == 'pred' or (s, score) == ('U', 'embed'):
            report.append(f'#### TSB-AD-{s}, all {n} series, {what}: mean of the nine measures, trained versions '
                          'unless a row says otherwise, sorted by VUS-PR; the highest value of a column is bold\n\n'
                          + md(shown))

# three seeds: the default score of every version with the seeds 42, 0 and 1 (REPORT.md sections 7.20, 7.22 to 7.25
# and 7.28)
SEEDS = (42, 0, 1)


def seed_series(version, lists, seed, trained):
    """VUS-PR of `pred` per series of a pooled set for one run; None when a list of the run is missing or incomplete."""
    who = version if trained else CONTROL.get(version, version)
    parts = []
    for lst in lists:
        path = os.path.join(R, 'metrics', lst, f'{who}_{"trained" if trained else "e0"}_s{seed}_semi.csv')
        if not os.path.exists(path):
            return None
        d = pd.read_csv(path).drop_duplicates(['file', 'score'])
        d = d[d.score == 'pred']
        if len(d) != LISTS[lst]:
            return None
        parts.append(pd.to_numeric(d.set_index('file')['VUS-PR'], errors='coerce'))
    return pd.concat(parts)


out += ['## Three seeds: the default score `pred`, mean VUS-PR', '',
        'The tables above have one seed (42). Every version was also run with the seeds 0 and 1, trained and with '
        'zero epochs (`REPORT.md` Sections 7.20, 7.22 to 7.25 and 7.28). The tables give the mean VUS-PR of the '
        'trained version with each seed and over the three seeds, sorted by the mean of the three, then the '
        'largest difference between two seeds and the mean of the three seeds for the same network with zero '
        'training epochs. They hold no tests: the planned tests of every version against the default version '
        'and against its zero-epoch run are in those sections, and so is what they found about source datasets. '
        'The versions that start from the network of `lewm` share its zero-epoch runs, and `pireg` shares '
        'those of the default version, whose network it has; `adajepa` with zero epochs still learns while it '
        'scores.', '']
seed_rows = []
for name, lists in SETS.items():
    n = sum(LISTS[l] for l in lists)
    rows = []
    for v in VERSIONS:
        tr = [seed_series(v, lists, s, True) for s in SEEDS]
        un = [seed_series(v, lists, s, False) for s in SEEDS]
        if any(x is None for x in tr + un):
            sys.exit(f'three seeds: a run of {v} on {name} is missing or incomplete')
        means = [float(x.mean()) for x in tr]
        rows.append({'version': f'`{v}`' + (' (default)' if v == 'lejepa' else ''), 'seed 42': means[0],
                     'seed 0': means[1], 'seed 1': means[2], 'mean of the three seeds': float(np.mean(means)),
                     'largest difference between seeds': max(means) - min(means),
                     'zero epochs, mean of the three seeds': float(np.mean([x.mean() for x in un]))})
        seed_rows.append({'list': name, 'version': v, 'seed 42': means[0], 'seed 0': means[1], 'seed 1': means[2],
                          'mean': float(np.mean(means)), 'zero epochs': float(np.mean([x.mean() for x in un]))})
    d = pd.DataFrame(rows).set_index('version').sort_values('mean of the three seeds', ascending=False, kind='stable')
    best = d.eq(d.max())
    shown = pd.DataFrame({c: fmt(d[c].values, best[c].values if c != 'largest difference between seeds' else None)
                          for c in d.columns}, index=d.index)
    shown.insert(0, 'place', range(1, len(shown) + 1))
    out += [f'### Three seeds, TSB-AD-{name[0]}, all {n} series', '', md(shown), '']
pd.DataFrame(seed_rows).to_csv(os.path.join(ROOT, 'results', 'leaderboard', 'tsb_three_seeds.csv'), index=False,
                               float_format='%.6f')

# PyOD's own time-series detectors next to the JEPA detector
out += ["## PyOD's own time-series detectors on the same series", '',
        'The time-series classes of PyOD 3.6.9 at their class defaults, run by `benchmarks/bench_tsb_pyod.py` with '
        'the protocol of the JEPA rows (fit on the training prefix, score the whole series, one seed). '
        '`TimeSeriesOD` + X is PyOD\'s wrapper that runs a tabular detector on sliding windows. A detector that '
        'did not score every series within four hours per series has no row. Tests and caveats: `REPORT.md` '
        "Section 7.14. The rows with `score='window'`, `score='multiscale'` and `patch_len=50` are the scores of "
        'whole windows of version 0.6.0 (tests: Section 7.16).', '']
for name, lists in SETS.items():
    n = sum(LISTS[l] for l in lists)
    rows, missing = [], []
    for det in PYOD:
        r = row(name, 'PyOD ' + det, '-', 'score')
        label = f'PyOD `TimeSeriesOD` + `{det.split("-")[1]}`' if '-' in det else f'PyOD `{det}`'
        if r is None:
            missing.append(label.replace('PyOD ', ''))
        else:
            rows.append((label, r))
    for label, key in (("**`lejepa`, `score='window'` (0.6.0)**", ('lejepa 0.6.0', '-', 'window')),
                       ("**`lejepa`, `score='multiscale'` (0.6.0)**", ('lejepa 0.6.0', '-', 'multiscale')),
                       ('**`lejepa`, `patch_len=50`, `embed`**', ('lejepa patch_len=50', '-', 'embed')),
                       ('no network (raw windows of 100 timestamps, Gaussian)',
                        ('no network (raw windows)', '-', 'mah_mean')),
                       ('**`lejepa`, `pred` (default)**', ('lejepa', 'trained', 'pred')),
                       ('`lewm`, `pred`', ('lewm', 'trained', 'pred')),
                       ('`vicreg`, `pred`', ('vicreg', 'trained', 'pred')),
                       ('`lejepa`, `embed`', ('lejepa', 'trained', 'embed')),
                       ('no network (raw patches), `embed`', ('no network (raw patches)', '-', 'embed'))):
        r = row(name, *key)
        if r is not None:
            rows.append((label, r))
    if not any(k.startswith('PyOD') for k, _ in rows):
        continue
    rows.sort(key=lambda x: -x[1]['VUS-PR'])
    d = pd.DataFrame([r[MEASURES].astype(float) for _, r in rows], index=[k for k, _ in rows])
    best = d.eq(d.max())
    shown = pd.DataFrame({m: fmt(d[m].values, best[m].values) for m in MEASURES}, index=d.index)
    shown.insert(0, 'place', range(1, len(shown) + 1))
    shown.index.name = 'detector'
    out += [f'### TSB-AD-{name[0]}, all {n} series', '',
            f'Mean over the {n} series, sorted by VUS-PR; the highest value of a column is bold.'
            + (' No row, because not every series was scored: ' + ', '.join(missing) + '.' if missing else ''), '',
            md(shown), '']

# places among TSB-AD's published detectors (VUS-PR, evaluation lists)
out += ['## Place among the detectors TSB-AD published (evaluation lists, VUS-PR)', '',
        'TSB-AD publishes per-series numbers for VUS-PR only, and only on its evaluation lists (180 multivariate, '
        '350 univariate series). Place: among the published detectors plus the row itself, by mean VUS-PR. The '
        'published numbers are as published; Section 7.10 of the report re-runs two of them. A place here is '
        "not a place among PyOD's detectors: fitted on the training prefix, PyOD's own classes score far above "
        'the published numbers of the same algorithms (the section above; Section 7.14).', '']
rows = []
pub = {s: pd.read_csv(os.path.join(PUB, f'{n}_mergedTable_VUS-PR.csv')) for s, n in (('M', 'multi'), ('U', 'uni'))}
for v in VERSIONS:
    r = {'version': f'`{v}`'}
    for s, lst in (('M', 'M-Eva'), ('U', 'U-Eva')):
        cols = [c for c in pub[s].columns if pub[s][c].dtype.kind == 'f' and c not in ('ts_len', 'anomaly_len',
                'num_anomaly', 'avg_anomaly_len', 'anomaly_ratio', 'point_anomaly', 'seq_anomaly')]
        means = pub[s][cols].mean()
        for score in ('pred', 'embed'):
            x = row(lst, v, 'trained', score)
            if x is None:
                r[f'{s} `{score}`'] = 'missing'
                continue
            r[f'{s} `{score}`'] = f'{x["VUS-PR"]:.3f} ({int((means > x["VUS-PR"]).sum()) + 1} of {len(means) + 1})'
    rows.append(r)
best = {s: (pub[s][[c for c in pub[s].columns if pub[s][c].dtype.kind == 'f' and c not in (
    'ts_len', 'anomaly_len', 'num_anomaly', 'avg_anomaly_len', 'anomaly_ratio', 'point_anomaly',
    'seq_anomaly')]].mean().sort_values(ascending=False)) for s in pub}
out += [md(pd.DataFrame(rows).set_index('version')), '',
        'Highest published means: multivariate ' + ', '.join(f'{k} {v:.3f}' for k, v in best['M'].head(3).items())
        + '; univariate ' + ', '.join(f'{k} {v:.3f}' for k, v in best['U'].head(3).items()) + '.', '']

# do the measures agree?
out += ['## Do the measures rank the versions alike?', '',
        'Spearman rank correlation, over the trained versions, between the mean VUS-PR and the mean of each other '
        'measure (score `pred`).', '']
rows = []
for name in SETS:
    d = pd.DataFrame({v: row(name, v, 'trained', 'pred')[MEASURES].astype(float) for v in VERSIONS
                      if row(name, v, 'trained', 'pred') is not None}).T
    r = {'set': f'TSB-AD-{name[0]} ({len(d)} versions)'}
    for m in MEASURES[1:]:
        r[m] = f'{spearmanr(d["VUS-PR"], d[m])[0]:+.2f}'
    rows.append(r)
out += [md(pd.DataFrame(rows).set_index('set')), '',
        'All means per list (the five lists and the two pooled sets), score type, and for trained and untrained '
        'runs: `results/leaderboard/tsb_nine_measures.csv`.', '']
report.append('#### Spearman rank correlation, over the trained versions, between the mean VUS-PR and the mean of '
              'each other measure (score `pred`)\n\n' + md(pd.DataFrame(rows).set_index('set')))
# does a comparison depend on the measure?
PAIRS = [(('vicreg', 'trained', 'pred'), ('lejepa', 'trained', 'pred')),
         (('lewm', 'trained', 'pred'), ('lejepa', 'trained', 'pred')),
         (('straight', 'trained', 'pred'), ('lejepa', 'trained', 'pred')),
         (('hepa', 'trained', 'pred'), ('lejepa', 'trained', 'pred')),
         (('ijepa', 'trained', 'pred'), ('lejepa', 'trained', 'pred')),
         (('lejepa', 'trained', 'pred'), ('lejepa', 'untrained', 'pred')),
         (('lejepa', 'trained', 'embed'), ('lejepa', 'trained', 'pred')),
         (('lejepa', 'trained', 'embed'), ('no network (raw patches)', '-', 'embed'))]


def name(spec):
    return spec[0] if spec[1] == '-' else f'`{spec[0]}`' + (', untrained' if spec[1] == 'untrained' else '') \
        + f', `{spec[2]}`'


out += ['## Does a comparison depend on the measure?', '',
        'Mean difference A − B over the series of a set, for each measure; in brackets the share of series on '
        'which A is better among those where the two differ. No tests: Sections 7.9 to 7.11 of the report test '
        'VUS-PR.', '']
rows = []
for set_name, lists in SETS.items():
    d = per_file[per_file.list.isin(lists)]
    for a, b in PAIRS:
        xa = d[(d.version == a[0]) & (d.training == a[1]) & (d.score == a[2])].set_index('file')[MEASURES]
        xb = d[(d.version == b[0]) & (d.training == b[1]) & (d.score == b[2])].set_index('file')[MEASURES]
        if len(xa) != sum(LISTS[l] for l in lists) or len(xb) != len(xa):
            continue
        diff = xa - xb.reindex(xa.index)
        r = {'set': f'TSB-AD-{set_name[0]}', 'A': name(a), 'B': name(b)}
        for m in MEASURES:
            x = diff[m].dropna()
            decided = int((x != 0).sum())
            r[m] = f'{x.mean():+.3f} ({100 * (x > 0).sum() / max(1, decided):.0f} %)'
        rows.append(r)
out += [md(pd.DataFrame(rows).set_index('set')), '']
report.append('#### Does a comparison depend on the measure? Mean difference A − B over the series of a set; in '
              'brackets the share of series on which A is better among those where the two differ. No tests.\n\n'
              + md(pd.DataFrame(rows).set_index('set')))
text = '\n'.join(out)
open(os.path.join(ROOT, 'LEADERBOARD.md'), 'w').write(text)
block = '\n\n'.join(report) + '\n'
open(os.path.join(ROOT, 'results', 'leaderboard', 'report_tables.md'), 'w').write(block)
narr = os.path.join(ROOT, 'results', 'leaderboard', 'narrative.md')
rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp).read()
B, E = '<!-- LB:BEGIN -->', '<!-- LB:END -->'
if os.path.exists(narr) and B in rep and E in rep:
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + open(narr).read().strip() + '\n\n' + block.strip() + '\n\n' \
        + rep[rep.index(E):]
    open(rp, 'w').write(rep)
    print('REPORT.md section 7.12 refreshed')
print(text[:3000])
print('...', len(table), 'rows in the CSV')
