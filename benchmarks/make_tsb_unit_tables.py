"""Tables for the diagnosis of the scoring unit (REPORT.md section 7.15).

Why the default detector loses on the ECG and UCR series of TSB-AD: benchmarks/diag_tsb_nonet.py scores the raw
series without a network with three factors varied (length of the unit, Gaussian or nearest neighbour, mean or
max), on all 1070 series, and benchmarks/diag_tsb_window.py scores whole windows of the JEPA embeddings on a
stratified sample. Reads results/tsb/metrics/<list>/nonet_L<length>.csv and win_<run>.csv (benchmarks/eval_tsb.py).
Writes results/tsb_unit_tables.md and refreshes REPORT.md between the UNIT markers. Nothing here is a test.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tables import md

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'tsb')
SETS = {'M': ['M-Eva', 'M-Tuning'], 'U': ['U-Eva', 'U-Tuning', 'U-Rest']}
NAMES = {'M': 'multivariate', 'U': 'univariate'}
ECG = ('SVDB', 'MITDB', 'LTDB')
KINDS = ('ECG', 'UCR', 'YAHOO', 'other')
LENGTHS = (10, 50, 100)
cache = {}


def table(lst, tag):
    if (lst, tag) not in cache:
        path = os.path.join(R, 'metrics', lst, tag + '.csv')
        cache[lst, tag] = pd.read_csv(path).drop_duplicates(['file', 'score'], keep='last') \
            if os.path.exists(path) else None
    return cache[lst, tag]


def values(lists, tag, score, col='VUS-PR'):
    parts = [d[d.score == score].set_index('file')[col].astype(float)
             for d in (table(lst, tag) for lst in lists) if d is not None]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def kinds(index):
    source = pd.Series(index.str.split('_').str[1], index=index)
    return source.where(source.isin(['UCR', 'YAHOO']), 'other').mask(source.isin(ECG), 'ECG')


def by_kind(frame, total=True):
    """Mean of every column per kind of series, as text; the header carries the number of series."""
    kind = kinds(frame.index)
    out = {}
    for k in KINDS:
        if (kind == k).any():
            out[f'{k} ({int((kind == k).sum())})'] = frame[kind == k].mean()
    if total:
        out[f'all ({len(frame)})'] = frame.mean()
    return pd.DataFrame(out).apply(lambda col: col.map(lambda v: f'{v:.3f}'))


out = []
REFS = [('JEPA default, `pred` (Section 7.9)', 'lejepa_trained_s42_semi', 'pred'),
        ('JEPA default, `embed`', 'lejepa_trained_s42_semi', 'embed'),
        ('control "raw patches" of Section 7.9', 'rawpatch_s42_semi', 'embed'),
        ('PyOD `TimeSeriesOD` + `KNN` (Section 7.14)', 'pyod_TimeSeriesOD-KNN', 'score'),
        ('PyOD `TimeSeriesOD` + `AutoEncoder`', 'pyod_TimeSeriesOD-AutoEncoder', 'score')]

# 1. without a network, all series: unit length x model x aggregation
for s, lists in SETS.items():
    cols = {}
    for length in LENGTHS:
        for model, word in (('mah', 'Gaussian'), ('knn', 'nearest neighbour')):
            for agg in ('mean', 'max'):
                cols[f'{length} timestamps, {word}, {agg}'] = values(lists, f'nonet_L{length}', f'{model}_{agg}')
    for label, tag, score in REFS:
        cols[label] = values(lists, tag, score)
    frame = pd.DataFrame(cols)
    t = by_kind(frame)
    t.index.name = 'score without a network'
    same = (frame['50 timestamps, nearest neighbour, max'] - frame[REFS[3][0]]).abs()
    out.append(f'#### Without a network, {NAMES[s]} series ({len(frame)}): mean VUS-PR by kind of series. Unit: all '
               'sub-sequences of that many timestamps of the standardised series; Gaussian: Mahalanobis distance '
               'to the units of the training prefix; nearest neighbour: distance to the 5th nearest of them; mean '
               'or max over the units that cover a timestamp. ECG: SVDB, MITDB and LTDB. The row "50 timestamps, '
               f'nearest neighbour, max" is PyOD\'s `TimeSeriesOD` + `KNN` computed again (mean absolute difference '
               f'per series {same.mean():.4f}, largest {same.max():.3f}).\n\n' + md(t))

# 2. by the period TSB-AD estimates
for s, lists in SETS.items():
    period = values(lists, 'nonet_L10', 'mah_mean', 'window')
    bins = pd.cut(period, [0, 15, 60, 130, 1e9], labels=['up to 15', '16 to 60', '61 to 130', 'over 130'])
    rows = {'series': period.groupby(bins, observed=True).size().astype(str)}
    for length in LENGTHS:
        for model, word, agg in (('mah', 'Gaussian', 'mean'), ('knn', 'nearest neighbour', 'max')):
            rows[f'{length}, {word}, {agg}'] = values(lists, f'nonet_L{length}', f'{model}_{agg}').groupby(
                bins, observed=True).mean().map(lambda v: f'{v:.3f}')
    kind = pd.crosstab(bins, kinds(period.index))
    rows['kinds'] = kind.apply(lambda r: ', '.join(f'{k} {int(r[k])}' for k in KINDS if k in r and r[k]), axis=1)
    t = pd.DataFrame(rows)
    t.index.name = 'estimated period'
    out.append(f'#### Without a network, {NAMES[s]} series, by the period TSB-AD estimates for a series (the window '
               'of its VUS measures; 125 is also its value when it finds no period): mean VUS-PR for three unit '
               'lengths\n\n' + md(t))

# 3. inside the detector, on the sample
RUNS = [('default network, trained', 'win_trained'), ('default network, untrained', 'win_e0'),
        ('`window_size=100, patch_len=50`, trained', 'win_p50')]
SCORES = [('`pred` (one token)', 'pred'), ('`embed` (one token, Gaussian)', 'embed'),
          ('one token, nearest neighbour, mean', 'tok_knn_mean'), ('whole window, Gaussian, mean', 'win_mah_mean'),
          ('whole window, Gaussian, max', 'win_mah_max'), ('whole window, nearest neighbour, mean', 'win_knn_mean'),
          ('whole window, nearest neighbour, max', 'win_knn_max')]
weights = {}
for s, lists in SETS.items():
    kind_all = kinds(values(lists, 'nonet_L10', 'mah_mean').index)
    weights[s] = kind_all.value_counts()
    cols = {}
    for run, tag in RUNS:
        for label, key in SCORES:
            cols[f'{run}: {label}'] = values(lists, tag, key)
    frame = pd.DataFrame(cols)
    if not len(frame):
        continue
    for label, tag, score in [('raw series, 100 timestamps, Gaussian, mean', 'nonet_L100', 'mah_mean'),
                              ('raw series, 100 timestamps, nearest neighbour, mean', 'nonet_L100', 'knn_mean'),
                              ('raw series, 100 timestamps, nearest neighbour, max', 'nonet_L100', 'knn_max'),
                              REFS[3], REFS[4]]:
        frame[label + ' (same series)'] = values(lists, tag, score).reindex(frame.index)
    kind = kinds(frame.index)
    means = pd.DataFrame({k: frame[kind == k].mean() for k in KINDS if (kind == k).any()})
    # every kind weighted by its number of series in the whole set
    estimate = sum(means[k] * weights[s][k] for k in means.columns) / sum(weights[s][k] for k in means.columns)
    t = by_kind(frame, total=False)
    t[f'weighted to all {int(weights[s].sum())}'] = estimate.map(lambda v: f'{v:.3f}')
    t.index.name = 'score'
    stored = (frame[f'{RUNS[0][0]}: `pred` (one token)'] - values(lists, 'lejepa_trained_s42_semi', 'pred').reindex(
        frame.index)).abs().max()
    out.append(f'#### Inside the detector, a sample of {len(frame)} {NAMES[s]} series (every ECG series, 60 drawn of '
               'each other kind): mean VUS-PR. One token: the scores of the class, one patch at a time. Whole '
               'window: the embeddings of the tokens of a window, concatenated, against those of the windows of the '
               'training prefix. Last column: the kinds weighted by their number of series in the whole set, an '
               f'estimate from the sample. The `pred` score of this run differs from the stored one of Section 7.9 '
               f'by at most {stored:.4f}.\n\n' + md(t))

text = '\n\n'.join(out) + '\n'
with open(os.path.join(ROOT, 'results', 'tsb_unit_tables.md'), 'w') as f:
    f.write(text)
narrative = os.path.join(ROOT, 'results', 'tsb_unit_narrative.md')
report = os.path.join(ROOT, 'REPORT.md')
s = open(report).read()
if '<!-- UNIT:BEGIN -->' in s:
    head, rest = s.split('<!-- UNIT:BEGIN -->')
    tail = rest.split('<!-- UNIT:END -->')[1]
    body = (open(narrative).read().rstrip() + '\n\n' if os.path.exists(narrative) else '') + text
    open(report, 'w').write(head + '<!-- UNIT:BEGIN -->\n\n' + body + '\n<!-- UNIT:END -->' + tail)
print(text[:1500])
