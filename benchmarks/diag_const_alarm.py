"""Exploratory: a third way to treat a channel that is constant in the training prefix, from stored scores.

Run on 2026-12-25, before ``TSJEPAOD(constant_channels=...)`` existed and before results/const_plan.md; that plan
says what was seen here. No detector is run: the `pred` scores of two stored readings of one run are read from
<results>/scores/<group>/<tag>/, and three more are computed from the unit reading and the data.

shipped : the detector as it is (a channel that is constant in the prefix is divided by 1e-8)
unit    : such a channel is divided by 1 (bench_tsb.py --unit-const)
alarm   : the unit score, raised by the spread of the unit scores on the training prefix at every timestamp where
          such a channel is outside the values it had in the prefix. Tried first
alarm_w : the same amount given to every window of 100 timestamps that holds such a row, and spread over
          timestamps as the detector spreads the score of a window: times the share of the windows over a
          timestamp that hold one. Tried after the result of ``alarm``
alarm_d : as alarm_w, the whole amount wherever that share is above zero

VUS-PR as in eval_tsb.py (whole series) and on the part after the prefix. Output: one csv per run, in
results/const/explore/ (<group>_<version>_s<seed>.csv).

    python -I benchmarks/diag_const_alarm.py --data <folder with TSB-AD-M/> --list <list csv> --results <results> \
        --group M-Eva --shipped lejepa_trained_s42_semi --unit lejepa_trained_s42_semi_unitconst \
        --module jepa_od/metrics.py --out results/const/explore/M-Eva_lejepa_s42.csv
"""
import argparse, importlib.util, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--list', required=True)
ap.add_argument('--results', required=True)
ap.add_argument('--group', required=True)
ap.add_argument('--shipped', required=True)
ap.add_argument('--unit', required=True)
ap.add_argument('--module', required=True)
ap.add_argument('--jobs', type=int, default=8)
ap.add_argument('--out', required=True)
args = ap.parse_args()
spec = importlib.util.spec_from_file_location('jepa_od_metrics', os.path.abspath(args.module))
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)


def scaled(score):
    score = np.asarray(score, dtype=np.float64).copy()
    finite = np.isfinite(score)
    if not finite.all():
        low, high = (score[finite].min(), score[finite].max()) if finite.any() else (0.0, 0.0)
        score = np.nan_to_num(score, nan=float(np.median(score[finite])) if finite.any() else 0.0, posinf=high,
                              neginf=low)
    low, high = score.min(), score.max()
    return (score - low) / (high - low) if high > low else np.zeros_like(score)


def vus_pr(label, score, window):
    if label.sum() == 0 or label.sum() == len(label):
        return float('nan')
    return float(fast.ts_metrics(label, scaled(score), window, metrics=('VUS-PR',))['VUS-PR'])


def task(name):
    stem = name[:-4]
    df = pd.read_csv(os.path.join(args.data, 'TSB-AD-M', name)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    label = df['Label'].astype(int).to_numpy()
    window = int(np.load(os.path.join(args.results, 'cache', 'M', stem + '.npz'))['window'])
    n_train = int(stem.split('_')[-3])
    train = data[:n_train]
    const = (train.std(0) + 1e-8) <= 1.5e-8            # the channels that --unit-const divides by 1
    low, high = train[:, const].min(0), train[:, const].max(0)
    out = (data[:, const] < low) | (data[:, const] > high)   # (n, number of such channels)
    moved = out.any(1)
    after = np.arange(len(data)) >= n_train
    row = dict(file=name, n=len(data), n_train=n_train, channels=data.shape[1], const=int(const.sum()),
               const_moving=int(out[after].any(0).sum()), moved_rows=int(moved[after].sum()),
               moved_in_prefix=int(moved[~after].sum()), rows_after=int(after.sum()),
               anomalous_after=int(label[after].sum()), moved_and_anomalous=int((moved & (label == 1) & after).sum()))
    s = {}
    for key, tag in (('shipped', args.shipped), ('unit', args.unit)):
        s[key] = np.load(os.path.join(args.results, 'scores', args.group, tag, stem + '.npz'))['pred'].astype(float)
    spread = np.nanmax(s['unit'][:n_train]) - np.nanmin(s['unit'][:n_train])
    s['alarm'] = s['unit'] + moved * spread
    # the same alarm given to every window of 100 timestamps that holds such a row, and spread over timestamps the
    # way the detector spreads a window's score: the share of the windows over a timestamp that hold one
    W, n = 100, len(data)
    c = np.concatenate([[0], np.cumsum(moved)])
    flag = (c[W:] - c[:-W]) > 0                        # window starting at i holds a moved row, i = 0 .. n - W
    cf = np.concatenate([[0], np.cumsum(flag)])
    t = np.arange(n)
    lo, hi = np.maximum(t - W + 1, 0), np.minimum(t, n - W)
    share = (cf[hi + 1] - cf[lo]) / (hi - lo + 1)
    s['alarm_w'] = s['unit'] + share * spread
    s['alarm_d'] = s['unit'] + (share > 0) * spread
    row['flagged_rows'] = int(((share > 0) & after).sum())
    row['flagged_and_anomalous'] = int(((share > 0) & (label == 1) & after).sum())
    for key, score in s.items():
        row[key] = vus_pr(label, score, window)
        row[key + '_after'] = vus_pr(label[after], score[after], window)
    return row


if __name__ == '__main__':
    files = pd.read_csv(args.list)['file_name'].tolist()
    with Pool(args.jobs) as pool:
        rows = pool.map(task, files, chunksize=1)
    out = pd.DataFrame(rows)
    # the two stored readings must repeat the numbers eval_tsb.py wrote
    for key, tag in (('shipped', args.shipped), ('unit', args.unit)):
        ref = pd.read_csv(os.path.join(args.results, 'metrics', args.group, tag + '.csv'))
        ref = ref[ref['score'] == 'pred'].set_index('file')['VUS-PR'].reindex(out['file']).to_numpy()
        print('%s %s: largest difference from the stored VUS-PR %.2e' % (args.group, key, np.nanmax(np.abs(ref - out[key]))))
    out.to_csv(args.out, index=False)
    print('wrote', args.out, len(out))
