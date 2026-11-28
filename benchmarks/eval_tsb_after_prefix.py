"""VUS-PR on the part of each TSB-AD series that follows the training prefix.

benchmarks/eval_tsb.py scores the whole series, as TSB-AD does, and the training prefix is part of it. A detector
that was fitted on the prefix has seen those timestamps, and most prefixes hold no labelled anomaly, so low scores
there cost nothing. This script repeats four of the measures on the timestamps after the prefix only, to see whether
an order of detectors depends on that; it also counts the labelled anomalies inside the prefix. Reads
results/scores/<list>/<tag>/<file>.npz, the labels cached by eval_tsb.py and the VUS window from
results/metrics/<list>/<tag>.csv; writes results/metrics_after/<list>/<tag>.csv.

    python benchmarks/eval_tsb_after_prefix.py --results results/tsb --tags 'pyod_*' lejepa_trained_s42_semi
"""
import argparse, csv, glob, importlib.util, os, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True)
ap.add_argument('--tags', nargs='+', default=['*'], help='patterns of the score folders to evaluate')
ap.add_argument('--jobs', type=int, default=8)
ap.add_argument('--module', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'jepa_od',
                                                 'metrics.py'))
args = ap.parse_args()
# loaded by its path: importing the package would also load the detectors
spec = importlib.util.spec_from_file_location('jepa_od_metrics', os.path.abspath(args.module))
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)

MEASURES = ('VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC')
FIELDS = ['file', 'score'] + list(MEASURES) + ['n_after', 'anomalies_after', 'anomalies_prefix', 'nonfinite',
          'constant']


def scaled(score):
    """As in eval_tsb.py: +-inf to the ends of the finite range, NaN to the median, then min-max scaled."""
    score = np.asarray(score, dtype=np.float64).copy()
    finite = np.isfinite(score)
    nonfinite = int((~finite).sum())
    if nonfinite:
        low, high = (score[finite].min(), score[finite].max()) if finite.any() else (0.0, 0.0)
        score = np.nan_to_num(score, nan=float(np.median(score[finite])) if finite.any() else 0.0,
                              posinf=high, neginf=low)
    low, high = score.min(), score.max()
    return (score - low) / (high - low) if high > low else np.zeros_like(score), nonfinite, int(high <= low)


def task(job):
    group, tag, stem, window = job
    label = np.load(os.path.join(args.results, 'cache', group.split('-')[0], stem + '.npz'))['label'].astype(int)
    start = int(stem.split('_')[-3])  # the length of the training prefix, from the file name
    saved = np.load(os.path.join(args.results, 'scores', group, tag, stem + '.npz'))
    rows = []
    for name in saved.files:
        row = dict(file=stem + '.csv', score=name, n_after=len(label) - start, anomalies_after=int(label[start:].sum()),
                   anomalies_prefix=int(label[:start].sum()))
        try:
            score, row['nonfinite'], row['constant'] = scaled(saved[name][start:])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                row.update(fast.ts_metrics(label[start:], score, window, metrics=MEASURES))
        except Exception as exc:
            row['constant'] = repr(exc)[:200]
        rows.append(row)
    return group, tag, rows


if __name__ == '__main__':
    jobs = []
    for pattern in args.tags:
        for folder in sorted(glob.glob(os.path.join(args.results, 'scores', '*', pattern))):
            group, tag = folder.split(os.sep)[-2:]
            whole = pd.read_csv(os.path.join(args.results, 'metrics', group, tag + '.csv'))
            window = dict(zip(whole['file'], whole['window']))
            path = os.path.join(args.results, 'metrics_after', group, tag + '.csv')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', newline='') as f:
                csv.writer(f).writerow(FIELDS)
            for npz in sorted(glob.glob(os.path.join(folder, '*.npz'))):
                stem = os.path.basename(npz)[:-4]
                if not stem.endswith('.tmp') and stem + '.csv' in window:
                    jobs.append((group, tag, stem, int(window[stem + '.csv'])))
    jobs.sort(key=lambda job: -os.path.getsize(os.path.join(args.results, 'scores', job[0], job[1], job[2] + '.npz')))
    print(len(jobs), 'series to evaluate', flush=True)
    with Pool(args.jobs) as pool:
        for i, (group, tag, rows) in enumerate(pool.imap_unordered(task, jobs)):
            with open(os.path.join(args.results, 'metrics_after', group, tag + '.csv'), 'a', newline='') as f:
                csv.DictWriter(f, FIELDS).writerows(rows)
            if (i + 1) % 2000 == 0:
                print(i + 1, 'done', flush=True)
    print('ALL DONE')
