"""The world-model controls of benchmarks/bench_tsb_wm.py on the three small benchmarks (synthetic, SKAB, NAB).

Same data, windows, seeds and protocols as benchmarks/bench_ts_jepa_final.py (15 synthetic series, one per seed in
each of three kinds; SKAB valve1 fitted on the anomaly-free recording; NAB realKnownCause fitted and scored
transductively; five seeds), block masks only, point-wise ROC-AUC. The network classes and the controls are those of
bench_tsb_wm.py, loaded from that file so that both use the same code.

    python benchmarks/bench_ts_wm_small.py --variant lewm --control shuffle --rollout --out results/ts_wm/lewm-shuffle.csv
"""
import argparse, glob, json, os, sys, time, types, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--variant', default='lejepa', choices=('lejepa', 'lewm'))
ap.add_argument('--control', default='none', choices=('none', 'frozen', 'shuffle', 'obs'))
ap.add_argument('--mask-mode', default='block', choices=('block', 'forecast'))
ap.add_argument('--rollout', action='store_true')
ap.add_argument('--epochs', type=int, default=None)
ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--out', required=True)
args = ap.parse_args()
torch.set_num_threads(args.threads)

# the definitions of bench_tsb_wm.py (everything before its run loop), with its options set from ours
src = open(os.path.join(ROOT, 'benchmarks', 'bench_tsb_wm.py')).read().split('\nKW = dict(')[0]
sys.argv = ['bench_tsb_wm.py', '--jepa-od', ROOT, '--data', '.', '--lists', '.', '--suite', 'M', '--out', '.',
            '--variant', args.variant, '--control', args.control, '--mask-mode', args.mask_mode, '--device', 'cpu',
            '--threads', str(args.threads)] + (['--rollout'] if args.rollout else [])
wm = {'__name__': 'bench_tsb_wm'}
exec(compile(src, 'bench_tsb_wm.py', 'exec'), wm)
Detector = wm['Detector']
from pyod.utils.data import generate_ts_data  # noqa: E402

KW = dict(variant=args.variant, mask_mode=args.mask_mode, device='cpu')
if args.epochs is not None:
    KW['epochs'] = args.epochs
rows = []


def scores_of(det, Xs):
    out = {}
    for sc in ('pred', 'embed'):
        det.score = sc
        s, ok = det._score_series(Xs, torch.device('cpu'))
        out[sc] = np.where(ok, s, np.nanmedian(s[ok]))
    if args.rollout:
        for key, val in det.rollout_scores(Xs, torch.device('cpu')).items():
            out[key] = np.where(np.isfinite(val), val, np.nanmedian(val))
    return out


def fit(Xtr, window, patch, seed):
    det = Detector(window_size=window, patch_len=patch, random_state=seed, **KW).fit(Xtr)
    if args.rollout:
        Xs = (np.asarray(Xtr, float).reshape(len(Xtr), -1) - det.X_mean_) / det.X_std_
        Wt = det._windows(Xs, det.window_size, max(1, det.patch_len // 2))
        if len(Wt) > det.max_train_windows:
            keep = np.random.RandomState(det.random_state).choice(len(Wt), det.max_train_windows, replace=False)
            Wt = Wt[np.sort(keep)]
        det.calibrate_rollout(torch.from_numpy(det._to_patches(Wt)), torch.device('cpu'))
    return det


def record(dataset, seed, det, X, y, protocol):
    Xs = (np.asarray(X, float).reshape(len(X), -1) - det.X_mean_) / det.X_std_
    for sc, s in scores_of(det, Xs).items():
        rows.append(dict(dataset=dataset, score=sc, seed=seed, auc=roc_auc_score(y, s), protocol=protocol))


for nch, atype in [(1, 'point'), (1, 'subsequence'), (3, 'both')]:
    for seed in range(args.seeds):
        Xtr, Xte, ytr, yte = generate_ts_data(n_train=3000, n_test=1500, n_channels=nch, contamination=0.05,
                                              anomaly_type=atype, random_state=seed)
        record(f'synthetic-{nch}ch-{atype}', seed, fit(Xtr, 60, 5, seed), Xte, yte, 'train/test')
    pd.DataFrame(rows).to_csv(args.out, index=False)
labels = json.load(open(os.path.join(ROOT, 'data', 'nab', 'combined_windows.json')))
for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'nab', '*.csv'))):
    name = os.path.basename(f)[:-4]
    df = pd.read_csv(f, parse_dates=['timestamp'])
    y = np.zeros(len(df), dtype=int)
    for a, b in labels[f'realKnownCause/{name}.csv']:
        y[(df.timestamp >= pd.Timestamp(a)) & (df.timestamp <= pd.Timestamp(b))] = 1
    X = df['value'].values.astype(float)
    for seed in range(args.seeds):
        record(f'NAB-{name}', seed, fit(X, 100, 10, seed), X, y, 'transductive')
    pd.DataFrame(rows).to_csv(args.out, index=False)
free = pd.read_csv(os.path.join(ROOT, 'data', 'skab', 'anomaly-free.csv'), sep=';')
feat = [c for c in free.columns if c not in ('datetime', 'anomaly', 'changepoint')]
fitted = {seed: fit(free[feat].values.astype(float), 60, 5, seed) for seed in range(args.seeds)}
for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'skab', 'valve1_*.csv'))):
    te = pd.read_csv(f, sep=';')
    for seed, det in fitted.items():
        record('SKAB-' + os.path.basename(f)[:-4], seed, det, te[feat].values.astype(float),
               te['anomaly'].values.astype(int), 'train-free/test')
pd.DataFrame(rows).to_csv(args.out, index=False)
print('ALL DONE', args.out)
