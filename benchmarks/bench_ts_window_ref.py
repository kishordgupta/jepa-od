"""Reference scores for the scores of whole windows on the small benchmarks (REPORT.md section 7.17).

On the series and seeds of ``bench_ts_jepa_final.py --seeds 5``:

* three scores without a network: the Mahalanobis distance of every sub-sequence of the standardised series (step 1,
  flattened over the channels) to the mean and covariance of the sub-sequences of the training series, with the
  ridge of TSJEPAOD, averaged over the sub-sequences that cover a timestamp. The length is the patch of the
  benchmark (``raw-patch``: 5 or 10 timestamps), half a window (``raw-half``) or a window (``raw-window``: 60 or 100);
* PyOD's ``TimeSeriesOD`` with ``KNN`` and with ``AutoEncoder``, with the window of the benchmark, as in
  bench_ts.py. ``KNN`` and the scores without a network have no random part and are run once per series; the
  ``AutoEncoder`` is run with the seeds of the detector.

    python benchmarks/bench_ts_window_ref.py --out results/ts_window/ref.csv
"""
import os, sys, json, glob, time, warnings, argparse
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from pyod.utils.data import generate_ts_data
from pyod.models.ts_od import TimeSeriesOD

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--max-train', type=int, default=50000, help='training sub-sequences at most, evenly spaced')
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'ts_window', 'ref.csv'))
args = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.set_num_threads(args.threads)
SEEDS = range(args.seeds)
rows = []


def two_d(X):
    X = np.asarray(X, dtype=np.float64)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def units(X, length):
    """All sub-sequences of a series (n, C) as rows (n - length + 1, C * length)."""
    return np.lib.stride_tricks.sliding_window_view(X, length, axis=0).reshape(len(X) - length + 1, -1)


def cover_mean(w, n, length):
    """Scores of the sub-sequences (n - length + 1,) -> mean score of those covering each timestamp."""
    total, count = np.zeros(n + 1), np.zeros(n + 1)
    total[:len(w)] += w; total[length:length + len(w)] -= w
    count[:len(w)] += 1; count[length:length + len(w)] -= 1
    return np.cumsum(total)[:n] / np.cumsum(count)[:n]


def gauss(Xtr, Xte, length):
    """Xtr, Xte: standardised series (n, C). Returns the score of every timestamp of Xte."""
    T = units(Xtr, length)
    if len(T) > args.max_train:
        T = T[np.round(np.linspace(0, len(T) - 1, args.max_train)).astype(int)]
    D = T.shape[1]
    mean = T.mean(0)
    Z = T - mean
    cov = Z.T @ Z / max(len(T) - 1, 1)
    ridge = 1e-3 * max(np.trace(cov) / D, 1e-6)
    prec = np.linalg.inv(cov + ridge * np.eye(D))
    d = units(Xte, length) - mean
    return cover_mean(np.einsum('bi,bi->b', d @ prec, d), len(Xte), length)


def add(tag, name, y, s, seconds, protocol, seed):
    rows.append(dict(dataset=tag, model=name, auc=roc_auc_score(y, s), ap=average_precision_score(y, s),
                     time=seconds, protocol=protocol, seed=seed))


def raw_scores(tag, Xtr, Xte, yte, window, patch, protocol, seed):
    Xtr = two_d(Xtr)
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-8          # the standardisation of TSJEPAOD.fit
    Ztr = (Xtr - mean) / std
    Zte = Ztr if Xte is None else (two_d(Xte) - mean) / std
    for name, length in (('raw-patch', patch), ('raw-half', window // 2), ('raw-window', window)):
        t0 = time.time()
        add(tag, name, yte, gauss(Ztr, Zte, length), time.time() - t0, protocol, seed)


def pyod_detector(name, window, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    return TimeSeriesOD(name, window_size=window)


def pyod_scores(tag, Xtr, Xte, yte, window, protocol, seeds_ae, seed_knn):
    for name, seeds in (('KNN', [seed_knn]), ('AutoEncoder', seeds_ae)):
        for seed in seeds:
            t0 = time.time()
            clf = pyod_detector(name, window, seed).fit(Xtr)
            s = clf.decision_scores_ if Xte is None else clf.decision_function(Xte)
            add(tag, 'TSOD-' + name, yte, s, time.time() - t0, protocol, seed)


def save(tag):
    pd.DataFrame(rows).to_csv(args.out, index=False); print(tag, 'done', flush=True)


for nch, atype in [(1, 'point'), (1, 'subsequence'), (3, 'both')]:
    for seed in SEEDS:      # the seed makes the series; the AutoEncoder takes the same seed
        Xtr, Xte, ytr, yte = generate_ts_data(n_train=3000, n_test=1500, n_channels=nch, contamination=0.05,
                                              anomaly_type=atype, random_state=seed)
        tag = f'synthetic-{nch}ch-{atype}'
        raw_scores(tag, Xtr, Xte, yte, 60, 5, 'train/test', seed)
        pyod_scores(tag, Xtr, Xte, yte, 60, 'train/test', [seed], seed)
        save(f'{tag} {seed}')
labels = json.load(open(os.path.join(ROOT, 'data', 'nab', 'combined_windows.json')))
for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'nab', '*.csv'))):
    name = os.path.basename(f)[:-4]; df = pd.read_csv(f, parse_dates=['timestamp'])
    y = np.zeros(len(df), dtype=int)
    for a, b in labels[f'realKnownCause/{name}.csv']:
        y[(df.timestamp >= pd.Timestamp(a)) & (df.timestamp <= pd.Timestamp(b))] = 1
    X = df['value'].values.astype(float)
    raw_scores(f'NAB-{name}', X, None, y, 100, 10, 'transductive', 0)
    pyod_scores(f'NAB-{name}', X, None, y, 100, 'transductive', list(SEEDS), 0)
    save(f'NAB-{name}')
free = pd.read_csv(os.path.join(ROOT, 'data', 'skab', 'anomaly-free.csv'), sep=';')
feat = [c for c in free.columns if c not in ('datetime', 'anomaly', 'changepoint')]
Xtr = free[feat].values.astype(float)
fitted = []
for name, seeds in (('KNN', [0]), ('AutoEncoder', list(SEEDS))):
    for seed in seeds:
        t0 = time.time()
        fitted.append((name, seed, pyod_detector(name, 60, seed).fit(Xtr), time.time() - t0))
for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'skab', 'valve1_*.csv'))):
    te = pd.read_csv(f, sep=';'); Xte, yte = te[feat].values.astype(float), te['anomaly'].values.astype(int)
    tag = 'SKAB-' + os.path.basename(f)[:-4]
    raw_scores(tag, Xtr, Xte, yte, 60, 5, 'train-free/test', 0)
    for name, seed, clf, tfit in fitted:
        add(tag, 'TSOD-' + name, yte, clf.decision_function(Xte), tfit, 'train-free/test', seed)
    save(tag)
print('ALL DONE')
