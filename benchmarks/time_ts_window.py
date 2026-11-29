"""What the scores of whole windows cost on the small benchmarks (REPORT.md section 7.17, not in its plan).

Fits the default detector with score='pred' and with score='window' one after the other on a synthetic series and
on the SKAB training recording, REPEATS times, and scores a test series; prints the median seconds.

    python benchmarks/time_ts_window.py > results/ts_window/timing.txt
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from jepa_od import TSJEPAOD
from pyod.utils.data import generate_ts_data

torch.set_num_threads(2)
REPEATS = 3
Xtr, Xte, _, _ = generate_ts_data(n_train=3000, n_test=1500, n_channels=1, contamination=0.05,
                                  anomaly_type='point', random_state=0)
free = pd.read_csv(os.path.join(ROOT, 'data', 'skab', 'anomaly-free.csv'), sep=';')
feat = [c for c in free.columns if c not in ('datetime', 'anomaly', 'changepoint')]
test = pd.read_csv(os.path.join(ROOT, 'data', 'skab', 'valve1_0.csv'), sep=';')[feat].values.astype(float)
for name, tr, te in (('synthetic, one channel, 3000 timestamps', Xtr, Xte),
                     (f'SKAB, 8 channels, {len(free)} timestamps', free[feat].values.astype(float), test)):
    for score in ('pred', 'window', 'multiscale'):
        fit, sc = [], []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            clf = TSJEPAOD(window_size=60, patch_len=5, score=score, random_state=0, verbose=0).fit(tr)
            t1 = time.perf_counter()
            clf.decision_function(te)
            fit.append(t1 - t0); sc.append(time.perf_counter() - t1)
        print(f'{name:42s} score={score:10s} fit {np.median(fit):6.2f}s  score {np.median(sc):5.2f}s', flush=True)
