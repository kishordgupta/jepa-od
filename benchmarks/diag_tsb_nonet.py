"""Scores without a network on TSB-AD, one factor at a time (REPORT.md section 7.15).

The default detector scores patches of 10 timestamps against one Gaussian and averages over the windows that cover
a timestamp; PyOD's ``TimeSeriesOD`` with ``KNN`` compares windows of 50 timestamps with their nearest training
windows and takes the largest. This script separates the three differences on the raw, standardised series:

* the unit: all sub-sequences of ``--lengths`` timestamps (step 1), flattened over the channels;
* the model of the training units: ``mah``, the Mahalanobis distance to their mean and covariance (the ridge of
  TSJEPAOD), or ``knn``, the distance to the 5th nearest training unit (the defaults of PyOD's KNN);
* the aggregation over the units that cover a timestamp: ``mean`` or ``max``.

Length 10 with ``mah`` and ``mean`` is the control "raw patches" of bench_tsb.py; length 50 with ``knn`` and ``max``
is PyOD's ``TimeSeriesOD(detector='KNN')``. Writes <out>/scores/<list>/nonet_L<length>/<file>.npz with the keys
knn_max, knn_mean, mah_max and mah_mean, for benchmarks/eval_tsb.py.

    python -I benchmarks/diag_tsb_nonet.py --data <folder with TSB-AD-M/ and TSB-AD-U/> \\
        --lists <TSB-AD clone>/Datasets/File_List --out <results folder> --shard 0 --shards 4 --device cuda:0
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

GROUPS = ('M-Eva', 'M-Tuning', 'U-Eva', 'U-Tuning', 'U-Rest')
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--out', required=True)
ap.add_argument('--groups', nargs='+', default=list(GROUPS))
ap.add_argument('--lengths', type=int, nargs='+', default=[10, 50, 100])
ap.add_argument('--k', type=int, default=5)
ap.add_argument('--max-train', type=int, default=0, help='use at most this many training units, evenly spaced')
ap.add_argument('--tag', default='nonet')
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--shards', type=int, default=1)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--budget', type=float, default=2.5e8, help='numbers in one block of distances or units')
args = ap.parse_args()
dev = torch.device(args.device)


def files(group):
    suite, split = group.split('-')
    read = lambda s: pd.read_csv(os.path.join(args.lists, f'TSB-AD-{suite}-{s}.csv'))['file_name'].tolist()
    if split == 'Rest':
        evaluation = set(read('Eva'))
        return [f for f in read('Eva-Full') if f not in evaluation]
    return read(split)


def units(X, length, start, stop):
    """Sub-sequences start..stop-1 of a series (n, C) as rows (stop - start, C * length)."""
    return X[start:stop + length - 1].unfold(0, length, 1).reshape(stop - start, -1)


def aggregate(w, n, length):
    """Scores of the units (n - length + 1,) -> largest and mean score of the units covering each timestamp."""
    big = F.max_pool1d(F.pad(w, (length - 1, length - 1), value=float('-inf'))[None, None], length, 1)[0, 0]
    total = torch.cumsum(F.pad(w.double(), (length, length - 1)), 0)
    count = torch.cumsum(F.pad(torch.ones_like(w, dtype=torch.float64), (length, length - 1)), 0)
    mean = (total[length:] - total[:-length]) / (count[length:] - count[:-length])
    assert len(big) == n and len(mean) == n
    return big, mean.float()


@torch.no_grad()
def score(X, train_len, length):
    n, C = X.shape
    D, m, t = C * length, n - length + 1, train_len - length + 1
    keep = torch.arange(t, device=dev)
    if args.max_train and t > args.max_train:
        keep = torch.linspace(0, t - 1, args.max_train, device=dev).round().long()
    block = max(1, int(args.budget // D))
    T = torch.cat([units(X, length, s, min(s + block, t)) for s in range(0, t, block)])[keep]
    # Mahalanobis distance, with the ridge of TSJEPAOD._calibrate
    mean = T.double().mean(0)
    Z = T.double() - mean
    cov = Z.T @ Z / max(len(T) - 1, 1)
    ridge = 1e-3 * max(float(torch.trace(cov)) / D, 1e-6)
    del Z
    cov.diagonal().add_(ridge)
    chol = torch.linalg.cholesky(cov)
    del cov
    sq = (T * T).sum(1)
    k = min(args.k, len(T))
    block = max(1, int(args.budget // max(len(T), D)))
    mah, knn = [], []
    for s in range(0, m, block):
        Q = units(X, length, s, min(s + block, m))
        sol = torch.linalg.solve_triangular(chol, (Q.double() - mean).T, upper=False)
        mah.append((sol * sol).sum(0).float())
        d2 = (Q * Q).sum(1, keepdim=True) + sq[None] - 2 * Q @ T.T
        knn.append(torch.topk(d2, k, dim=1, largest=False).values[:, -1].clamp_min(0).sqrt())
    out = {}
    for name, w in (('mah', torch.cat(mah)), ('knn', torch.cat(knn))):
        out[name + '_max'], out[name + '_mean'] = (v.cpu().numpy() for v in aggregate(w, n, length))
    return out


todo = [(g, f) for g in args.groups for f in files(g)]
size = {(g, f): os.path.getsize(os.path.join(args.data, 'TSB-AD-' + g.split('-')[0], f)) for g, f in todo}
todo = sorted(todo, key=lambda x: -size[x])[args.shard::args.shards]
print(len(todo), 'series', flush=True)
for i, (group, name) in enumerate(todo):
    paths = {L: os.path.join(args.out, 'scores', group, f'{args.tag}_L{L}', name[:-4] + '.npz') for L in args.lengths}
    if all(os.path.exists(p) for p in paths.values()):
        continue
    start = time.perf_counter()
    df = pd.read_csv(os.path.join(args.data, 'TSB-AD-' + group.split('-')[0], name)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    train_len = int(name[:-4].split('_')[-3])
    std = data[:train_len].std(axis=0)
    X = torch.from_numpy((data - data[:train_len].mean(axis=0)) / np.where(std < 1e-8, 1.0, std)).float().to(dev)
    for L, path in paths.items():
        if os.path.exists(path):
            continue
        try:
            out = score(X, train_len, L)
        except Exception as exc:   # a series whose training prefix is shorter than the unit, or out of memory
            print('FAILED', group, name, L, repr(exc)[:200], flush=True)
            torch.cuda.empty_cache()
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, **out)
        os.replace(tmp, path)
    print(f'{i + 1}/{len(todo)} {group} {name} n={len(data)} C={data.shape[1]} train={train_len} '
          f'{time.perf_counter() - start:.1f}s', flush=True)
print('ALL DONE', flush=True)
