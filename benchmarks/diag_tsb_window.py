"""Does the JEPA detector lose on ECG and UCR series because it scores single patches? (REPORT.md section 7.15)

TSJEPAOD scores every patch token on its own: ``embed`` is the Mahalanobis distance of one token's embedding and
``pred`` the error of one predicted token. This script fits the detector as benchmarks/bench_tsb.py does and, from
the same network, also scores whole windows: the embeddings of the tokens of a window are concatenated and compared
with those of the training prefix, by the Mahalanobis distance (``win_mah``) or by the distance to the 5th nearest
training window (``win_knn``); ``tok_knn`` is the nearest-neighbour score of single tokens. A timestamp gets the
mean or the largest score of the windows (tokens) that cover it. Runs on a stratified sample of the series.

Writes <out>/scores/<list>/<tag>/<file>.npz with the keys pred, embed, win_mah_mean, win_mah_max, win_knn_mean,
win_knn_max, tok_knn_mean and tok_knn_max, for benchmarks/eval_tsb.py.

    python -I benchmarks/diag_tsb_window.py --repo <this repository> --data <folder with TSB-AD-M/ and TSB-AD-U/> \\
        --lists <TSB-AD clone>/Datasets/File_List --out <results folder> --tag win_trained --device cuda:0
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

GROUPS = ('M-Eva', 'M-Tuning', 'U-Eva', 'U-Tuning', 'U-Rest')
ECG = ('SVDB', 'MITDB', 'LTDB')
ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True, help='checkout of this repository (for jepa_od)')
ap.add_argument('--pyod', default=None, help='checkout of PyOD, when it is not installed')
ap.add_argument('--data', required=True)
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--out', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--params', default='', help='TSJEPAOD parameters, e.g. epochs=0 or window_size=100,patch_len=50')
ap.add_argument('--per-group', type=int, default=60, help='series drawn per group; every ECG series is used')
ap.add_argument('--sample-seed', type=int, default=0)
ap.add_argument('--k', type=int, default=5)
ap.add_argument('--max-train', type=int, default=50000, help='training units of the nearest-neighbour scores')
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--shards', type=int, default=1)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--budget', type=float, default=1e8, help='numbers in one block of distances')
args = ap.parse_args()
if args.pyod:
    sys.path.insert(0, os.path.abspath(args.pyod))
# only the time-series module, as in bench_tsb.py: the package also loads the tabular detectors, which need tqdm
import types
package = types.ModuleType('jepa_od')
package.__path__ = [os.path.join(os.path.abspath(args.repo), 'jepa_od')]
sys.modules['jepa_od'] = package
from jepa_od.ts_jepa import TSJEPAOD

dev = torch.device(args.device)
KW = dict(device=args.device)
for item in filter(None, args.params.split(',')):
    key, value = item.split('=')
    KW[key] = float(value) if '.' in value or 'e' in value else int(value)


def files(group):
    suite, split = group.split('-')
    read = lambda s: pd.read_csv(os.path.join(args.lists, f'TSB-AD-{suite}-{s}.csv'))['file_name'].tolist()
    if split == 'Rest':
        evaluation = set(read('Eva'))
        return [f for f in read('Eva-Full') if f not in evaluation]
    return read(split)


def sample():
    """Every ECG series, and --per-group series of each other kind (UCR, YAHOO, other, per suite)."""
    rng, chosen = np.random.RandomState(args.sample_seed), []
    for suite in ('M', 'U'):
        pool = [(g, f) for g in GROUPS if g[0] == suite for f in files(g)]
        kind = lambda f: 'ECG' if f.split('_')[1] in ECG else f.split('_')[1] if f.split('_')[1] in (
            'UCR', 'YAHOO') else 'other'
        for name in ('ECG', 'UCR', 'YAHOO', 'other'):
            part = sorted(x for x in pool if kind(x[1]) == name)
            if name != 'ECG' and len(part) > args.per_group:
                part = [part[i] for i in sorted(rng.choice(len(part), args.per_group, replace=False))]
            chosen += part
    return chosen


class Detector(TSJEPAOD):
    """TSJEPAOD that also keeps the token embeddings of every window of the series it scores last."""

    def _raw(self, patches, device, ctx, tgt):
        keep = getattr(self, 'keep_', None)
        train_batch, self.batch_size = self.batch_size, max(self.batch_size, 2048)
        try:
            for err, h_all in super()._raw(patches, device, ctx, tgt):
                if keep is not None:
                    keep.append(torch.from_numpy(h_all))
                yield err, h_all
        finally:
            self.batch_size = train_batch

    @staticmethod
    def _windows(X, window_size, step):
        view = sliding_window_view(X.astype(np.float32), window_size, axis=0)[::step]
        return np.ascontiguousarray(view.transpose(0, 2, 1))

    def _mahal(self, h_all):
        diff = h_all - self.emb_mean_
        return np.einsum('...i,...i->...', diff @ self.emb_prec_, diff)


def cover(w, n, length, sums=False):
    """Scores of the units starting at every timestamp -> largest and mean score of the units covering each one
    (with `sums`: the largest, the sum and the number of them)."""
    big = F.max_pool1d(F.pad(w, (length - 1, length - 1), value=float('-inf'))[None, None], length, 1)[0, 0]
    total = torch.cumsum(F.pad(w.double(), (length, length - 1)), 0)
    count = torch.cumsum(F.pad(torch.ones_like(w, dtype=torch.float64), (length, length - 1)), 0)
    total, count = total[length:] - total[:-length], count[length:] - count[:-length]
    assert len(big) == n and len(total) == n, (len(big), n)
    return (big, total, count) if sums else (big, (total / count).float())


@torch.no_grad()
def distances(Q, T):
    """(Mahalanobis distance of the rows of Q to the Gaussian of T, distance to the k-th nearest row of T)."""
    D = T.shape[1]
    mean = T.double().mean(0)
    Z = T.double() - mean
    cov = Z.T @ Z / max(len(T) - 1, 1)
    del Z
    cov.diagonal().add_(1e-3 * max(float(torch.trace(cov)) / D, 1e-6))
    chol = torch.linalg.cholesky(cov)
    del cov
    sq, k = (T * T).sum(1), min(args.k, len(T))
    block = max(1, int(args.budget // max(len(T), D)))
    mah, knn = [], []
    for s in range(0, len(Q), block):
        q = Q[s:s + block].to(dev)
        sol = torch.linalg.solve_triangular(chol, (q.double() - mean).T, upper=False)
        mah.append((sol * sol).sum(0).float())
        d2 = (q * q).sum(1, keepdim=True) + sq[None] - 2 * q @ T.T
        knn.append(torch.topk(d2, k, dim=1, largest=False).values[:, -1].clamp_min(0).sqrt())
    return torch.cat(mah), torch.cat(knn)


def thin(T):
    if len(T) > args.max_train:
        T = T[torch.linspace(0, len(T) - 1, args.max_train).round().long()]
    return T.to(dev)


todo = sample()
size = {x: os.path.getsize(os.path.join(args.data, 'TSB-AD-' + x[0].split('-')[0], x[1])) for x in todo}
todo = sorted(todo, key=lambda x: -size[x])[args.shard::args.shards]
print(len(todo), 'series', KW, flush=True)
for i, (group, name) in enumerate(todo):
    path = os.path.join(args.out, 'scores', group, args.tag, name[:-4] + '.npz')
    if os.path.exists(path):
        continue
    start = time.perf_counter()
    df = pd.read_csv(os.path.join(args.data, 'TSB-AD-' + group.split('-')[0], name)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    n, train_len = len(data), int(name[:-4].split('_')[-3])
    try:
        out = {}
        det = Detector(**KW)
        det.fit(data[:train_len])
        L, w = det.patch_len, det.window_size
        for key in ('pred', 'embed'):
            det.score, det.keep_ = key, [] if key == 'embed' else None
            out[key] = det.decision_function(data).astype(np.float32)
        H = torch.cat(det.keep_)                       # (windows, tokens, d): windows start at every timestamp
        det.keep_ = None
        m, P, d = H.shape
        t = train_len - w + 1                          # windows inside the training prefix
        W = H.reshape(m, P * d)
        mah, knn = distances(W, thin(W[:t]))
        (out['win_mah_max'], out['win_mah_mean']), (out['win_knn_max'], out['win_knn_mean']) = (
            [v.cpu().numpy() for v in cover(x, n, w)] for x in (mah, knn))
        # single tokens: the non-overlapping tokens of the training windows, and every token of every window
        tokens = thin(H[:t:L].reshape(-1, d))
        _, knn = distances(H.reshape(m * P, d), tokens)
        knn = knn.reshape(m, P)
        big = torch.full((n,), float('-inf'), device=dev)
        total, count = (torch.zeros(n, device=dev, dtype=torch.float64) for _ in range(2))
        for p in range(P):                             # token p of window i covers timestamps i + p*L .. + L - 1
            b, a, c = cover(knn[:, p], m + L - 1, L, sums=True)
            big[p * L:p * L + len(b)] = torch.maximum(big[p * L:p * L + len(b)], b)
            total[p * L:p * L + len(b)] += a
            count[p * L:p * L + len(b)] += c
        out['tok_knn_max'], out['tok_knn_mean'] = big.cpu().numpy(), (total / count).float().cpu().numpy()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, **out)
        os.replace(tmp, path)
        print(f'{i + 1}/{len(todo)} {group} {name} n={n} C={data.shape[1]} train={train_len} '
              f'{time.perf_counter() - start:.1f}s', flush=True)
    except Exception as exc:
        print('FAILED', group, name, repr(exc)[:300], flush=True)
    del det
    torch.cuda.empty_cache()
print('ALL DONE', flush=True)
