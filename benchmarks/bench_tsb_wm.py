"""World-model controls and a budget sweep of TSJEPAOD on TSB-AD (the paper's controls; exploratory).

Which part of a latent world model's surprise is learned? This script takes the default masked recipe (``lejepa``,
in-painting of a hidden block) and the next-state recipe ``lewm`` (LeWorldModel without actions: a per-patch encoder
and a causal predictor of the next patch embedding) and changes one thing at a time:

    --control frozen    the encoder keeps its random initialisation; only the predictor is trained. For ``lejepa``
                        the encoder is the tokenizer, the positions and the Transformer encoder; for ``lewm`` it is
                        the per-patch encoder (``tokenizer``), and the causal Transformer and its head are trained.
    --control shuffle   every training window has its patches in a random order (one permutation per window), so
                        the order of the series, its dynamics, cannot be learned; the patches themselves and what
                        occurs together in a window can. Everything fitted after training (error statistics,
                        Gaussians) uses the windows in their true order, as for the zero-epoch control.
    --control obs       the predictor predicts the raw (standardised) values of the hidden or next patch instead of
                        its embedding: a masked autoencoder (``lejepa``) or a patch forecaster (``lewm``) with the same
                        network, loss weights and budget. The embedding scores still use the encoder.
    --mask-mode forecast  ``lejepa`` hides the last block of a window instead of a block anywhere: the same network
                        and loss predicting the next three patches from the seven before them.
    --rollout           (``lewm``) open-loop scores: from the embeddings of the first half of a window the predictor
                        is rolled forward on its own predictions; ``rollH`` is the error at horizon H (1..N/2) and
                        ``rollmean`` the mean of the standardised errors of all horizons. ``tflate`` is the
                        teacher-forced error of the same patches (the second half of the window). With
                        ``--control obs`` the rollout feeds predicted observations back through the encoder.
    --epochs, --params  the budget and the size (e.g. d_model=256,n_layers=4,max_train_windows=20000,batch_size=256).

Protocol, data and output are those of benchmarks/bench_tsb.py (fit on the training prefix, score the whole series,
one .npz of score vectors per file, read by benchmarks/eval_tsb.py), whose cheaper scoring this script repeats. With
no option it gives the same scores as bench_tsb.py --jepa-od (``--check-ref`` compares with a stored file).

    python -I benchmarks/bench_tsb_wm.py --jepa-od <this repository> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
        --lists <TSB-AD>/Datasets/File_List --suite M --split Eva --variant lewm --control frozen --rollout \
        --window-scores --gpus 0,2,5,6,7 --out <results folder>
"""
import argparse, csv, os, re, subprocess, sys, time, traceback, types
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ap = argparse.ArgumentParser()
ap.add_argument('--jepa-od', required=True, help='checkout of this repository')
ap.add_argument('--pyod', default=None, help='PyOD checkout, if PyOD is not installed')
ap.add_argument('--data', required=True, help='folder with TSB-AD-M/ and TSB-AD-U/')
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--suite', choices=('M', 'U'), required=True)
ap.add_argument('--split', default='Eva', choices=('Eva', 'Tuning', 'Rest'))
ap.add_argument('--variant', default='lejepa', choices=('lejepa', 'lewm'))
ap.add_argument('--control', default='none', choices=('none', 'frozen', 'shuffle', 'obs'))
ap.add_argument('--mask-mode', default='block', choices=('block', 'forecast'))
ap.add_argument('--rollout', action='store_true')
ap.add_argument('--epochs', type=int, default=None, help='default: the class default (10); 0 = untrained')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--params', default='', help='further TSJEPAOD parameters, e.g. d_model=256,n_layers=4')
ap.add_argument('--window-scores', action='store_true', help="also the scores 'window' and 'multiscale'")
ap.add_argument('--tag', default=None)
ap.add_argument('--device', default='cuda')
ap.add_argument('--gpus', default=None, help='as in bench_tsb.py: GPUs to choose from; exit 75 when another job '
                                             'comes to the GPU (the wrapper starts the run again)')
ap.add_argument('--resident', default='bench_tsb|VLLM|vllm|docling|embed|comfyui')
ap.add_argument('--score-batch', type=int, default=2048)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--only', default=None)
ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--check-ref', default=None, help='folder of stored bench_tsb.py scores to compare with')
ap.add_argument('--out', required=True)
args = ap.parse_args()
if args.rollout and args.variant != 'lewm':
    ap.error('--rollout is for --variant lewm')
if args.mask_mode == 'forecast' and args.variant != 'lejepa':
    ap.error('--mask-mode forecast is for --variant lejepa')

if args.pyod:
    sys.path.insert(0, os.path.abspath(args.pyod))
if args.gpus:
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
import torch
import torch.nn as nn
import torch.nn.functional as F

# only the time-series modules (the package's __init__ also loads the tabular detectors, which need tqdm)
package = types.ModuleType('jepa_od')
package.__path__ = [os.path.join(os.path.abspath(args.jepa_od), 'jepa_od')]
sys.modules['jepa_od'] = package
from jepa_od.ts_jepa import TSJEPAOD, validate_ts_input
from jepa_od._nets import JEPACore, _gather_tokens
from jepa_od._variant_nets import NextLatentCore

torch.set_num_threads(args.threads)


# ----------------------------------------------------------------------------------------------------------------
# networks of the observation-space control
# ----------------------------------------------------------------------------------------------------------------
class ObsJEPACore(JEPACore):
    """``lejepa``'s network whose predictor outputs the raw values of the hidden patches (a masked autoencoder).
    ``h_all`` is still the encoder's embedding of every patch (SIGReg and the embedding scores use it)."""

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, target_mode='sigreg', **kwargs)
        self.pred_out = nn.Linear(self.pred_out.in_features, in_dim)

    def forward(self, x, ctx_idx, tgt_idx):
        tokens = self.embed(x)
        h_ctx = self.encoder(_gather_tokens(tokens, ctx_idx))
        h_all = self.encoder(tokens)
        return self.predict(h_ctx, ctx_idx, tgt_idx), _gather_tokens(x, tgt_idx), h_all

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        B = x.shape[0]
        K, m = tgt_idx.shape
        tokens = self.embed(x)
        h_all = self.encoder(tokens)
        ctx = ctx_idx.to(x.device).repeat(B, 1)
        tgt = tgt_idx.to(x.device).repeat(B, 1)
        h_ctx = self.encoder(_gather_tokens(tokens.repeat_interleave(K, dim=0), ctx))
        pred = self.predict(h_ctx, ctx, tgt)
        err = (pred - _gather_tokens(x.repeat_interleave(K, dim=0), tgt)).pow(2).mean(-1)
        return err.view(B, K, m), h_all


class ObsNextCore(NextLatentCore):
    """``lewm``'s network whose causal predictor outputs the raw values of the next patch (a patch forecaster).
    SIGReg stays on the per-patch embeddings ``z``, which the embedding scores use."""

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        self.head = nn.Linear(self.d_model, in_dim)

    def forward(self, x):
        z = self.tokenizer(x)
        y = self._causal(z)
        return self.head(y)[:, :-1], x[:, 1:], [z], y


def causal_step(model, seq):
    """``lewm``'s predictor on a prefix of a window: the prediction for the patch after the last one."""
    T = seq.size(1)
    y = model.backbone.layers(seq + model.pos[:T], mask=model.causal[:T, :T])
    return model.head(model.backbone.norm(y)[:, -1])


@torch.no_grad()
def rollout_errors(model, x, k, obs):
    """Open-loop errors (B, N - k) of the patches k..N-1 from the first k, and the teacher-forced ones."""
    N = x.size(1)
    z = model.tokenizer(x)
    seq = z[:, :k]
    errs = []
    for h in range(1, N - k + 1):
        nxt = causal_step(model, seq)
        if obs:   # the forecast is an observation: compare raw values, feed back its embedding
            errs.append((nxt - x[:, k + h - 1]).pow(2).mean(-1))
            nxt = model.tokenizer(nxt)
        else:
            errs.append((nxt - z[:, k + h - 1]).pow(2).mean(-1))
        seq = torch.cat([seq, nxt[:, None]], 1)
    pred, tgt, _, _ = model(x)
    tf = (pred - tgt).pow(2).mean(-1)[:, k - 1:]          # teacher-forced errors of patches k..N-1
    return torch.stack(errs, 1), tf


# ----------------------------------------------------------------------------------------------------------------
# the detector
# ----------------------------------------------------------------------------------------------------------------
class Detector(TSJEPAOD):
    """TSJEPAOD with the controls, and bench_tsb.py's cheaper scoring of long series."""

    def _build_model(self, n_tokens, n_channels):
        if args.control != 'obs':
            return super()._build_model(n_tokens, n_channels)
        token_dim = self.patch_len * n_channels
        size = dict(d_model=self.d_model, n_heads=self.n_heads, n_layers=self.n_layers, dropout=self.dropout,
                    encoder_norm=self.encoder_norm_)
        if self.variant == 'lewm':
            return ObsNextCore(n_tokens, token_dim, **size)
        return ObsJEPACore(n_tokens, token_dim, pred_layers=self.pred_layers, **size)

    def _train(self, patches, device):
        model = self.model_
        if args.control == 'frozen':
            frozen = [model.tokenizer] + ([model.encoder] if self.variant == 'lejepa' else [])
            for module in frozen:
                for p in module.parameters():
                    p.requires_grad_(False)
            if self.variant == 'lejepa':
                model.pos.requires_grad_(False)
            self.n_frozen_ = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        if args.control == 'shuffle':
            g = torch.Generator().manual_seed(self.random_state + 7)
            perm = torch.rand(patches.shape[:2], generator=g).argsort(1)
            patches = torch.gather(patches, 1, perm[..., None].expand_as(patches))
        before = [p.detach().clone() for p in model.parameters() if not p.requires_grad]
        super()._train(patches, device)
        after = [p for p in model.parameters() if not p.requires_grad]
        assert all(torch.equal(a, b) for a, b in zip(before, after)), 'a frozen parameter changed'

    def _raw(self, patches, device, ctx, tgt):
        train_batch, self.batch_size = self.batch_size, max(self.batch_size, args.score_batch)
        try:
            yield from super()._raw(patches, device, ctx, tgt)
        finally:
            self.batch_size = train_batch

    @staticmethod
    def _windows(X, window_size, step):
        view = sliding_window_view(X.astype(np.float32), window_size, axis=0)[::step]
        return np.ascontiguousarray(view.transpose(0, 2, 1))

    def _mahal(self, h_all):
        diff = h_all - self.emb_mean_
        return np.einsum('...i,...i->...', diff @ self.emb_prec_, diff)

    # -- rollouts ------------------------------------------------------------------------------------------------
    def _rollout_raw(self, patches, device):
        k = self.n_tokens_ // 2
        bs = max(8, args.score_batch)
        for s in range(0, len(patches), bs):
            roll, tf = rollout_errors(self.model_, patches[s:s + bs].to(device), k, args.control == 'obs')
            yield roll.cpu().numpy().astype(np.float64), tf.cpu().numpy().astype(np.float64)

    def calibrate_rollout(self, patches, device):
        R, T = zip(*self._rollout_raw(patches, device))
        R, T = np.concatenate(R), np.concatenate(T)
        self.roll_mean_, self.roll_std_ = R.mean(0), np.maximum(R.std(0), 1e-8)

    def rollout_scores(self, Xs, device):
        """Per-timestamp scores: rollH for every horizon, rollmean, tflate."""
        n = Xs.shape[0]
        W = self._windows(Xs, self.window_size, self.step)
        patches = torch.from_numpy(self._to_patches(W))
        L, k, P = self.patch_len, self.n_tokens_ // 2, self.n_tokens_
        H = P - k
        acc = np.zeros((H + 2, n))
        cnt = np.zeros((H + 2, n))
        within = np.arange(L)
        start = 0
        for roll, tf in self._rollout_raw(patches, device):
            B = len(roll)
            w0 = np.arange(start, start + B) * self.step
            start += B
            z = (roll - self.roll_mean_) / self.roll_std_
            for h in range(H):
                idx = (w0[:, None] + (k + h) * L + within).reshape(-1)
                c = np.bincount(idx, minlength=n)
                for row, val in ((h, roll[:, h]), (H, z[:, h]), (H + 1, tf[:, h])):
                    acc[row] += np.bincount(idx, weights=np.repeat(val, L), minlength=n)
                    cnt[row] += c
        out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        names = ['roll%d' % (h + 1) for h in range(H)] + ['rollmean', 'tflate']
        return {name: out[i] for i, name in enumerate(names)}


KW = dict(variant=args.variant, device=args.device, random_state=args.seed, mask_mode=args.mask_mode)
if args.epochs is not None:
    KW['epochs'] = args.epochs
for item in filter(None, args.params.split(',')):
    key, value = item.split('=')
    KW[key] = float(value) if '.' in value or 'e' in value else int(value)
name = args.variant + ('-fc' if args.mask_mode == 'forecast' else '') + \
    ('' if args.control == 'none' else '-' + args.control)
tag = args.tag or '_'.join(filter(None, [
    name, 'trained' if args.epochs is None else f'e{args.epochs}', f's{args.seed}', 'semi',
    args.params.replace(',', '+').replace('=', '') or None, 'win' if args.window_scores else None,
    'roll' if args.rollout else None]))
out_dir = os.path.join(args.out, 'scores', f'{args.suite}-{args.split}', tag)
os.makedirs(out_dir, exist_ok=True)


def file_list(split):
    return pd.read_csv(os.path.join(args.lists, f'TSB-AD-{args.suite}-{split}.csv'))['file_name'].tolist()


if args.split == 'Rest':
    evaluation = set(file_list('Eva'))
    files = [f for f in file_list('Eva-Full') if f not in evaluation]
else:
    files = file_list(args.split)
if args.only:
    files = [f for f in files if args.only in f]
files = files[:args.limit]
cuda = args.device.startswith('cuda')
FIELDS = ['file', 'n', 'n_channels', 'train_len', 'fit_s', 'score_s', 'pred_invalid', 'nonfinite', 'gpu_peak_mb',
          'n_params', 'n_frozen', 'error']
log_path = os.path.join(out_dir, '_runs.csv')
if not os.path.exists(log_path):
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(FIELDS)


def sync():
    if cuda and torch.cuda.is_initialized():
        torch.cuda.synchronize(KW['device'])


def smi(what, fields):
    out = subprocess.run(['nvidia-smi', f'--query-{what}={fields}', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=60).stdout
    return [[x.strip() for x in line.split(',')] for line in out.splitlines() if line.strip()]


def pick_gpu(current):
    index = {uuid: int(i) for i, uuid in smi('gpu', 'index,uuid')}
    ours = {int(g): 0 for g in args.gpus.split(',')}
    busy = set()
    for uuid, pid, pname in smi('compute-apps', 'gpu_uuid,pid,process_name'):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                pname += ' ' + f.read().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            pass
        gpu = index.get(uuid)
        if 'bench_tsb' in pname:
            ours[gpu] = ours.get(gpu, 0) + (int(pid) != os.getpid())
        elif not re.search(args.resident, pname):
            busy.add(gpu)
    free = [g for g in ours if g not in busy and g in index.values()]
    if current in free or not free:
        return current if free else None
    fewest = [g for g in free if ours[g] == min(ours[f] for f in free)]
    return fewest[os.getpid() % len(fewest)]


last_pick = [0.0, None]


def choose_device():
    if not args.gpus:
        return
    if last_pick[1] is None:
        while True:
            gpu = pick_gpu(None)
            if gpu is not None:
                break
            print('  every GPU of --gpus has another job on it; waiting', flush=True)
            time.sleep(120)
        last_pick[:] = [time.time(), gpu]
        KW['device'] = 'cuda:%d' % args.gpus.split(',').index(str(gpu))
        torch.cuda.set_device(KW['device'])
        print(f'  on GPU {gpu}', flush=True)
    elif time.time() - last_pick[0] > 20:
        if pick_gpu(last_pick[1]) != last_pick[1]:
            print(f'  another job has come to GPU {last_pick[1]}: stopping to free it', flush=True)
            sys.exit(75)
        last_pick[0] = time.time()


def run(fname):
    df = pd.read_csv(os.path.join(args.data, f'TSB-AD-{args.suite}', fname)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    train_len = int(fname[:-4].split('_')[-3])
    row = dict(file=fname, n=len(data), n_channels=data.shape[1], train_len=train_len)
    choose_device()
    if cuda and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(KW['device'])
    start = time.perf_counter()
    X_train = data[:train_len]
    det = Detector(**KW).fit(X_train)
    device = det._resolve_device()
    Xs_train = (validate_ts_input(X_train) - det.X_mean_) / det.X_std_
    if args.window_scores:
        det._calibrate_windows(Xs_train, device)
    if args.rollout:
        tstep = det.train_step or max(1, det.patch_len // 2)
        Wt = det._windows(Xs_train, det.window_size, tstep)
        if len(Wt) > det.max_train_windows:   # the windows the network was trained on
            keep = np.random.RandomState(det.random_state).choice(len(Wt), det.max_train_windows, replace=False)
            Wt = Wt[np.sort(keep)]
        det.calibrate_rollout(torch.from_numpy(det._to_patches(Wt)), device)
    sync(); row['fit_s'] = time.perf_counter() - start
    row['n_params'] = sum(p.numel() for p in det.model_.parameters())
    row['n_frozen'] = getattr(det, 'n_frozen_', 0)

    start = time.perf_counter()
    X_std = (validate_ts_input(data) - det.X_mean_) / det.X_std_
    det.score = 'pred'; s_pred, ok_pred = det._score_series(X_std, device)
    det.score = 'embed'; s_emb, ok_emb = det._score_series(X_std, device)
    assert ok_emb.all()
    pred = np.where(ok_pred, s_pred, det.threshold_)
    z_pred = (s_pred - det.comp_mean_[0]) / det.comp_std_[0]
    z_emb = (s_emb - det.comp_mean_[1]) / det.comp_std_[1]
    scores = dict(pred=pred, embed=s_emb, combined=np.where(ok_pred, 0.5 * (z_pred + z_emb), z_emb))
    if args.window_scores:
        det.score = 'window'; s_win, ok_win = det._score_series(X_std, device)
        assert ok_win.all()
        scores.update(window=s_win, multiscale=0.5 * (z_emb + (s_win - det.win_comp_mean_) / det.win_comp_std_))
    if args.rollout:
        for key, val in det.rollout_scores(X_std, device).items():
            scores[key] = np.where(np.isfinite(val), val, np.nanmedian(val) if np.isfinite(val).any() else 0.0)
    sync(); row['score_s'] = time.perf_counter() - start
    if args.check_ref:
        ref = np.load(os.path.join(args.check_ref, fname[:-4] + '.npz'))
        for key in ref.files:
            a, b = ref[key].astype(np.float64), scores[key].astype(np.float64)
            rel = np.abs(a - b).max() / max(np.ptp(a), 1e-12)
            print(f'  check-ref {key}: max difference {rel:.1e} of the range', flush=True)
    row['pred_invalid'] = int((~ok_pred).sum())
    row['nonfinite'] = int(sum((~np.isfinite(s)).sum() for s in scores.values()))
    row['gpu_peak_mb'] = round(torch.cuda.max_memory_allocated(KW['device']) / 2 ** 20, 1) if cuda else 0
    tmp = os.path.join(out_dir, fname[:-4] + '.tmp.npz')
    np.savez(tmp, **{k: v.astype(np.float32) for k, v in scores.items()})
    os.replace(tmp, os.path.join(out_dir, fname[:-4] + '.npz'))
    del det
    if cuda:
        torch.cuda.empty_cache()
    return row


for i, fname in enumerate(files):
    if os.path.exists(os.path.join(out_dir, fname[:-4] + '.npz')):
        continue
    try:
        row = run(fname)
    except Exception as exc:
        traceback.print_exc()
        row = dict(file=fname, error=repr(exc)[:300])
    with open(log_path, 'a', newline='') as f:
        csv.DictWriter(f, FIELDS).writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f'{tag} {i + 1}/{len(files)} {fname} ' + ' '.join(
        f'{k}={row[k]:.1f}' if isinstance(row.get(k), float) else f'{k}={row.get(k)}'
        for k in ('n', 'n_channels', 'train_len', 'fit_s', 'score_s', 'error') if row.get(k) is not None), flush=True)
print('ALL DONE')
