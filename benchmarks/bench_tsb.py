"""TSJEPA on the TSB-AD benchmark (Liu and Paparrizos, NeurIPS 2024): anomaly scores.

TSB-AD has 180 multivariate (TSB-AD-M) and 350 univariate (TSB-AD-U) evaluation series, and publishes the
VUS-PR of its reference detectors on every one of them. This script follows the protocol of TSB-AD's
``benchmark_exp/Run_Detector_M.py`` for a semi-supervised detector: fit on the training prefix that the
file name gives (``..._tr_<n>_1st_<m>.csv``; it ends before the first anomaly in 476 of the 530 series), then score
the whole series. It writes the scores of the three
score types; ``benchmarks/eval_tsb.py`` turns them into TSB-AD's metrics.

``--split`` takes another list than the evaluation list: ``Tuning`` (20 multivariate and 48 univariate series, on
which TSB-AD's authors tuned their detectors) and, for the univariate set, ``Rest`` (the 472 series that are in
neither list: ``TSB-AD-U-Eva-Full.csv`` without the evaluation list). ``results/tsb_confirm_plan.md`` uses them.
``ASD``, ``HAI21`` and ``HAI22`` are lists of two real datasets outside TSB-AD, written in its file format by
``benchmarks/prepare_real_sets.py`` (``results/real_plan.md``); ``--data`` and ``--lists`` then point at its output.
``Const`` is the list of the multivariate series with a channel that is constant in the training prefix and has
another value later, written by ``benchmarks/prepare_const_list.py`` (``results/const_plan.md``).

``--const-readings`` fits ``jepa_od.TSJEPAOD`` with ``constant_channels='alarm'`` and saves three readings of the
`pred` score of the one fitted network: ``pred`` is what the class returns (the alarm added), ``pred_unit`` the
same without the alarm (``constant_channels='unit'``) and ``pred_amplify`` the score when every channel is divided
by its standard deviation in the prefix plus 1e-8 (``'amplify'``, the default of the class). ``embed`` and
``combined`` are saved without the alarm. With ``--window-scores`` as well, the detector is fitted with
``score='multiscale'`` and the three readings are those of that score: ``multiscale``, ``multiscale_unit`` and
``multiscale_amplify``; ``embed`` and ``window`` are saved without the alarm, and ``pred`` and ``combined`` are
not saved, since the threshold of the fit is then on the scale of another score.

The detector is the PyOD port (``pyod.models.ts_jepa.TSJEPA`` of the checkout given with ``--pyod``), with the
class defaults: no parameter is tuned on TSB-AD. With ``--jepa-od <this repository>`` it is ``jepa_od.TSJEPAOD``
instead, which also has the ten versions of 0.5.0 (REPORT.md section 7.11). Three things differ from the class, for speed on long series
(``Detector`` below): windows are scored ``--score-batch`` at a time instead of ``batch_size`` (64) at a time, they
are cut from a view of the series, and the Mahalanobis distance is one matrix product. Training is the class's own,
and the scores change by rounding only (``--check`` measures it against the class).

A version that keeps learning from the series it scores (``adajepa``) is run in two more ways that differ from the
class. With ``--adapt-device cpu`` the network is fitted on the GPU and moved to the CPU for every pass that adapts
(an update on one window takes about 16 ms on a GPU and 3 ms on one CPU core), and it is moved back afterwards. And
the `pred` and the `embed` score of a series are read from one such pass, not from one pass each.

    python -I benchmarks/bench_tsb.py --pyod <pyod checkout> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
        --lists <TSB-AD>/Datasets/File_List --suite M --variant lejepa --out <results folder>

The data files are third-party (https://www.thedatum.org/datasets/TSB-AD-M.zip and TSB-AD-U.zip); ``-I`` keeps
Python from importing anything from their folders.
"""
import argparse, csv, fcntl, gc, os, re, subprocess, sys, time, traceback
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ap = argparse.ArgumentParser()
ap.add_argument('--pyod', required=True, help='PyOD checkout that has pyod/models/ts_jepa.py')
ap.add_argument('--jepa-od', default=None,
                help='checkout of this repository: run jepa_od.TSJEPAOD instead of the PyOD port. The ten versions of '
                     '0.5.0 exist in the prototype only; for the sixteen older ones the two classes give the same scores')
ap.add_argument('--data', required=True, help='folder with TSB-AD-M/ and TSB-AD-U/')
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--suite', choices=('M', 'U'), required=True)
ap.add_argument('--split', default='Eva', choices=('Eva', 'Tuning', 'Rest', 'ASD', 'HAI21', 'HAI22', 'Const'))
ap.add_argument('--variant', default='lejepa')
ap.add_argument('--epochs', type=int, default=None, help='default: the class default (10); 0 = untrained control')
ap.add_argument('--seed', type=int, default=None, help='random_state; default: the class default (42)')
ap.add_argument('--mode', default='semi', choices=('semi', 'unsup'),
                help='semi: fit on the training prefix (the protocol); unsup: fit on the whole series')
ap.add_argument('--window', type=int, default=None, help='window_size; patch_len is a tenth of it')
ap.add_argument('--params', default='', help='further TSJEPA parameters, e.g. d_model=128,n_layers=4')
ap.add_argument('--variant-params', default='', help='variant_params as key=value,..., e.g. instance_norm=0')
ap.add_argument('--rawpatch', action='store_true',
                help='control without a network: the embedding of a patch is the patch itself, so the embed score '
                     'is the Mahalanobis distance of raw patches to those of the training prefix (pred is constant)')
ap.add_argument('--unit-const', action='store_true',
                help='ablation: a channel that is constant in the training data is scaled by 1 when scoring, as '
                     'sklearn.preprocessing.StandardScaler does, instead of by the 1e-8 the detector adds to the '
                     'standard deviation')
ap.add_argument('--window-scores', action='store_true',
                help="also save the scores 'window' and 'multiscale' of jepa_od 0.6.0 (needs --jepa-od). The fit is "
                     'the default one; the Gaussian of whole windows is fitted afterwards on the training series')
ap.add_argument('--const-readings', action='store_true',
                help="fit with constant_channels='alarm' and save the `pred` score of the three rules for channels "
                     'that are constant in the training data, from the one fitted network (needs --jepa-od)')
ap.add_argument('--tag', default=None, help='name of the output folder; default: built from the options')
ap.add_argument('--device', default='cuda')
ap.add_argument('--gpus', default=None,
                help='shared machine: GPU indices to choose from, e.g. 2,5,6,7. The run takes one on which no other '
                     'job computes (it waits for one), holds memory on that one only, and looks again before '
                     'every file: when another job has come to its GPU it stops with exit code 75, which frees '
                     'its memory there, and is to be started again (benchmarks/run_tsb.sh does)')
ap.add_argument('--resident', default='bench_tsb|VLLM|vllm|docling|embed|comfyui',
                help='with --gpus: pattern of the processes that do not make a GPU busy (these runs, idle services)')
ap.add_argument('--idle-mb', type=float, default=0,
                help='with --gpus: another job that holds at most this many MiB on a GPU does not make it busy '
                     '(a job that computes on other GPUs and only has an empty context on this one)')
ap.add_argument('--max-per-gpu', type=int, default=0,
                help='with --gpus: a run does not start on a GPU that already has this many of these runs; it '
                     'waits. 0 = no limit. With it a queue can be started with more runs than the free GPUs take: '
                     'the others start as GPUs become free')
ap.add_argument('--score-batch', type=int, default=2048)
ap.add_argument('--adapt-device', default=None,
                help='for a version that adapts while it scores (adajepa): the device of the passes that adapt, '
                     'e.g. cpu. The fit stays on --device. Default: the device of the fit')
ap.add_argument('--shard', default=None,
                help='IofN, e.g. 2of4: run only every N-th file of the list, starting with the I-th. The parts of a '
                     'list write into the same folder')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--only', default=None, help='run only the files whose name contains this text')
ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--check', action='store_true', help='also compare with the public decision_function')
ap.add_argument('--out', required=True)
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.pyod))
if args.gpus:
    # only these GPUs exist for this process, so it never holds memory on another one
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
import torch
if args.jepa_od:
    # only the time-series modules: importing the package also loads the tabular detectors, which need tqdm
    # through PyOD's base_dl
    import types
    package = types.ModuleType('jepa_od')
    package.__path__ = [os.path.join(os.path.abspath(args.jepa_od), 'jepa_od')]
    sys.modules['jepa_od'] = package
    from jepa_od.ts_jepa import TSJEPAOD as TSJEPA
else:
    from pyod.models.ts_jepa import TSJEPA
from pyod.models._ts_utils import validate_ts_input

torch.set_num_threads(args.threads)


class Detector(TSJEPA):
    """TSJEPA with cheaper scoring of long series, in ``fit`` as well. Training is untouched."""

    def _raw(self, patches, device, ctx, tgt):
        if args.rawpatch:
            for start in range(0, len(patches), args.score_batch):
                batch = patches[start:start + args.score_batch].numpy()
                yield np.zeros((len(batch),) + tuple(tgt.shape), dtype=np.float32), batch
            return
        # 2048 windows a time: 4.5 times faster on a GPU for a series of 200,000 timestamps
        train_batch, self.batch_size = self.batch_size, max(self.batch_size, args.score_batch)
        try:
            yield from super()._raw(patches, device, ctx, tgt)
        finally:
            self.batch_size = train_batch

    @staticmethod
    def _windows(X, window_size, step):
        # the same array as the class builds by indexing, from a view: a third of the time, half the memory
        view = sliding_window_view(X.astype(np.float32), window_size, axis=0)[::step]
        return np.ascontiguousarray(view.transpose(0, 2, 1))

    def _mahalanobis(self, h_all):
        # the class contracts three arrays in one einsum, which does not use BLAS
        diff = h_all - self.emb_mean_
        return np.einsum('...i,...i->...', diff @ self.emb_prec_, diff)

    _mahal = _mahalanobis   # the name of the method in jepa_od.TSJEPAOD

    # for a version that adapts while it scores
    _keep, _kept = False, None

    def _score_series(self, Xs, device):
        if args.adapt_device is None or not hasattr(self.model_, 'begin_pass'):
            return super()._score_series(Xs, device)
        home = next(self.model_.parameters()).device   # the pass that adapts runs on --adapt-device
        self.model_.to(args.adapt_device)
        try:
            return super()._score_series(Xs, torch.device(args.adapt_device))
        finally:
            self.model_.to(home)

    def _adapting(self, batches):
        # while _keep is set, the batches of the pass are kept and the next pass reads them again
        if self._kept is not None:
            yield from self._kept
            return
        kept = []
        for batch in super()._adapting(batches):
            if self._keep:
                kept.append(batch)
            yield batch
        if self._keep:
            self._kept = kept


KW = dict(variant=args.variant, device=args.device)
if args.epochs is not None:
    KW['epochs'] = args.epochs
if args.seed is not None:
    KW['random_state'] = args.seed
if args.window is not None:
    KW.update(window_size=args.window, patch_len=args.window // 10)
if args.rawpatch:
    KW.update(variant='lejepa', epochs=0)
if args.const_readings:
    assert args.jepa_od and not args.unit_const, '--const-readings needs --jepa-od and excludes --unit-const'
    KW['constant_channels'] = 'alarm'
MULTI = args.const_readings and args.window_scores   # the three readings of `multiscale`, not of `pred`
if MULTI:
    KW['score'] = 'multiscale'
for item in filter(None, args.params.split(',')):
    key, value = item.split('=')
    KW[key] = float(value) if '.' in value or 'e' in value else int(value)
if args.variant_params:
    def _value(v):   # a number where it reads as one, else the text itself (pred_score=action)
        try:
            return float(v) if '.' in v else int(v)
        except ValueError:
            return v
    KW['variant_params'] = {k: _value(v) for k, v in (item.split('=') for item in args.variant_params.split(','))}
tag = args.tag or '_'.join(filter(None, [
    'rawpatch' if args.rawpatch else args.variant,
    None if args.rawpatch else 'trained' if args.epochs is None else f'e{args.epochs}',
    f's{TSJEPA().random_state if args.seed is None else args.seed}', args.mode,
    None if args.window is None else f'w{args.window}', args.params.replace(',', '+').replace('=', '') or None,
    args.variant_params.replace(',', '+').replace('=', '') or None,
    'unitconst' if args.unit_const else None, 'win' if args.window_scores else None,
    'const' if args.const_readings else None]))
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
if args.shard:
    part, parts = (int(x) for x in args.shard.split('of'))
    files = files[part - 1::parts]
files = files[:args.limit]
cuda = args.device.startswith('cuda')
FIELDS = ['file', 'n', 'n_channels', 'train_len', 'fit_s', 'score_s', 'pred_invalid', 'nonfinite', 'gpu_peak_mb',
          'error']
log_path = os.path.join(out_dir, '_runs.csv')
try:
    with open(log_path, 'x', newline='') as f:   # the parts of a list (--shard) start together: only one writes it
        csv.writer(f).writerow(FIELDS)
except FileExistsError:
    pass


def sync():
    if cuda and torch.cuda.is_initialized():
        torch.cuda.synchronize(KW['device'])


def smi(what, fields):
    out = subprocess.run(['nvidia-smi', f'--query-{what}={fields}', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=60).stdout
    return [[x.strip() for x in line.split(',')] for line in out.splitlines() if line.strip()]


def pick_gpu(current):
    """A GPU of --gpus that has no job of somebody else. With a current GPU: that one as long as it still is such
    a GPU, else None. Without: the one with the fewest of these runs, below --max-per-gpu; None when there is
    none."""
    index = {uuid: int(i) for i, uuid in smi('gpu', 'index,uuid')}
    ours = {int(g): 0 for g in args.gpus.split(',')}
    busy = set()
    for uuid, pid, name, used in smi('compute-apps', 'gpu_uuid,pid,process_name,used_memory'):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                name += ' ' + f.read().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            pass
        gpu = index.get(uuid)
        if 'bench_tsb' in name:
            ours[gpu] = ours.get(gpu, 0) + (int(pid) != os.getpid())
        elif not re.search(args.resident, name):
            try:
                idle = float(used) <= args.idle_mb
            except ValueError:   # memory not reported
                idle = False
            if not idle:
                busy.add(gpu)
    free = [g for g in ours if g not in busy and g in index.values()]
    if current is not None:
        return current if current in free else None
    if args.max_per_gpu:
        free = [g for g in free if ours[g] < args.max_per_gpu]
    if not free:
        return None
    # runs that start together all see the same counts: the process id spreads them
    fewest = [g for g in free if ours[g] == min(ours[f] for f in free)]
    return fewest[os.getpid() % len(fewest)]


last_pick = [0.0, None]


def choose_device():
    """Take a GPU before the first file; later, at most every 20 seconds, stop if another job has come to it."""
    if not args.gpus:
        return
    if last_pick[1] is None:
        while True:
            # one run at a time chooses, and it is on its GPU (visible to nvidia-smi) before the next one counts
            with open(os.path.join(args.out, '.gpu_lock'), 'w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                gpu = pick_gpu(None)
                if gpu is not None:
                    KW['device'] = 'cuda:%d' % args.gpus.split(',').index(str(gpu))   # among the visible GPUs
                    torch.cuda.set_device(KW['device'])   # or PyTorch also opens the first visible GPU
                    torch.zeros(1, device=KW['device'])
                    time.sleep(1)
            if gpu is not None:
                break
            print('  no GPU of --gpus is free (another job on it, or --max-per-gpu of these runs); waiting',
                  flush=True)
            time.sleep(60 + os.getpid() % 60)
        last_pick[:] = [time.time(), gpu]
        print(f'  on GPU {gpu}', flush=True)
    elif time.time() - last_pick[0] > 20:
        if pick_gpu(last_pick[1]) != last_pick[1]:
            print(f'  another job has come to GPU {last_pick[1]}: stopping to free it', flush=True)
            sys.exit(75)
        last_pick[0] = time.time()


def run(name):
    df = pd.read_csv(os.path.join(args.data, f'TSB-AD-{args.suite}', name)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    train_len = int(name[:-4].split('_')[-3])
    row = dict(file=name, n=len(data), n_channels=data.shape[1], train_len=train_len)
    choose_device()
    if cuda and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(KW['device'])
    start = time.perf_counter()
    X_train = data[:train_len] if args.mode == 'semi' else data
    det = Detector(**KW).fit(X_train)
    if args.window_scores and not MULTI:   # with MULTI the fit has the score 'multiscale' and has done this
        det._calibrate_windows((validate_ts_input(X_train) - det.X_mean_) / det.X_std_, det._resolve_device())
    sync(); row['fit_s'] = time.perf_counter() - start
    if args.unit_const:
        # X_std_ is the standard deviation plus 1e-8; the training data of such a channel are all zero either way
        det.X_std_ = np.where(det.X_std_ <= 1.5e-8, 1.0, det.X_std_)

    # one pass per component; decision_function would repeat the first for every score type
    start = time.perf_counter()
    X_std = (validate_ts_input(data) - det.X_mean_) / det.X_std_
    device = det._resolve_device()
    det._keep = True   # a version that adapts: the pass for `pred` is read again for the other scores
    det.score = 'pred'; s_pred, ok_pred = det._score_series(X_std, device)
    det.score = 'embed'; s_emb, ok_emb = det._score_series(X_std, device)
    if args.window_scores:
        det.score = 'window'; s_win, ok_win = det._score_series(X_std, device)
        assert ok_win.all()
    det._keep, det._kept = False, None
    sync(); row['score_s'] = time.perf_counter() - start
    assert ok_emb.all()
    # what decision_function returns for score='pred' (the threshold of fit is on that scale) ...
    pred = np.where(ok_pred, s_pred, det.threshold_)
    # ... and what _score_series computes for score='combined'
    z_pred = (s_pred - det.comp_mean_[0]) / det.comp_std_[0]
    z_emb = (s_emb - det.comp_mean_[1]) / det.comp_std_[1]
    combined = np.where(ok_pred, 0.5 * (z_pred + z_emb), z_emb)
    if args.const_readings and not MULTI:
        # so far `pred` has no alarm: it is what constant_channels='unit' returns for this network
        pred_unit = pred
        if det.const_channels_.any():
            pred = pred + det.alarm_size_ * det._alarm_share(X_std)   # as decision_function adds it
        # 'amplify' on the same network: every channel divided by its standard deviation in the prefix plus 1e-8
        X_fit = validate_ts_input(X_train)
        X_amp = (validate_ts_input(data) - X_fit.mean(0)) / (X_fit.std(0) + 1e-8)
        det.score = 'pred'; s_amp, ok_amp = det._score_series(X_amp, device)
        pred_amplify = np.where(ok_amp, s_amp, det.threshold_)
    if args.check and not MULTI:
        det.score = 'pred'; assert np.array_equal(det.decision_function(data), pred)
        det.score = 'combined'; ref, ok = det._score_series(X_std, device)
        assert ok.all() and np.allclose(ref, combined, rtol=1e-6, atol=1e-9), np.abs(ref - combined).max()
        det.score = 'pred'
        # the class itself, which scores batch_size windows at a time
        start = time.perf_counter()
        plain = TSJEPA(**KW).fit(X_train)
        sync(); plain_fit = time.perf_counter() - start
        ref = plain.decision_function(data)
        sync(); plain_all = time.perf_counter() - start
        from scipy.stats import spearmanr
        print('  check ok: against the class, max difference %.1e of the score range, Spearman %.6f; the class '
              'takes %.1f s to fit and %.1f s to score once' % (
                  np.abs(ref - pred).max() / (ref.max() - ref.min()), spearmanr(ref, pred)[0], plain_fit,
                  plain_all - plain_fit), flush=True)
    scores = dict(pred=pred, embed=s_emb, combined=combined)
    if args.const_readings and not MULTI:
        scores.update(pred_unit=pred_unit, pred_amplify=pred_amplify)
    if args.window_scores:
        # what _score_series computes for score='multiscale'
        scores.update(window=s_win, multiscale=0.5 * (z_emb + (s_win - det.win_comp_mean_) / det.win_comp_std_))
        if args.check and not MULTI:
            det.score = 'multiscale'; ref, ok = det._score_series(X_std, device)
            assert ok.all() and np.allclose(ref, scores['multiscale'], rtol=1e-6, atol=1e-9)
            both = TSJEPA(**dict(KW, score='multiscale')).fit(X_train)
            for key in ('window', 'multiscale'):
                both.score = key
                ref = both.decision_function(data)
                print('  check ok: %s against the class fitted with score=multiscale, max difference %.1e of the '
                      'score range' % (key, np.abs(ref - scores[key]).max() / (ref.max() - ref.min())), flush=True)
    if MULTI:
        # so far `multiscale` has no alarm: it is what constant_channels='unit' returns for this network
        unit = scores['multiscale']
        alarm = unit + det.alarm_size_ * det._alarm_share(X_std) if det.const_channels_.any() else unit
        # 'amplify' on the same network: every channel divided by its standard deviation in the prefix plus 1e-8
        X_fit = validate_ts_input(X_train)
        X_amp = (validate_ts_input(data) - X_fit.mean(0)) / (X_fit.std(0) + 1e-8)
        det.score = 'embed'; e_amp, ok_e = det._score_series(X_amp, device)
        det.score = 'window'; w_amp, ok_w = det._score_series(X_amp, device)
        assert ok_e.all() and ok_w.all()
        amplify = 0.5 * ((e_amp - det.comp_mean_[1]) / det.comp_std_[1]
                         + (w_amp - det.win_comp_mean_) / det.win_comp_std_)
        det.score = 'multiscale'
        if args.check:
            ref = det.decision_function(data)   # one pass for both parts, and the alarm
            assert np.allclose(ref, alarm, rtol=1e-6, atol=1e-9), np.abs(ref - alarm).max()
            plain = TSJEPA(**KW).fit(X_train)   # the class itself, which scores batch_size windows at a time
            ref = plain.decision_function(data)
            from scipy.stats import spearmanr
            print('  check ok: multiscale with the alarm against the class, max difference %.1e of the score '
                  'range, Spearman %.6f' % (np.abs(ref - alarm).max() / (ref.max() - ref.min()),
                                            spearmanr(ref, alarm)[0]), flush=True)
        scores = dict(embed=s_emb, window=s_win, multiscale=alarm, multiscale_unit=unit, multiscale_amplify=amplify)
    row['pred_invalid'] = int((~ok_pred).sum())
    row['nonfinite'] = int(sum((~np.isfinite(s)).sum() for s in scores.values()))
    row['gpu_peak_mb'] = round(torch.cuda.max_memory_allocated(KW['device']) / 2 ** 20, 1) if cuda else 0
    tmp = os.path.join(out_dir, name[:-4] + '.tmp.npz')
    np.savez(tmp, **{k: v.astype(np.float32) for k, v in scores.items()})
    os.replace(tmp, os.path.join(out_dir, name[:-4] + '.npz'))
    del det
    if cuda:
        torch.cuda.empty_cache()   # hold no more than the context between files
    return row


for i, name in enumerate(files):
    if os.path.exists(os.path.join(out_dir, name[:-4] + '.npz')):
        continue
    for attempt in range(6):
        again = False
        try:
            row = run(name)
        except Exception as exc:
            traceback.print_exc()
            row = dict(file=name, error=repr(exc)[:300])
            # a shared GPU can be full for a moment (another run at its peak): such a file is tried again, up to
            # six times in all. The fit is seeded, so a later try gives the scores of an undisturbed run
            again = cuda and 'out of memory' in str(exc).lower() and attempt < 5
        if not again:
            break
        gc.collect()
        torch.cuda.empty_cache()
        print(f'  GPU memory full, try {attempt + 1} of 6 failed: waiting', flush=True)
        time.sleep(30 * (attempt + 1) + os.getpid() % 30)
    with open(log_path, 'a', newline='') as f:
        csv.DictWriter(f, FIELDS).writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f'{tag} {i + 1}/{len(files)} {name} ' + ' '.join(
        f'{k}={row[k]:.1f}' if isinstance(row.get(k), float) else f'{k}={row.get(k)}'
        for k in ('n', 'n_channels', 'train_len', 'fit_s', 'score_s', 'error') if row.get(k) is not None), flush=True)
print('ALL DONE')
