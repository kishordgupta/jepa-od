"""PyOD's own time-series detectors on TSB-AD, at their class defaults: anomaly scores.

The detectors are the classes of ``pyod/models/ts_*.py`` in the PyOD checkout given with ``--pyod``: ``LSTMAD``,
``AnomalyTransformer``, ``MatrixProfile``, ``SpectralResidual``, ``KShape``, ``SAND``, and the wrapper
``TimeSeriesOD`` around eight tabular detectors, named by PyOD's shortcut strings. Nothing is passed to a
constructor but the name of the wrapped detector, so every window size, network size and training budget is the
class default. The protocol is the one of ``benchmarks/bench_tsb.py``: fit on the training prefix of a series (its
length is in the file name), score the whole series. ``MatrixProfile`` cannot score new data and is fitted on the
whole series. Every channel is standardised with the mean and standard deviation of the training prefix first (a
channel that is constant there is divided by 1); the JEPA detector does that inside ``fit``.

Every (detector, series) pair runs in a process of its own with a fixed number of threads, and is stopped at
``--limit-s`` seconds of wall time; that is then recorded as its error. GPU work (``AnomalyTransformer`` only) goes
to the GPUs of ``--gpus`` and leaves a GPU on which somebody else starts to compute.

    python -I benchmarks/bench_tsb_pyod.py --pyod <PyOD checkout> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
        --lists <TSB-AD clone>/Datasets/File_List --out <results folder> --gpus 2,5,6,7 --cpus 108

Output: <results>/scores/<list>/pyod_<detector>/<file>.npz with one vector, ``score``, and ``_runs.csv`` there
(seconds, peak memory, error), where ``benchmarks/eval_tsb.py`` finds them.
"""
import argparse, csv, json, os, subprocess, sys, tempfile, time

WRAPPED = ('IForest', 'KNN', 'PCA', 'AutoEncoder', 'LOF', 'HBOS', 'ECOD', 'COPOD')   # inside TimeSeriesOD
DEDICATED = ('LSTMAD', 'AnomalyTransformer', 'MatrixProfile', 'SpectralResidual', 'KShape', 'SAND')
DETECTORS = tuple('TimeSeriesOD-' + name for name in WRAPPED) + DEDICATED
GROUPS = ('M-Eva', 'M-Tuning', 'U-Eva', 'U-Tuning', 'U-Rest')
THREADS = {'TimeSeriesOD-KNN': 8, 'TimeSeriesOD-LOF': 8, 'TimeSeriesOD-PCA': 4, 'TimeSeriesOD-AutoEncoder': 2,
           'LSTMAD': 2, 'AnomalyTransformer': 2}   # the others are single-threaded code
ON_GPU = ('AnomalyTransformer',)   # LSTMAD is written for the CPU; the small AutoEncoder is run there as well
FIELDS = ['file', 'n', 'n_channels', 'train_len', 'fit_s', 'score_s', 'nonfinite', 'rss_gb', 'threads', 'error']

ap = argparse.ArgumentParser()
ap.add_argument('--pyod', required=True, help='PyOD checkout with pyod/models/ts_*.py')
ap.add_argument('--data', required=True, help='folder with TSB-AD-M/ and TSB-AD-U/')
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--out', required=True)
ap.add_argument('--detectors', default=','.join(DETECTORS))
ap.add_argument('--groups', default=','.join(GROUPS))
ap.add_argument('--limit-s', type=float, default=14400, help='wall time allowed for one series')
ap.add_argument('--cpus', type=int, default=64, help='threads in use at a time')
ap.add_argument('--mem-gb', type=float, default=500, help='estimated memory in use at a time')
ap.add_argument('--gpus', default='', help='GPU indices for the detectors that use one')
ap.add_argument('--per-gpu', type=int, default=5, help='runs on one GPU at a time')
ap.add_argument('--resident', default='VLLM|vllm|docling|embed|comfyui',
                help='names of GPU processes that are always there and do not count as somebody computing')
ap.add_argument('--sample', type=int, default=None, help='only this many series of a list, spread over its sizes')
ap.add_argument('--prefix', default='pyod_', help='prefix of the output folders')
ap.add_argument('--one', nargs=3, metavar=('DETECTOR', 'LIST', 'FILE'), help='run one series (used by the script)')
args = ap.parse_args()


def tqdm_stub():
    """PyOD's deep detectors import tqdm for a progress bar only; without the package the bar is left out."""
    try:
        import tqdm   # noqa: F401
    except ImportError:
        import types
        from importlib.machinery import ModuleSpec
        stub = types.ModuleType('tqdm')
        stub.__spec__ = ModuleSpec('tqdm', None)   # torch asks importlib whether tqdm is there
        stub.trange = lambda *a, **k: range(*a)
        stub.tqdm = lambda iterable=None, *a, **k: iterable
        sys.modules['tqdm'] = stub


def build(name):
    if name.startswith('TimeSeriesOD-'):
        from pyod.models.ts_od import TimeSeriesOD
        return TimeSeriesOD(detector=name.split('-', 1)[1])
    module = dict(LSTMAD='ts_lstm', AnomalyTransformer='ts_anomaly_transformer', MatrixProfile='ts_matrix_profile',
                  SpectralResidual='ts_spectral_residual', KShape='ts_kshape', SAND='ts_sand')[name]
    return getattr(__import__('pyod.models.' + module, fromlist=[name]), name)()


def one(detector, group, name):
    import resource
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.abspath(args.pyod))
    tqdm_stub()
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    np.random.seed(42)
    torch.manual_seed(42)
    df = pd.read_csv(os.path.join(args.data, 'TSB-AD-' + group.split('-')[0], name)).dropna()
    data = df.iloc[:, :-1].values.astype(float)
    train_len = int(name[:-4].split('_')[-3])
    row = dict(file=name, n=len(data), n_channels=data.shape[1], train_len=train_len)
    std = data[:train_len].std(axis=0)
    X = (data - data[:train_len].mean(axis=0)) / np.where(std < 1e-8, 1.0, std)
    det = build(detector)
    start = time.perf_counter()
    if detector == 'MatrixProfile':   # transductive: it scores the series it is fitted on
        score = det.fit(X).decision_scores_
        row['fit_s'], row['score_s'] = time.perf_counter() - start, 0.0
    else:
        det.fit(X[:train_len])
        row['fit_s'] = time.perf_counter() - start
        start = time.perf_counter()
        score = det.decision_function(X)
        row['score_s'] = time.perf_counter() - start
    score = np.asarray(score, dtype=np.float64)
    assert score.shape == (len(data),), score.shape
    row['nonfinite'] = int((~np.isfinite(score)).sum())
    row['rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    out_dir = os.path.join(args.out, 'scores', group, args.prefix + detector)
    tmp = os.path.join(out_dir, f'{name[:-4]}.{os.getpid()}.tmp.npz')
    np.savez(tmp, score=score)
    os.replace(tmp, os.path.join(out_dir, name[:-4] + '.npz'))
    print('ROW ' + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def file_list(group):
    import pandas as pd
    suite, split = group.split('-')
    read = lambda s: pd.read_csv(os.path.join(args.lists, f'TSB-AD-{suite}-{s}.csv'))['file_name'].tolist()
    if split == 'Rest':
        evaluation = set(read('Eva'))
        return [f for f in read('Eva-Full') if f not in evaluation]
    return read(split)


def shape_of(group, name):
    """Length and number of channels, from the size of the file and its header (the file is not read)."""
    path = os.path.join(args.data, 'TSB-AD-' + group.split('-')[0], name)
    with open(path) as f:
        channels = len(f.readline().split(',')) - 1
        line = len(f.readline()) or 1
    return max(1, os.path.getsize(path) // line), channels


def memory_gb(detector, n, channels):
    """A generous estimate of the peak memory of a run, for the scheduler only."""
    window = 100 if detector == 'AnomalyTransformer' else 50
    if detector.startswith('TimeSeriesOD-') or detector in ('LSTMAD', 'AnomalyTransformer'):
        cells = n * window * channels * 8 * (10 if detector.endswith(('ECOD', 'COPOD')) else 5)
        if detector == 'LSTMAD':
            cells += n * window * 64 * 4 * 8
        return 3 + cells / 1e9
    return 3 + n * window * 8 * 6 / 1e9


def foreign_gpus(mine):
    """GPUs of --gpus on which a process computes that is neither resident nor one of this script's."""
    import re
    try:
        uuids = dict(line.split(', ') for line in subprocess.run(
            ['nvidia-smi', '--query-gpu=uuid,index', '--format=csv,noheader'], capture_output=True, text=True,
            timeout=30).stdout.strip().splitlines())
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,name', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception:
        return set()
    busy = set()
    for line in apps:
        uuid, pid, name = line.split(', ', 2)
        if int(pid) not in mine and not re.search(args.resident, name):
            busy.add(uuids.get(uuid))
    return busy


def schedule():
    gpus = [g for g in args.gpus.split(',') if g]
    tasks, logs, known = [], {}, {}
    for group in args.groups.split(','):
        files = file_list(group)
        shapes = {f: shape_of(group, f) for f in files}
        if args.sample:   # spread over the sizes (length times channels), largest included
            ordered = sorted(files, key=lambda f: shapes[f][0] * shapes[f][1])
            files = [ordered[round(i * (len(ordered) - 1) / max(1, args.sample - 1))] for i in range(args.sample)]
        for detector in args.detectors.split(','):
            assert detector in DETECTORS, detector
            out_dir = os.path.join(args.out, 'scores', group, args.prefix + detector)
            os.makedirs(out_dir, exist_ok=True)
            logs[group, detector] = os.path.join(out_dir, '_runs.csv')
            if not os.path.exists(logs[group, detector]):
                with open(logs[group, detector], 'w', newline='') as f:
                    csv.writer(f).writerow(FIELDS)
            with open(logs[group, detector], newline='') as f:
                known[group, detector] = {row['file'] for row in csv.DictReader(f)}
            for name in files:   # a series with a row is done, also when the row is an error
                if name not in known[group, detector]:
                    n, channels = shapes[name]
                    tasks.append(dict(detector=detector, group=group, name=name, n=n, channels=channels,
                                      threads=THREADS.get(detector, 1), mem=memory_gb(detector, n, channels),
                                      gpu=detector in ON_GPU and bool(gpus)))
    tasks.sort(key=lambda t: -t['n'] * t['channels'])   # the long ones first
    print(len(tasks), 'runs to do', flush=True)
    running, done, last_look, avoid = [], 0, 0.0, set()
    total = len(tasks)

    def finish(task, error=None):
        nonlocal done
        task['stdout'].seek(0)
        lines = task['stdout'].read().decode(errors='replace').strip().splitlines()
        task['stdout'].close()
        row = next((json.loads(line[4:]) for line in reversed(lines) if line.startswith('ROW ')), None)
        if row is None or error:
            tail = ' | '.join(lines[-3:])[-300:]
            row = dict(file=task['name'], n=task['n'], n_channels=task['channels'],
                       error=error or f'exit {task["proc"].returncode}: {tail}')
        row['threads'] = task['threads']
        with open(logs[task['group'], task['detector']], 'a', newline='') as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        done += 1
        print(f'{done}/{total} {task["group"]} {task["detector"]} ' + ' '.join(
            f'{k}={v}' for k, v in row.items() if v is not None), flush=True)

    while tasks or running:
        now = time.time()
        if gpus and now - last_look > 30:   # leave a GPU on which somebody else has started to compute
            last_look = now
            avoid = foreign_gpus({t['proc'].pid for t in running})
            for task in [t for t in running if t.get('on') in avoid]:
                task['proc'].kill(); task['proc'].wait(); task['stdout'].close()
                running.remove(task)
                tasks.insert(0, task)
                print(f'left GPU {task["on"]}: {task["detector"]} {task["name"]} goes back to the queue', flush=True)
        for task in list(running):
            code = task['proc'].poll()
            if code is None and now - task['start'] > args.limit_s:
                task['proc'].kill(); task['proc'].wait()
                running.remove(task)
                finish(task, f'time limit of {args.limit_s:.0f} s')
            elif code is not None:
                running.remove(task)
                finish(task)
        cpu, mem = sum(t['threads'] for t in running), sum(t['mem'] for t in running)
        for task in list(tasks):
            if cpu >= args.cpus:
                break
            if cpu + task['threads'] > args.cpus or (running and mem + task['mem'] > args.mem_gb):
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', CUDA_DEVICE_ORDER='PCI_BUS_ID')
            if task['gpu']:
                load = {g: sum(t.get('on') == g for t in running) for g in gpus if g not in avoid}
                free = [g for g in load if load[g] < args.per_gpu]
                if not free:
                    continue
                task['on'] = min(free, key=load.get)
                env['CUDA_VISIBLE_DEVICES'] = task['on']
            for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                env[name] = str(task['threads'])
            task['stdout'] = tempfile.TemporaryFile()
            passed = [x for flag in ('--pyod', '--data', '--lists', '--out', '--prefix')
                      for x in (flag, getattr(args, flag[2:]))]
            task['proc'] = subprocess.Popen(
                [sys.executable, '-I', os.path.abspath(__file__)] + passed
                + ['--one', task['detector'], task['group'], task['name']],
                stdout=task['stdout'], stderr=subprocess.STDOUT, env=env)
            task['start'] = time.time()
            tasks.remove(task)
            running.append(task)
            cpu, mem = cpu + task['threads'], mem + task['mem']
        time.sleep(0.5)
    print('ALL DONE')


if __name__ == '__main__':
    if args.one:
        one(*args.one)
    else:
        schedule()
