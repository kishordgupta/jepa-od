"""Two real multivariate datasets that TSB-AD does not hold, written in the file format of TSB-AD.

``benchmarks/bench_tsb.py`` and ``benchmarks/eval_tsb.py`` read a series from one csv file whose last column is
``Label`` and whose name ends in ``_tr_<length of the training prefix>_1st_<index of the first anomaly>.csv``, and a
list of such files from ``TSB-AD-M-<list>.csv``. This script writes both for

* **ASD**, the Application Server Dataset of InterFusion (Li et al., KDD 2021): 12 servers, 19 metrics, 45 days at
  one value per five minutes; the first 30 days of a server are its training part and the last 15 its test part,
  with a label for every timestamp of the test part. A server is one series: training part, then test part.
  Files ``omi-<1..12>_{train,test,test_label}.pkl`` of
  https://github.com/zhhlee/InterFusion/tree/main/data/processed
* **HAI**, the HIL-based Augmented ICS security dataset (Shin et al.), versions 21.03 and 22.04: a testbed of a
  boiler, a turbine and a water-treatment process at one row per second, recorded in normal operation (training
  files) and under attacks (test files, with a label for every row). A test recording is one series. Its training
  prefix is the last ``--prefix`` rows (100,000, about 28 hours) of the last training recording of its version
  (``train3`` of 21.03, ``train6`` of 22.04); the recordings are separate sessions, so the prefix does not run
  into the test recording in time, and no training recording does. Files ``hai-21.03/{train3,test1..5}.csv.gz``
  and ``hai-22.04/{train6,test1..4}.csv`` (Git LFS) of https://github.com/icsdataset/hai (CC BY-SA 4.0)

    python -I benchmarks/prepare_real_sets.py --raw <folder with asd/, hai-21.03/, hai-22.04/> --out <folder>

writes ``<out>/sets/TSB-AD-M/<series>.csv``, ``<out>/lists/TSB-AD-M-{ASD,HAI21,HAI22}.csv`` and
``<out>/manifest.csv`` (one row per series: where it comes from, its size, its anomalies, and the SHA-256 of the
files it was made from). The data are third-party: run with ``-I``. The files of ASD are pickles; they are read
with an unpickler that knows three names of numpy and nothing else, so a file cannot run code.
"""
import argparse, csv, hashlib, os, pickle
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--raw', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--prefix', type=int, default=100000, help='rows of normal operation before a HAI test recording')
args = ap.parse_args()

ALLOWED = {('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', '_reconstruct')}


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f'{module}.{name} is not allowed')
        return super().find_class(module, name)


def array(path):
    with open(path, 'rb') as f:
        x = ArraysOnly(f).load()
    assert isinstance(x, np.ndarray) and x.dtype.kind == 'f', (path, type(x))
    return x


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stretches(label):
    return int(np.sum(np.diff(np.concatenate([[0], label])) == 1))


sets = os.path.join(args.out, 'sets', 'TSB-AD-M')
lists = os.path.join(args.out, 'lists')
os.makedirs(sets, exist_ok=True)
os.makedirs(lists, exist_ok=True)
manifest, names, count = [], {'ASD': [], 'HAI21': [], 'HAI22': []}, 0


def write(dataset, number, domain, values, label, train_len, columns, sources):
    """One series: the csv file, its name in the list of its dataset, and its row of the manifest."""
    global count
    count += 1
    assert len(values) == len(label) and not label[:train_len].any() and label.any()
    assert np.isfinite(values).all()
    name = f'{count:03d}_{dataset}_id_{number}_{domain}_tr_{train_len}_1st_{int(np.argmax(label))}.csv'
    frame = pd.DataFrame(values, columns=columns)
    frame['Label'] = label.astype(int)
    frame.to_csv(os.path.join(sets, name), index=False)
    names[dataset].append(name)
    constant = int((values[:train_len].std(axis=0) == 0).sum())
    manifest.append(dict(file=name, dataset=dataset, made_from=' + '.join(os.path.basename(s) for s in sources),
                         rows=len(values), channels=values.shape[1], train_len=train_len,
                         anomalous_rows=int(label.sum()), anomalous_stretches=stretches(label),
                         share_anomalous=round(float(label.mean()), 5), channels_constant_in_training=constant,
                         sha256=' + '.join(sha(s) for s in sources)))
    print(name, values.shape, 'anomalous rows', int(label.sum()), 'in', stretches(label), 'stretches;',
          constant, 'channels constant in the training prefix', flush=True)


# ---------------------------------------------------------------- ASD
for i in range(1, 13):
    paths = [os.path.join(args.raw, 'asd', f'omi-{i}_{part}.pkl') for part in ('train', 'test', 'test_label')]
    train, test, label = (array(p) for p in paths)
    assert train.ndim == 2 and test.ndim == 2 and train.shape[1] == test.shape[1] == 19 and label.shape == (len(test),)
    assert set(np.unique(label)) <= {0.0, 1.0}
    write('ASD', i, 'WebService', np.concatenate([train, test]).astype(np.float64),
          np.concatenate([np.zeros(len(train)), label]).astype(int), len(train),
          [f'metric_{k + 1}' for k in range(19)], paths)

# ---------------------------------------------------------------- HAI
for version, dataset, train_name, tests, attack, compressed in (
        ('hai-21.03', 'HAI21', 'train3', 5, 'attack', True), ('hai-22.04', 'HAI22', 'train6', 4, 'Attack', False)):
    def table(stem):
        path = os.path.join(args.raw, version, stem + ('.csv.gz' if compressed else '.csv'))
        frame = pd.read_csv(path)
        time = frame.columns[0]
        assert time in ('time', 'timestamp') and frame[time].is_monotonic_increasing, (path, time)
        features = [c for c in frame.columns[1:] if not c.lower().startswith('attack')]
        assert attack in frame.columns and set(frame[attack].unique()) <= {0, 1}
        return path, frame[features].to_numpy(np.float64), frame[attack].to_numpy(int), features

    train_path, train, train_label, columns = table(train_name)
    assert not train_label.any() and len(train) >= args.prefix
    prefix = train[-args.prefix:]
    for k in range(1, tests + 1):
        test_path, test, label, test_columns = table(f'test{k}')
        assert test_columns == columns
        write(dataset, k, 'Facility', np.concatenate([prefix, test]),
              np.concatenate([np.zeros(args.prefix, int), label]), args.prefix, columns, [train_path, test_path])

for dataset, files in names.items():
    pd.DataFrame({'file_name': files}).to_csv(os.path.join(lists, f'TSB-AD-M-{dataset}.csv'), index=False)
with open(os.path.join(args.out, 'manifest.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0]))
    w.writeheader()
    w.writerows(manifest)
print(count, 'series written')
