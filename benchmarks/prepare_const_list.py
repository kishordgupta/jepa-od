"""Series with a channel that is constant in the training prefix, for results/const_plan.md.

For every series of the given lists (files in TSB-AD's format): the channels that have one value in all of the
training prefix, which is the rule of ``TSJEPAOD(constant_channels=...)``, how many of them have another value
later, and in which rows. Only the data are read; no detector is run.

    python -I benchmarks/prepare_const_list.py --data <folder with TSB-AD-M/> --lists <TSB-AD>/Datasets/File_List \
        --splits Eva Tuning --facts results/const/series_tsb.csv --write-list <folder>/TSB-AD-M-Const.csv
    python -I benchmarks/prepare_const_list.py --data <sets of prepare_real_sets.py> --lists <its lists> \
        --splits ASD HAI21 HAI22 --facts results/const/series_real.csv

``--write-list`` writes, as a list in TSB-AD's format, the series in which such a channel has another value after
the prefix: the series on which the three rules for these channels can differ.

Columns of the facts: ``const`` is the number of channels with one value in the prefix and ``const_eps`` the number
that ``bench_tsb.py --unit-const`` treats so (standard deviation of at most 5e-9), ``moving`` the number of the
former with another value after the prefix. The counts of rows are of the rows after the prefix: ``moved_rows``
have such a channel at another value, ``raised_rows`` lie in a window of ``--window`` timestamps that holds such a
row (the rows that ``constant_channels='alarm'`` raises), ``anomalous_rows`` are labelled anomalous.
"""
import argparse, os
from multiprocessing import Pool
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--lists', required=True)
ap.add_argument('--splits', nargs='+', required=True)
ap.add_argument('--facts', required=True)
ap.add_argument('--write-list', default=None)
ap.add_argument('--window', type=int, default=100, help='window_size of the detector')
ap.add_argument('--jobs', type=int, default=8)
args = ap.parse_args()


def facts(job):
    split, name = job
    df = pd.read_csv(os.path.join(args.data, 'TSB-AD-M', name)).dropna()
    X = df.iloc[:, :-1].values.astype(float)
    label = df['Label'].astype(int).to_numpy()
    n, W = len(X), args.window
    n_train = int(name[:-4].split('_')[-3])
    train = X[:n_train]
    const = train.max(0) == train.min(0)
    moved_c = X[:, const] != train[0, const]          # (n, number of such channels)
    moved = moved_c.any(1)
    # the rows of the windows that hold a moved row, as TSJEPAOD._alarm_share finds them (step 1)
    before = np.concatenate([[0], np.cumsum(moved)])
    starts = np.arange(0, n - W + 1)
    raised_w = (before[starts + W] - before[starts] > 0).astype(np.int64)
    hit = np.zeros(n + 1, dtype=np.int64)
    hit[starts] += raised_w
    hit[starts + W] -= raised_w
    raised = np.cumsum(hit)[:n] > 0
    after = np.arange(n) >= n_train
    anomalous = label == 1
    return dict(list=split, file=name, source=name.split('_')[1], n=n, train_len=n_train, channels=X.shape[1],
                const=int(const.sum()), const_eps=int(((train.std(0) + 1e-8) <= 1.5e-8).sum()),
                moving=int(moved_c[after].any(0).sum()), rows_after=int(after.sum()),
                moved_rows=int((moved & after).sum()), raised_rows=int((raised & after).sum()),
                anomalous_rows=int((anomalous & after).sum()), moved_anomalous=int((moved & anomalous & after).sum()),
                raised_anomalous=int((raised & anomalous & after).sum()),
                anomalous_in_prefix=int((anomalous & ~after).sum()), moved_in_prefix=int((moved & ~after).sum()))


if __name__ == '__main__':
    jobs = [(split, name) for split in args.splits
            for name in pd.read_csv(os.path.join(args.lists, f'TSB-AD-M-{split}.csv'))['file_name']]
    with Pool(args.jobs) as pool:
        table = pd.DataFrame(pool.map(facts, jobs, chunksize=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.facts)), exist_ok=True)
    table.to_csv(args.facts, index=False)
    hit = table[table.moving > 0]
    print(f'{len(table)} series, {int((table.const > 0).sum())} with a channel that is constant in the prefix, '
          f'{len(hit)} with one that has another value later; const and const_eps differ on '
          f'{int((table.const != table.const_eps).sum())} series')
    print(hit.groupby(['list', 'source']).agg(series=('file', 'size'), channels=('channels', 'median'),
                                              moving=('moving', 'median')).to_string())
    if args.write_list:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_list)), exist_ok=True)
        hit[['file']].rename(columns={'file': 'file_name'}).to_csv(args.write_list, index=False)
        print('wrote', args.write_list, len(hit))
