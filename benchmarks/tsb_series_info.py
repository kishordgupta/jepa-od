"""What every TSB-AD series of the study is like: its length and its anomalies, read from the labels alone.

    python -I benchmarks/tsb_series_info.py --data <folder with TSB-AD-M/ and TSB-AD-U/> \
        --lists <TSB-AD>/Datasets/File_List --out results/tsb/series_info.csv

One row per series of the five lists (results/tsb_confirm_plan.md): the number of timestamps, the length of the
training prefix, the share of timestamps that are labelled anomalous, the number of anomalous stretches and their
mean length. No score and no measure is read. ``-I`` keeps Python from importing anything from the data folders.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='folder with TSB-AD-M/ and TSB-AD-U/')
ap.add_argument('--lists', required=True, help="TSB-AD's Datasets/File_List folder")
ap.add_argument('--out', required=True)
args = ap.parse_args()


def file_list(suite, split):
    return pd.read_csv(os.path.join(args.lists, f'TSB-AD-{suite}-{split}.csv'))['file_name'].tolist()


LISTS = {'M-Eva': file_list('M', 'Eva'), 'M-Tuning': file_list('M', 'Tuning'), 'U-Eva': file_list('U', 'Eva'),
         'U-Tuning': file_list('U', 'Tuning')}
LISTS['U-Rest'] = [f for f in file_list('U', 'Eva-Full') if f not in set(LISTS['U-Eva'])]
rows = []
for lst, files in LISTS.items():
    for name in files:
        # the rows that the benchmark reads (bench_tsb.py): those without a missing value
        label = pd.read_csv(os.path.join(args.data, f'TSB-AD-{lst[0]}', name)).dropna().iloc[:, -1].values.astype(int)
        edges = np.diff(np.concatenate([[0], label, [0]]))   # +1 where a stretch starts, -1 after it ends
        stretches = int((edges == 1).sum())
        rows.append(dict(list=lst, file=name, n=len(label), train_len=int(name[:-4].split('_')[-3]),
                         anomaly_share=float(label.mean()), stretches=stretches,
                         mean_stretch=float(label.sum() / max(stretches, 1))))
pd.DataFrame(rows).to_csv(args.out, index=False)
print(len(rows), 'series written to', args.out)
