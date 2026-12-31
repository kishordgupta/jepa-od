# Benchmark your own JEPA variant

You have a new JEPA variant and want to know how it does. The [benchmark study](study.md) ran
47 [versions of `TSJEPAOD`](variants.md) on the 1070 series of TSB-AD under one protocol, and it keeps
the result of every single series in the repository. (The four newest versions, `'pireg'`, `'atlas'`,
`'l2wm'` and `'ananke'`, were benchmarked after this page was written. Their results are stored in the
same form, and [](choosing.md) says what they showed; the numbers of this page are those of the 47
before them.) Run your variant under the same protocol and you
can compare it, series by series, with each of the 47, with its own network before training and with
detectors that have no network at all.

The steps are: put the variant into the detector, get the data, run it trained and untrained, compare,
and read the result with care.

## The protocol

Every stored number was made this way. A number of yours can be compared with them only if it is made
the same way.

| | |
|---|---|
| task | anomaly detection in time series without labels: one score per timestamp, higher = more abnormal |
| data | [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (Liu and Paparrizos, NeurIPS 2024), in the five lists below |
| fit | on the training prefix of a series: its first `n` timestamps, where `n` is in the file name (`..._tr_<n>_1st_<m>.csv`). The labels are not used |
| score | the whole series, with `score='pred'`, the latent prediction error. It was the default up to version 0.11, so it has to be set |
| settings | otherwise the defaults of `TSJEPAOD`: windows of 100 timestamps in patches of 10, a Transformer of width 64 with 2 layers, 10 epochs on at most 5000 windows, `random_state=42`. Nothing is tuned on TSB-AD |
| measure | VUS-PR, the measure TSB-AD ranks by, computed by `jepa_od.metrics` with TSB-AD's choice of window (`acf_window` of the first channel), on the scores in single precision. The other eight measures are stored too |
| control | the same network with `epochs=0`, which shows what training adds |

| list | series | what it is |
|---|---|---|
| `M-Tuning` | 20 | multivariate; the list on which TSB-AD's authors tuned their detectors |
| `M-Eva` | 180 | multivariate; TSB-AD's evaluation list |
| `U-Tuning` | 48 | univariate; TSB-AD's tuning list |
| `U-Eva` | 350 | univariate; TSB-AD's evaluation list |
| `U-Rest` | 472 | the univariate series of TSB-AD that are in neither list |

The study reports the two sets pooled: 200 multivariate and 870 univariate series.

## 1. Put your variant into the detector

Work in a clone of the repository, installed so that your edits take effect:

```bash
git clone https://github.com/kishordgupta/jepa-od
cd jepa-od
python -m venv .venv
source .venv/bin/activate
pip install -e ".[benchmarks]"
```

In this library a variant is a *recipe*: a class that names the network, the prediction target and the
loss. The tokens, the masks, the optimiser, the training budget and the scores are the detector's and
the same for every variant, so a difference in the result is a difference of the recipe. Add yours at the
end of `jepa_od/_recipes.py`:

```python
class MyJEPA(Recipe):
    """An example, not a new idea: the network and the EMA target of ``'ijepa'`` with a Huber loss."""

    ema_momentum, ema_schedule = 0.996, 'linear'  # an EMA target encoder; leave both out if there is none
    params = dict(delta=1.0)  # the constants of the version; variant_params overrides them

    def build(self, det, n_tokens, n_channels, size, hp):
        # the network: here the library's Transformer over patch tokens with an EMA copy of its encoder
        return JEPACore(n_tokens, det.patch_len * n_channels, target_mode='ema', **size)

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        # xb: a batch of windows as patch tokens; ctx, tgt: the indices of the visible and the hidden patches
        pred, target, _ = model(xb, ctx, tgt)
        loss = F.huber_loss(pred, target.detach(), delta=hp['delta'])
        return loss, loss  # what is minimised, and its latent prediction part


RECIPES['myjepa'] = MyJEPA()
```

That is all the detector needs: `'myjepa'` is now a value of `variant`, and it is listed in
`jepa_od.VARIANTS`.

```python
from pyod.utils.data import generate_ts_data

import jepa_od
from jepa_od import TSJEPAOD

assert 'myjepa' in jepa_od.VARIANTS
X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)
scores = TSJEPAOD(variant='myjepa').fit(X_train).decision_function(X_test)
```

What a recipe can set, all of it in the class `Recipe` of the same module:

- `build` returns the network and `loss` the loss of one batch. `state` holds the share of the training
  steps done (`frac`), for schedules.
- `masked = False` is for a variant that hides no patches, such as one that predicts the next patch.
  `ctx` and `tgt` are then `None`.
- `train_epochs`, `pretrain` and `finish` are for a variant with more than one training stage.
- A recipe can bring its own network. The scores are read from its method `multi_mask_errors`, which
  returns the prediction error of every hidden patch and the embeddings of all patches. The modules
  `jepa_od/_nets.py` and `jepa_od/_variant_nets*.py` hold the networks of the versions, one worked
  example for each kind of variant on the page [](variants.md).

The recipes are private code ([](stability.md)), so a recipe lives in a clone like this one, or in the
library once it is contributed (step 6).

**If your variant is not a recipe.** Any object with `fit(X_train)` and `decision_function(X)` that
returns one score per timestamp can take the same steps: return it from `make_detector` in the script of
step 3. More than the recipe then differs from the 47 versions (the size of the network, the optimiser,
the budget, the score), so the result compares two systems and not two recipes. Say so when you report it.

## 2. Get the data

The series are TSB-AD's own files. The two archives unpack into `TSB-AD-M/` (200 files, 2.6 GB) and
`TSB-AD-U/` (870 files, 0.3 GB).

```bash
mkdir data && cd data
curl -LO https://www.thedatum.org/datasets/TSB-AD-M.zip        # 540 MB
curl -LO https://www.thedatum.org/datasets/TSB-AD-U.zip        # 73 MB
unzip -q TSB-AD-M.zip && unzip -q TSB-AD-U.zip
for name in M-Tuning M-Eva U-Tuning U-Eva U-Eva-Full; do       # the file lists
    curl -LO https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/main/Datasets/File_List/TSB-AD-$name.csv
done
cd ..
```

TSB-AD has no file for the fifth list. It is its full univariate list without the evaluation list:

```python
import pandas as pd

full = pd.read_csv('data/TSB-AD-U-Eva-Full.csv')
evaluation = pd.read_csv('data/TSB-AD-U-Eva.csv')
full[~full.file_name.isin(evaluation.file_name)].to_csv('data/TSB-AD-U-Rest.csv', index=False)  # 472 files
```

## 3. Run it, trained and untrained

Save this as `tsb_run.py`. It is the protocol above and nothing else.

```python
"""One detector on one list of TSB-AD, under the protocol of the benchmark."""

import argparse
from pathlib import Path

import pandas as pd

from jepa_od import TSJEPAOD
from jepa_od.metrics import acf_window, ts_metrics

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='folder with the csv files, for example data/TSB-AD-M')
ap.add_argument('--list', required=True, help='file list, for example data/TSB-AD-M-Tuning.csv')
ap.add_argument('--variant', default='lejepa')
ap.add_argument('--epochs', type=int, default=10, help='0 gives the untrained control')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--out', required=True, help='csv file of the results; finished series are kept')
args = ap.parse_args()


def make_detector():
    # The class defaults, but for the score: the stored results are those of 'pred'. Nothing is tuned on TSB-AD.
    return TSJEPAOD(variant=args.variant, score='pred', epochs=args.epochs, random_state=args.seed)


out = Path(args.out)
done = set(pd.read_csv(out)['file']) if out.exists() else set()
for name in pd.read_csv(args.list)['file_name']:
    if name in done:
        continue
    frame = pd.read_csv(Path(args.data) / name).dropna()
    X = frame.iloc[:, :-1].to_numpy(float)  # every column but the last, which is the label
    y = frame['Label'].to_numpy(int)
    n_train = int(name[:-4].split('_')[-3])  # ..._tr_<n>_1st_<m>.csv: the first n timestamps
    detector = make_detector().fit(X[:n_train])  # no labels
    # the whole series, one score per timestamp, in single precision as the benchmark stores them
    score = detector.decision_function(X).astype('float32')
    row = {'file': name, **ts_metrics(y, score, window=acf_window(X[:, 0]))}
    pd.DataFrame([row]).to_csv(out, mode='a', header=not out.exists(), index=False)
    print(f'{name}  VUS-PR {row["VUS-PR"]:.4f}', flush=True)
```

One run is one variant on one list. Run each list twice, trained and with `--epochs 0`:

```bash
python tsb_run.py --data data/TSB-AD-M --list data/TSB-AD-M-Tuning.csv --variant myjepa \
    --out myjepa_trained_M-Tuning.csv
python tsb_run.py --data data/TSB-AD-M --list data/TSB-AD-M-Tuning.csv --variant myjepa --epochs 0 \
    --out myjepa_e0_M-Tuning.csv
```

**What it costs.** With this script on one H100, the default version took six to seven minutes for a
trained run on each tuning list and two minutes for an untrained one. In the study its trained run took
about three quarters of an hour on each of the three long lists, so the default with its control on all
1070 series is three to four GPU-hours. A variant with a larger network or a costlier loss takes longer.
The graphics memory stays below 1 GB for the default. The main memory is what the long multivariate
series need, because the detector holds all windows of a series at once: 27 GB for the largest series
of `M-Eva`. Start with the tuning lists.

The study's own runner, `benchmarks/bench_tsb.py` on the branch `study`, follows the same protocol,
saves every score and restarts on shared GPUs.
[Section 8 of the study's report](https://github.com/kishordgupta/jepa-od/blob/study/README.md#8-reproducing-the-results)
has its commands.

**The script returns the stored numbers.** For the default version it gave the stored VUS-PR of all 68
series of the two tuning lists, and of the untrained default on the 48 univariate ones, with no
difference above 1e-9 (one H100, torch 2.14). Another version of torch or another device can move the
last digits ([](stability.md)). The single precision is part of the protocol: a channel that is constant
in the training prefix and moves later gives scores of 1e13 and more, and on two such series VUS-PR
changed by up to 0.005 when the scores were kept in double precision.

## 4. Compare it with the stored results

The stored results are on the branch [`study`](https://github.com/kishordgupta/jepa-od/tree/study), in
`results/tsb/metrics/<list>/<run>.csv`: one row per series and score with the nine measures.

| run | what it is | score |
|---|---|---|
| `<version>_trained_s42_semi` | a version, trained, seed 42. `_s0_` and `_s1_` are two further seeds | `pred`, `embed`, `combined` |
| `<version>_e0_s42_semi` | the same network without training. `subjepa`, `straight`, `motionjepa`, `logcosh`, `tdcare`, `intact-4od-jepa`, `rewm` and `migreg` start from the network of `lewm` and have no file of their own | `pred`, `embed`, `combined` |
| `nonet_L100` | no network: a Gaussian fitted to the raw windows of the training prefix | `mah_mean` |
| `rawpatch_s42_semi` | no network: a Gaussian fitted to the raw patches | `embed` |
| `pyod_TimeSeriesOD-KNN` and thirteen more `pyod_*` | PyOD's time-series detectors at their defaults | `score` |
| `lejepa_trained_s42_semi_win` | the default version with the score of whole windows | `window` |

The means of every run on every list are in `results/leaderboard/tsb_nine_measures.csv`, and
[LEADERBOARD.md](https://github.com/kishordgupta/jepa-od/blob/study/LEADERBOARD.md) shows them as tables.
[](leaderboard.md) has the `pred` score of the 47 versions with three seeds.

Save this as `tsb_compare.py`. It reads the stored files from GitHub, gives your variant its place among
the 47 on the list, and tests it against four others with the test the study uses, a two-sided Wilcoxon
signed-rank test paired by series.

```python
"""The results of tsb_run.py against the stored results of the benchmark, series by series."""

import sys

import pandas as pd
from scipy.stats import wilcoxon

BASE = 'https://raw.githubusercontent.com/kishordgupta/jepa-od/study/results'
SETS = {'M-all': ['M-Tuning', 'M-Eva'], 'U-all': ['U-Tuning', 'U-Eva', 'U-Rest']}  # the two pooled sets
name, trained_csv, untrained_csv = sys.argv[1:4]  # for example: M-Tuning myjepa_trained.csv myjepa_e0.csv


def stored(run, score='pred'):
    table = pd.concat(pd.read_csv(f'{BASE}/tsb/metrics/{part}/{run}.csv') for part in SETS.get(name, [name]))
    return table[table.score == score].drop_duplicates('file').set_index('file')['VUS-PR']


def own(paths):
    table = pd.concat(pd.read_csv(path) for path in paths.split(','))  # one csv file per list
    return table.drop_duplicates('file').set_index('file')['VUS-PR']


mine = own(trained_csv)
others = {
    'the default, trained': stored('lejepa_trained_s42_semi'),
    'your network, untrained': own(untrained_csv),
    'Gaussian on raw windows': stored('nonet_L100', 'mah_mean'),
    'PyOD TimeSeriesOD, KNN': stored('pyod_TimeSeriesOD-KNN', 'score'),
}
for other in others.values():
    assert set(other.index) == set(mine.index), 'the two results are not on the same series'

board = pd.read_csv(f'{BASE}/leaderboard/tsb_nine_measures.csv')
board = board[(board.list == name) & (board.training == 'trained') & (board.score == 'pred')]
place = 1 + int((board['VUS-PR'] > mine.mean()).sum())
print(f'{name}, {len(mine)} series: mean VUS-PR {mine.mean():.3f}, place {place} of {len(board) + 1}')
print(f'{"against":26s}{"its mean":>9s}{"yours - it":>12s}{"better / worse":>16s}{"p":>9s}')
for label, other in others.items():
    diff = mine - other
    p = wilcoxon(diff).pvalue  # two-sided signed-rank test, paired by series
    counts = f'{(diff > 0).sum()} / {(diff < 0).sum()}'
    print(f'{label:26s}{other.mean():9.3f}{diff.mean():+12.3f}{counts:>16s}{p:9.3g}')
```

```bash
python tsb_compare.py M-Tuning myjepa_trained_M-Tuning.csv myjepa_e0_M-Tuning.csv
```

For the example recipe above this prints:

```text
M-Tuning, 20 series: mean VUS-PR 0.362, place 33 of 48
against                    its mean  yours - it  better / worse        p
the default, trained          0.363      -0.001          8 / 12    0.812
your network, untrained       0.159      +0.203          16 / 4 0.000586
Gaussian on raw windows       0.532      -0.170          6 / 14  0.00486
PyOD TimeSeriesOD, KNN        0.515      -0.154          5 / 15  0.00102
```

The first line is the mean of your variant and its place among the means of the 47 trained versions on
that list. Each row below is one paired comparison: the mean of the other, the mean difference, the
number of series on which yours is better and worse, and the p-value of the test. Here the example is
level with the default, far ahead of its own untrained network and behind both detectors that have no
JEPA. On twenty series that is a first look and not a result.

For a pooled set, give `M-all` or `U-all` and the csv files of its lists, separated by commas:

```bash
python tsb_compare.py M-all myjepa_trained_M-Tuning.csv,myjepa_trained_M-Eva.csv \
    myjepa_e0_M-Tuning.csv,myjepa_e0_M-Eva.csv
```

To compare with another stored run, add a line to `others`, for example
`'lewm, trained': stored('lewm_trained_s42_semi')`.

## 5. Read the result with care

What the study learned from the 47 versions says how much such a table can carry
([its report](https://github.com/kishordgupta/jepa-od/blob/study/README.md) has the numbers quoted here).

- **Fix the comparisons before the run**: the lists, the opponents and the test. With several tests,
  correct for their number; the study uses Holm's method. A comparison chosen after the numbers were
  seen is exploratory, and the study reports it as that.
- **Keep the evaluation lists for the claim.** Develop on the tuning lists. A variant tuned on `M-Eva` or
  `U-Eva` is not comparable with the 47, which were not tuned at all.
- **Twenty series separate little.** The tuning lists are for a first look. The study pools the lists
  into 200 multivariate and 870 univariate series, and its latest tests are on those.
- **Look at the untrained row first.** If the trained variant is not ahead of its own untrained network,
  its score does not come from training. For the first 41 versions training helps in 72 of 82 such
  comparisons and hurts in none, and for the default version on multivariate series the gain is not
  separated from zero.
- **Compare with the detectors without a network.** On both sets the Gaussian on raw windows has a
  higher mean VUS-PR (0.465 and 0.471) than the best `pred` score of all 51 versions (0.429 and 0.373).
- **One seed is not enough for a small difference.** Between seeds the mean of a version moves by 0.005
  on the multivariate set and by 0.013 on the univariate one (medians over the first 41 versions), and
  for 15 of them by more than 0.02 on the univariate set. The results of the seeds 0 and 1 are stored:
  run yours with `--seed 0` and `--seed 1` and compare with the runs `<version>_trained_s0_semi` and
  `<version>_trained_s1_semi`.
- **A mean hides the sources.** 259 of the 870 univariate series come from one source, YAHOO, and half
  of the leads over the default in the study rest on particular sources. The source is the second field
  of a file name (`004_MSL_id_3_...`): look at the differences per source before reading the mean.
- **The budget is 10 epochs** for every variant. A variant that needs a longer training is at a
  disadvantage here. Say so when you report it.
- **What is measured is anomaly detection** with the latent prediction error as the score. It is not a
  measure of the representation for other tasks.

## 6. Share it

- **The recipe.** A pull request that adds it follows
  [the steps for a new JEPA version](contributing.md#a-new-jepa-version-for-tsjepaod): the paper and every
  constant it leaves open in the docstring, tests, and a row in [the table of versions](variants.md). A
  new version starts as an experimental one.
- **The results.** Open an [issue](https://github.com/kishordgupta/jepa-od/issues) with the csv files
  and the commands that made them. A statement about accuracy enters the pages of the library only
  through a benchmark on the branch `study` whose comparisons were written down before the runs; until
  then a result is reported as exploratory.
