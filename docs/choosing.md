# Choosing a detector, a score and a version

No score and no version is best on every kind of data. The table gives what the
[benchmark study](study.md) found; the last column names the data the finding comes from.

| your data | use | seen on |
|---|---|---|
| series with short anomalies: single points, spikes, a broken pattern | `TSJEPAOD(score='pred')` or `score='embed'` | synthetic series, YAHOO |
| series with anomalies longer than a patch: a changed heartbeat, a regime change | `TSJEPAOD(score='window')`, or a longer `patch_len` | ECG, UCR, SKAB |
| unknown or mixed anomalies | `TSJEPAOD()`, whose default score is `multiscale`: never the worst of `embed`, `window` and `multiscale`, although it loses point anomalies to `embed` | synthetic series, SKAB, NAB, TSB-AD |
| test data that may be in another regime than the training data | a version whose targets are not normalised: the default, `'vicreg'`, `'kerjepa'`, `'lpjepa'`, `'lambdajepa'`, `'ststjepa'` or `'harjepa'` | SKAB |
| a shorter fit | `variant='kerjepa'`, level with the default at about half the fitting time | synthetic series, SKAB, NAB, TSB-AD |
| a higher mean on TSB-AD with the score `pred` | `variant='vicreg'`, `'lambdajepa'` or `'lewm'`, ahead of the default on the lists where this was first seen and on held-out lists | TSB-AD |
| tabular rows | a PyOD detector such as `IForest`: `JEPAOD` has no measured advantage and is much slower | ADBench |

## The default score

Since version 0.12 the default score of `TSJEPAOD` is `multiscale`; before, it was `pred`. The change is a
choice about which data the default is for, and it has a cost. With the default version, the study found:

| data | measure | `pred` | `multiscale` |
|---|---|---|---|
| TSB-AD, 200 multivariate series | VUS-PR | 0.352 | 0.461 |
| TSB-AD, 870 univariate series | VUS-PR | 0.267 | 0.478 |
| SKAB, 16 files | ROC-AUC | 0.825 | 0.850 |
| NAB, 7 series (not tested) | ROC-AUC | 0.628 | 0.685 |
| synthetic series, 15 | ROC-AUC | 0.941 | 0.913 |

The plan of the run on the small benchmarks had fixed that a score which is behind `pred` on the synthetic
series does not become the default, and `multiscale` is behind there. The default was changed all the same,
later and outside that plan, because the gain on the recorded series is larger than the loss on the
synthetic ones. For short anomalies pass `score='pred'` or `score='embed'`. A Gaussian on raw windows
without any network is about level with `multiscale` on TSB-AD ([](leaderboard.md)).

What this page says below about single versions was measured with `score='pred'`, unless it names another
score.

## Run a baseline next to it

In the study, simple detectors matched or beat the JEPA detectors on much of what was measured: PyOD's
sliding-window wrapper with `KNN`, and a Gaussian fitted to raw windows without any network. Whatever
you choose from the table, compare it with a baseline on your own data before relying on it.

```python
from pyod.models.ts_od import TimeSeriesOD
from pyod.utils.data import generate_ts_data
from sklearn.metrics import roc_auc_score

from jepa_od import TSJEPAOD

X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)

candidates = {
    'TSJEPAOD, pred': TSJEPAOD(window_size=100, patch_len=10, score='pred'),
    'TSJEPAOD, multiscale': TSJEPAOD(window_size=100, patch_len=10),  # the default score
    'windowed KNN (PyOD)': TimeSeriesOD(detector='KNN', window_size=100),
}
for name, detector in candidates.items():
    detector.fit(X_train)
    print(f'{name:24s} ROC-AUC {roc_auc_score(y_test, detector.decision_function(X_test)):.3f}')
```

## Stable and experimental versions

Sixteen of the 51 versions of `TSJEPAOD` are stable and thirty-five are experimental; [](variants.md) says
which, and [](stability.md) what the two words promise. The split says how firmly a version is kept, not
how well it detects: some experimental versions have higher means on TSB-AD than the stable default, and
several of them are behind it on other data. All 51 were benchmarked under one protocol.

`'pireg'`, `'atlas'`, `'l2wm'` and `'ananke'`, the four newest, are no reason to leave the default. They
were benchmarked with three seeds. `'atlas'` could not be told from `'lewm'` on any list of TSB-AD, with or
without its relational term (`variant_params={'relational_weight': 0}`); like `'lewm'` it is ahead of the
default on the multivariate series. `'pireg'` is behind the default on the univariate series, also when the
source datasets are resampled, and level with it on the multivariate ones. On SKAB it is ahead of the
default, and on the synthetic series its mean is lower. `'l2wm'` is ahead of the default on both sets, but
not when the source datasets are resampled, and on TSB-AD its training did not help: with ten epochs the
trained network is level with the untrained one on the multivariate series and behind it on the univariate
ones. `'ananke'` has one of the highest means of the
`pred` score of all versions on the univariate series. That lead comes from two source datasets (YAHOO and
WSD), does not hold when the source datasets are resampled, is mostly there without training, and is much
smaller with one of the three seeds. On the multivariate series `'ananke'` is behind `'lewm'`, on SKAB it
is behind the default, and it takes about twice as long to fit as the default. None of the four is the
model of its paper: [](variants.md) says what was carried over.

`'rewm'`, `'migreg'`, `'apjepa'` and `'phasejepa'` are no reason to leave the default. They
were benchmarked with three seeds. `'migreg'` could not be told from `'lewm'` on any list of TSB-AD, and
`'rewm'` is slightly behind `'lewm'` on both sets; both are ahead of the default on the multivariate series,
as `'lewm'` is. `'apjepa'` has the highest mean of the `pred` score of all versions on the univariate
series with one seed, and is level with `'adajepa'` over three. That lead comes from two source datasets
(YAHOO and WSD), does not hold when the source datasets are resampled, and is mostly there without training.
On the multivariate series `'apjepa'` is ahead of the default and behind `'lewm'`, and on the synthetic series
it is behind the default. `'phasejepa'` with ten epochs scored like its own untrained network on every list.
It is behind the default on the univariate series, and its paper's own score
(`score='pred'` with `variant_params={'pred_score': 'paper'}`) changed little. SKAB is the one place where these versions lead:
`'phasejepa'` and `'apjepa'` have the highest means of all versions there, and `'phasejepa'` with the paper's
score is ahead of the default. SKAB has 16 files of one test rig, and on the synthetic series the same
versions are behind the default. None of the four is the model of its paper: [](variants.md) says what was
carried over.

The same six versions (the default, `'lewm'` and these four) were also run on two real datasets outside
TSB-AD: twelve servers of an internet company (ASD) and nine recordings of an industrial-control testbed
under attack (HAI). Over the 21 series no version is separated from the default. The two datasets disagree:
on every HAI recording `'phasejepa'` and `'apjepa'` are well above the default, and `'phasejepa'` gains from
training there, while on the servers both are below it and `'lewm'` and its relatives lead. So for
recordings of a plant with many channels these two are worth a try next to the default. A Gaussian fitted
to raw windows, without a network, is above every version on both datasets.

Of `'glimpse'`, `'decjepa'`, `'strokejepa'` and `'tdcare'` none is a reason to leave the default. On TSB-AD
`'tdcare'` is ahead of it on the two multivariate lists, by as much as `'lewm'`, the version it extends, and
`'glimpse'` and `'strokejepa'` are ahead on one univariate list of three; `'decjepa'` is ahead on none and
behind on one. These tests have one seed. With two further seeds, on the pooled series, `'tdcare'` is ahead on
both sets, `'strokejepa'` on the univariate one, and the univariate lead of `'glimpse'` is gone. On SKAB all
four are behind the default.

`'intact-4od-jepa'` is no reason to leave the default either. With its usual `pred` score it is ahead of the default
on both sets of TSB-AD, with three seeds. Most of that is the lead of `'lewm'`, which it extends: against
`'lewm'` it is level on the multivariate series and slightly ahead on the univariate ones, and on SKAB it is
behind both. With `score='pred'` and `variant_params={'pred_score': 'action'}` it has the highest mean of all
versions on the univariate series, through two source datasets (YAHOO and WSD), and that lead does not hold
when the source datasets are resampled; most of it is there without training. On the multivariate series that
score is behind `'lewm'`, and on the synthetic series and SKAB it is behind the default. The version is not the
model of its paper: [](variants.md) says what was put in the place of the paper's actions.

`'adajepa'` is no reason to leave the default either. It has the fitted weights of `'straight'` and differs
from it only by learning from a series while it scores it, so its benchmark compares the two, with three
seeds. On the univariate series of TSB-AD the adaptation raises the `pred` score, and `'adajepa'` has,
level with `'apjepa'`, the highest mean of the `pred` score of all versions there; on the multivariate
series the adaptation lowers it. Each of the two comes from one source dataset (YAHOO up, GHL down), and neither holds when the
source datasets are resampled. In the benchmark the adaptation gained where anomalies are short and lost
where an anomaly is a change that lasts. On SKAB, where every series has one long anomalous stretch, the
anomalous part ends up with lower scores than the rest. On the synthetic series and on SKAB the version is
behind the default, and scoring took 19 times as long as for `'straight'`. The version is not the model of
its paper: [](variants.md) says what was carried over.

`'midjepa'`, `'dpc'` and `'scorejepa'` are ahead of the default on one TSB-AD list of five; `'midjepa'` and
`'scorejepa'` are not separated from it on the other four, and `'dpc'` is behind it on two. On SKAB all three
are behind the default, `'midjepa'` and `'dpc'` by far, so none of them is a choice for test data in another
regime.

## Options worth knowing

- `window_size` and `patch_len` set what the detector can see. An anomaly much shorter than a patch is
  averaged away; one much longer than a patch is better caught with `score='window'`.
- `mask_mode='forecast'` makes `TSJEPAOD` causal: a patch is predicted from past patches only.
- `epochs` and `max_train_windows` are the training budget. `epochs=0` gives the untrained network of any
  version, which is the control the study uses to see what training adds.
- A channel that is constant in the training data is not ignored. `TSJEPAOD` divides every channel by its
  standard deviation in the training data plus 1e-8, so when such a channel changes later, the change is
  multiplied by 1e8. With `score='pred'` it then becomes the whole score. On the servers of ASD this found
  real anomalies; on HAI 22.04, where some of these channels have another value for a whole test recording
  because the plant is in another setting, it left scores that say little. `constant_channels` chooses
  another rule: `'unit'` divides such a channel by 1, and `'alarm'` does that and raises every window in
  which such a channel has left its training value by a fixed amount, the spread of the scores of the
  training data. The default, `'amplify'`, is the rule described first.

  The study tested the three rules with four versions and three seeds on the 88 series of its benchmarks
  on which they can differ, once with `pred` and once with `multiscale`. With `pred`, `'alarm'` was ahead
  of `'unit'` in every comparison and behind `'amplify'` in none, and for the default version on TSB-AD it
  was ahead of `'amplify'` (0.382 against 0.334 on 71 series), a lead that comes from one source dataset.
  With `multiscale`, the default score, `'alarm'` and `'amplify'` could not be told apart (0.406 against
  0.412), and `'unit'` was the lowest of the three on TSB-AD (0.375). So the default rule suits the default
  score, and `'alarm'` is the one to try with `score='pred'`. Those are the series the alarm was designed
  on: compare the rules on your own data.
- Leave `encoder_norm` at its default. A final LayerNorm on the encoder of `JEPAOD`, or of the `'lejepa'`
  version of `TSJEPAOD`, can invert the scores of extreme inputs.
