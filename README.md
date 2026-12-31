# jepa-od

[![PyPI](https://img.shields.io/pypi/v/jepa-od)](https://pypi.org/project/jepa-od/)
[![Python](https://img.shields.io/pypi/pyversions/jepa-od)](https://pypi.org/project/jepa-od/)
[![CI](https://github.com/kishordgupta/jepa-od/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kishordgupta/jepa-od/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-kishordgupta.github.io-blue)](https://kishordgupta.github.io/jepa-od/)
[![License](https://img.shields.io/badge/license-BSD--2--Clause-blue)](https://github.com/kishordgupta/jepa-od/blob/main/LICENSE)

Outlier detectors built on Joint-Embedding Predictive Architectures (JEPA), with the interface of
[PyOD](https://github.com/yzhao062/pyod).

A JEPA learns by predicting the representation of a hidden part of an input from the visible part. The
detectors score a sample by how badly that prediction fails (`pred`) and by how far its embeddings lie
from those of the training data (`embed`).

| class | data | what it is |
|---|---|---|
| `JEPAOD` | tabular rows | a small token Transformer over the features, trained with SIGReg (LeJEPA) or an EMA target |
| `TJEPAOD` | tabular rows | the same scores on a network trained with the T-JEPA recipe |
| `TSJEPAOD` | univariate and multivariate time series | the patches of a sliding window are the tokens; one score per timestamp; 51 selectable JEPA versions |

`jepa_od.metrics` computes the nine evaluation measures of the TSB-AD benchmark for a score vector.

The classes follow PyOD: `fit`, `decision_function`, `predict`, `predict_proba`, and the fitted attributes
`decision_scores_`, `threshold_` and `labels_`. They are deterministic for a given `random_state`, can be
pickled and work with `sklearn.clone`.

**Try it in the browser:** the [demo page](https://kishordgupta.github.io/jepa-od-js/) finds anomalies in a CSV file of yours, or in a
sample series, without an installation. It runs
[jepa-od-js](https://github.com/kishordgupta/jepa-od-js), a JavaScript port of `TSJEPAOD` with its 16 stable
versions. Everything happens in the page: the file is not sent anywhere.

## Install

```bash
pip install jepa-od
```

Python 3.11 or later. The installation brings numpy, scikit-learn, torch (2.0 or later), tqdm and pyod
(3.6.7 or later). A GPU is used when one is available and is not required.

## Usage

```python
from pyod.utils.data import generate_data, generate_ts_data
from jepa_od import JEPAOD, TJEPAOD, TSJEPAOD

# tabular: the API of any PyOD detector
X_train, X_test, y_train, y_test = generate_data(n_features=20, random_state=42)
clf = JEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
scores = clf.decision_function(X_test)      # higher = more abnormal
labels = clf.predict(X_test)                # 0 / 1 with the fitted threshold_
proba = clf.predict_proba(X_test)

# the T-JEPA recipe: same API, same scores
tj = TJEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
tj_scores = tj.decision_function(X_test)
emb = tj.token_embeddings(X_test)           # (n_samples, n_tokens, d_model), also on JEPAOD

# time series: one score per timestamp
X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)
ts = TSJEPAOD(window_size=100, patch_len=10).fit(X_train)   # defaults: 10 epochs, at most 5000 windows
ts_scores = ts.decision_function(X_test)    # shape (n_timestamps,)

# the same detector trained with another JEPA version
ts2 = TSJEPAOD(window_size=100, patch_len=10, variant='lewm').fit(X_train)

# another score: one patch at a time, for short anomalies, or whole windows, for long ones
ts3 = TSJEPAOD(score='pred').fit(X_train)
ts4 = TSJEPAOD(score='window').fit(X_train)

# the nine evaluation measures of TSB-AD for a score vector
from jepa_od.metrics import ts_metrics, acf_window
measures = ts_metrics(y_test, ts_scores, window=acf_window(X_test[:, 0]))
# {'VUS-PR': ..., 'VUS-ROC': ..., 'AUC-PR': ..., 'AUC-ROC': ..., 'Standard-F1': ..., 'PA-F1': ...,
#  'Event-based-F1': ..., 'R-based-F1': ..., 'Affiliation-F': ...}
```

## Scores

| `score` | what it measures | unit |
|---|---|---|
| `pred` | latent prediction error: the distance between the predicted and the actual embedding of a hidden token | one token |
| `embed` | Mahalanobis distance of a token embedding to the Gaussian of the training embeddings | one token |
| `combined` | sum of `pred` and `embed` after standardising each | one token |
| `window` | Mahalanobis distance of the token embeddings of a whole window to those of the training windows | one window (`TSJEPAOD` only) |
| `multiscale` | mean of `embed` and `window` after standardising each | token and window (`TSJEPAOD` only) |

A token is a feature of a row, or a patch of `patch_len` timestamps. The default is `combined` for the
tabular classes and `multiscale` for `TSJEPAOD` (`pred` up to version 0.11). The scores of one token suit
short anomalies (single points, spikes, a broken pattern); `window` suits anomalies that last longer than a
patch and is blunt on single points. A fit with the default allows all five scores to be read afterwards by
setting `clf.score`.

## JEPA versions of `TSJEPAOD`

`variant` selects the recipe that trains the network: its target mechanism, its loss and, for some, its
network. The masking, the model sizes, the optimiser and the training budget are the detector's own and
the same for every version.

* Hidden patches predicted from visible ones: `'lejepa'` (the default: SIGReg, no target network),
  `'vicreg'`, `'kerjepa'`, `'lpjepa'`, `'lambdajepa'`, `'pireg'` (the Gaussian test runs on the
  predictions); with targets from an EMA copy or a frozen
  teacher `'ijepa'`, `'tsjepa'`, `'tjepa'`, `'vjepa'`, `'vjepa21'`, `'cjepa'`, `'sjepa'`, `'salt'`,
  `'ststjepa'`, `'njepa'`, `'gmmjepa'`, `'variational'`, `'phijepa'`, `'harjepa'`, `'hitsjepa'`,
  `'rejepa'`, `'madjepa'`, `'glimpse'`, `'decjepa'`.
* The next patches predicted from the patches before them, without masks: `'lewm'`, `'lenepa'`,
  `'hepa'`, `'subjepa'`, `'straight'`, `'motionjepa'`, `'logcosh'`, `'lindjepa'`, `'svreg'`, `'sadl'`,
  `'tdcare'`, `'cfjepa'` (crops of the window as context), `'strokejepa'` (targets that read the whole
  window), two versions whose predictor is a denoiser, `'dpc'` and `'scorejepa'`,
  `'intact-4od-jepa'` (a world model for control, with the change of the series in place of the action),
  `'rewm'` (the predictor also learns to predict the previous patch), `'migreg'` (a Gaussian test in
  subspaces that do not overlap) and `'atlas'` (a Wasserstein distance to a Gaussian in place of SIGReg,
  and a term that keeps pairwise distances).
* `'adajepa'`: trained like `'straight'`, and the network keeps learning from a series while it scores it.
* `'apjepa'`: no predictor network; every coordinate of the embedding of a patch is predicted from the
  same coordinate of the patch before it, with a coefficient in closed form.
* `'phasejepa'`: complex latents for every channel; the predictor is a rotation by learned frequencies.
* `'l2wm'`: no Transformer in the predictor; the next embedding is the present one plus an update of low
  rank, whose directions depend on the last three states.
* `'ananke'`: the embedding of a patch is a set of points on hyperboloids, and the predictor turns and
  boosts every point in closed form.
* `'midjepa'`: the patch in the middle of an interval predicted from the patches at its two ends,
  recursively, without masks.
* `'scjepa'`: the first half of a window predicts the second, one variable at a time, as distributions
  over a codebook.

`help(TSJEPAOD)` describes each version and names its paper. `variant_params` overrides the
constants of a version, and `epochs=0` gives the untrained network of any version.

Sixteen versions are stable and thirty-five are experimental: `jepa_od.STABLE_VARIANTS` and
`jepa_od.EXPERIMENTAL_VARIANTS` list them. An experimental version can change or be removed in a minor
release; the [stability policy](https://kishordgupta.github.io/jepa-od/stability.html) says what is kept.

## Options

`JEPAOD` and `TSJEPAOD`: `mask_mode` (`random`, `block`, `forecast`, `mixed`), `mask_ratio`,
`n_mask_samples`, `score`, `d_model`, `n_layers`, `recon_weight` (an optional reconstruction term).
`JEPAOD` also has `target_mode` (`sigreg`, the default, or `ema`).

`TSJEPAOD`: `window_size`, `patch_len`, `step`, `score_aggregation` (`mean` or `max`), `epochs` and
`max_train_windows` (the training budget), `variant` and `variant_params`. `mask_mode='forecast'` makes it
causal: a patch is predicted from past patches only.

`TJEPAOD` keeps `score`, `n_mask_samples`, `d_model`, `n_layers` and `max_tokens` and has T-JEPA's options
for the masks and the target network: `min_ctx_share`, `max_ctx_share`, `min_tgt_share`, `max_tgt_share`,
`n_pred_masks`, `n_reg_tokens`, `ema_momentum`, `warmup_epochs`, `pred_dim`, `pred_layers`, `pred_heads`.

Leave `encoder_norm` at its default: a final LayerNorm on the encoder of `JEPAOD`, or of the `lejepa`
version of `TSJEPAOD`, can invert the scores of extreme inputs.

## Evaluation measures

`ts_metrics(labels, scores, window)` returns VUS-PR, VUS-ROC, AUC-PR, AUC-ROC and the best F over
thresholds in five forms (point-wise, point-adjusted, event-based, range-based, affiliation). Each is also
a function of its own (`vus`, `auc_pr`, `auc_roc`, `standard_f1`, `pa_f1`, `event_f1`, `range_f1`,
`affiliation_f1`), and `acf_window` gives the dominant period that TSB-AD uses as the window. The
definitions follow TSB-AD's evaluation code. The five F measures choose their threshold with the labels.

## Documentation

<https://kishordgupta.github.io/jepa-od/> has the quickstart, advice on the choice of a score and a
version, the table of the 51 versions, the API reference and the stability policy. It also says how to
[benchmark a JEPA variant of your own](https://kishordgupta.github.io/jepa-od/benchmark.html) against the
stored results of the benchmark study, which has 47 of the versions; the four newest have not been
benchmarked.
[CHANGELOG.md](https://github.com/kishordgupta/jepa-od/blob/main/CHANGELOG.md) lists what changed in
each version.

## Status

Alpha. No detector is best on every kind of data, so run a simple baseline next to it, such as PyOD's
`TimeSeriesOD` with `KNN` for series or `IForest` for rows. The library comes from a benchmark study on
ADBench, SKAB, NAB and TSB-AD, whose scripts, results and report are on the branch
[`study`](https://github.com/kishordgupta/jepa-od/tree/study) of the repository and not in the installed package.

## Contributing and citing

Bug reports and pull requests are welcome:
[CONTRIBUTING.md](https://github.com/kishordgupta/jepa-od/blob/main/CONTRIBUTING.md) says how to set up
the repository and what a change needs. To cite the software, use
[CITATION.cff](https://github.com/kishordgupta/jepa-od/blob/main/CITATION.cff), which GitHub shows as
"Cite this repository".

## License

BSD 2-Clause.
