# Quickstart

The three classes follow PyOD: `fit`, `decision_function`, `predict`, `predict_proba`, and the fitted
attributes `decision_scores_`, `threshold_` and `labels_`. A higher score means more abnormal.

For a first look at `TSJEPAOD` without an installation, the [demo page](https://kishordgupta.github.io/jepa-od-js/)
runs its JavaScript port, [jepa-od-js](https://github.com/kishordgupta/jepa-od-js), on a CSV file in the browser.

## Tabular rows

```python
from pyod.utils.data import generate_data
from jepa_od import JEPAOD, TJEPAOD

X_train, X_test, y_train, y_test = generate_data(n_features=20, random_state=42)

clf = JEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
scores = clf.decision_function(X_test)      # higher = more abnormal
labels = clf.predict(X_test)                # 0 / 1 with the fitted threshold_
proba = clf.predict_proba(X_test)

# the T-JEPA recipe: same API, same scores
tj = TJEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
emb = tj.token_embeddings(X_test)           # (n_samples, n_tokens, d_model), also on JEPAOD
```

## Time series

A series is an array of shape `(n_timestamps,)` or `(n_timestamps, n_channels)`. The detector cuts it
into sliding windows of `window_size` timestamps and each window into patches of `patch_len` timestamps,
and returns one score per timestamp.

```python
from pyod.utils.data import generate_ts_data
from jepa_od import TSJEPAOD

X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)

ts = TSJEPAOD(window_size=100, patch_len=10).fit(X_train)   # defaults: 10 epochs, at most 5000 windows
ts_scores = ts.decision_function(X_test)    # shape (n_timestamps,)

# the same detector trained with another JEPA version
ts2 = TSJEPAOD(window_size=100, patch_len=10, variant='lewm').fit(X_train)

# another score: one patch at a time, for short anomalies, or whole windows, for long ones
ts3 = TSJEPAOD(score='pred').fit(X_train)
ts4 = TSJEPAOD(score='window').fit(X_train)
```

[](choosing.md) says which score and which version suit which data, and [](variants.md) lists the
versions.

## Scores

| `score` | what it measures | unit |
|---|---|---|
| `pred` | latent prediction error: the distance between the predicted and the actual embedding of a hidden token | one token |
| `embed` | Mahalanobis distance of a token embedding to the Gaussian of the training embeddings | one token |
| `combined` | sum of `pred` and `embed` after standardising each | one token |
| `window` | Mahalanobis distance of the token embeddings of a whole window to those of the training windows | one window (`TSJEPAOD` only) |
| `multiscale` | mean of `embed` and `window` after standardising each | token and window (`TSJEPAOD` only) |

A token is a feature of a row, or a patch of `patch_len` timestamps. The default is `combined` for the
tabular classes and `multiscale` for `TSJEPAOD` (`pred` up to version 0.11). A fit with the default allows
all five scores to be read afterwards by setting `clf.score`.

## Evaluation measures

`jepa_od.metrics` computes the nine evaluation measures of the TSB-AD benchmark for a score vector.

```python
from jepa_od.metrics import ts_metrics, acf_window

measures = ts_metrics(y_test, ts_scores, window=acf_window(X_test[:, 0]))
# {'VUS-PR': ..., 'VUS-ROC': ..., 'AUC-PR': ..., 'AUC-ROC': ..., 'Standard-F1': ..., 'PA-F1': ...,
#  'Event-based-F1': ..., 'R-based-F1': ..., 'Affiliation-F': ...}
```

The five F measures choose their threshold with the labels, so they describe the best case and not a
deployed threshold.

## Reproducibility, devices and saving

- For a fixed `random_state` a fit gives the same scores on the same machine with the same versions of
  the requirements. Another version of torch or another device can change them in the last digits.
- `TSJEPAOD(device='auto')` uses CUDA when it is available and the CPU otherwise; `device='cpu'` or
  `device='cuda:0'` fixes it. `JEPAOD` and `TJEPAOD` take `device` as PyOD's deep detectors do.
- A fitted detector is saved with `pickle` or `joblib`, and `sklearn.clone` gives an unfitted copy with
  the same parameters. Loading a pickle runs the code it contains: load only files you trust.

```python
import pickle

with open('detector.pkl', 'wb') as f:
    pickle.dump(ts, f)
with open('detector.pkl', 'rb') as f:
    same = pickle.load(f)
```
