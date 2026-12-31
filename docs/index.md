# jepa-od

Outlier detectors built on Joint-Embedding Predictive Architectures (JEPA), with the interface of
[PyOD](https://github.com/yzhao062/pyod).

A JEPA learns by predicting the representation of a hidden part of an input from the visible part. The
detectors score a sample by how badly that prediction fails (`pred`) and by how far its embeddings lie
from those of the training data (`embed`).

| class | data | what it is |
|---|---|---|
| {class}`~jepa_od.JEPAOD` | tabular rows | a small token Transformer over the features, trained with SIGReg (LeJEPA) or an EMA target |
| {class}`~jepa_od.TJEPAOD` | tabular rows | the same scores on a network trained with the T-JEPA recipe |
| {class}`~jepa_od.TSJEPAOD` | univariate and multivariate time series | the patches of a sliding window are the tokens; one score per timestamp; 51 selectable JEPA versions |

```bash
pip install jepa-od
```

```python
from pyod.utils.data import generate_ts_data
from jepa_od import TSJEPAOD

X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)
detector = TSJEPAOD(window_size=100, patch_len=10).fit(X_train)
scores = detector.decision_function(X_test)     # one score per timestamp, higher = more abnormal
```

To try it without an installation, the [demo page](https://kishordgupta.github.io/jepa-od-js/) finds anomalies in a CSV
file of yours, or in a sample series, in the browser. It runs
[jepa-od-js](https://github.com/kishordgupta/jepa-od-js), a JavaScript port of `TSJEPAOD` with its 16 stable
versions. Everything happens in the page: the file is not sent anywhere.

The library is in alpha. No detector is best on every kind of data: [](choosing.md) says what the
benchmark study found, and why a simple baseline belongs next to any of these detectors, and
[](leaderboard.md) has 47 of the versions on TSB-AD with three seeds; [](choosing.md) says what the
benchmark of the four newest found.

```{toctree}
:caption: Using the library
:maxdepth: 2

install
quickstart
choosing
variants
leaderboard
benchmark
api
```

```{toctree}
:caption: The project
:maxdepth: 1

stability
changelog
contributing
study
```
