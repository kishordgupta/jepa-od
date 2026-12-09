# API reference

The three detectors inherit `predict`, `predict_proba`, `predict_confidence`, `fit_predict` and the
fitted attributes `decision_scores_`, `threshold_` and `labels_` from PyOD's base classes; see the
[PyOD documentation](https://pyod.readthedocs.io/) for those. This page documents what the classes add.
Where a docstring names `REPORT.md` or a script in `benchmarks/`, it means a file of the
[study](study.md).

## Time series

```{eval-rst}
.. autoclass:: jepa_od.TSJEPAOD
   :members: fit, decision_function
```

## Tabular rows

```{eval-rst}
.. autoclass:: jepa_od.JEPAOD
   :members: token_embeddings

.. autoclass:: jepa_od.TJEPAOD
```

## The lists of versions

```{eval-rst}
.. autodata:: jepa_od.VARIANTS
   :no-value:

.. autodata:: jepa_od.STABLE_VARIANTS
   :no-value:

.. autodata:: jepa_od.EXPERIMENTAL_VARIANTS
   :no-value:
```

## Evaluation measures

```{eval-rst}
.. automodule:: jepa_od.metrics
   :members: ts_metrics, acf_window, vus, auc_pr, auc_roc, standard_f1, pa_f1, event_f1, range_f1, affiliation_f1
```
