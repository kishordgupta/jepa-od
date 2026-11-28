# Plan: PyOD's own time-series detectors on TSB-AD, next to the JEPA detector

Written on 2026-11-28, before any accuracy number of these runs existed. What was looked at before: the run times,
the memory, the errors and the number of non-finite scores of a timing run: 30 series (six per list, spread over
the sizes, the largest of each list among them) with all 14 detectors, stopped at 30 minutes. 404 of the 420 runs
finished, the slowest in 22 minutes; stopped were 9 runs of `MatrixProfile`, 3 of `KShape`, 3 of `SAND` and 1 of
`TimeSeriesOD` with `PCA` (a series with 248 channels). `MatrixProfile` returned non-finite scores on 3 of the 21
series it finished: at every timestamp of one multivariate series, at 93 % of the timestamps of another, and at 76
timestamps of a univariate one; no other detector returned any. No accuracy measure was computed for the timing
run, and its score vectors are deleted before the runs of this plan start. The runner was also tried on four
made-up series.

## Why

Sections 7.9 to 7.13 place the JEPA detector next to the numbers TSB-AD published. Those are TSB-AD's own
implementations with settings tuned on its tuning lists; they are not PyOD's classes. Section 7.2 compared with
PyOD's classes on three small benchmarks only. This run puts PyOD's own time-series detectors, as a user gets them
with no arguments, on the same 1070 series the JEPA detector was run on.

## What is run

* **PyOD.** Release 3.6.9 (upstream commit f785bc9), the code under the fork's branch `feature/ts-jepa`; that branch
  adds the TSJEPA files and changes no other file.
* **Detectors (14).** The six dedicated time-series classes, `LSTMAD`, `AnomalyTransformer`, `MatrixProfile`,
  `SpectralResidual`, `KShape`, `SAND`, and the wrapper `TimeSeriesOD` around eight tabular detectors: `IForest` (the
  wrapper's default), `KNN` and `AutoEncoder` (the three of section 7.2), `PCA` (the best classical detector of both
  published TSB-AD tables), `LOF`, `HBOS`, `ECOD`, `COPOD`. Left out for their cost on 50 000 windows: `OCSVM`,
  `MCD`, `CBLOF`.
* **Class defaults.** Nothing is passed to a constructor except the name of the wrapped detector. So the window is
  50 timestamps (100 for `AnomalyTransformer`) for every series, whatever its period; `LSTMAD` trains 50 epochs on
  the CPU; `AnomalyTransformer` has d_model 512, 3 layers and 10 epochs. No window size, network size or training
  budget is chosen per series or per list.
* **Lists.** All five: M-Eva (180 series), M-Tuning (20), U-Eva (350), U-Tuning (48), U-Rest (472).
* **Protocol.** That of section 7.9: fit on the training prefix of a series, score the whole series.
  `MatrixProfile` cannot score new data (PyOD documents it as transductive); it is fitted on the whole series and
  its `decision_scores_` are used, which lets it see the test part, without labels.
* **Input.** Every channel is standardised with the mean and standard deviation of the training prefix; a channel
  that is constant there (standard deviation below 1e-8) is divided by 1. The JEPA detector standardises inside
  `fit`; PyOD's classes do not, and `LSTMAD` and `AnomalyTransformer` train with a fixed learning rate on whatever
  scale they get, so raw input would handicap them for a reason that has nothing to do with the method.
* **Seed.** `numpy` and `torch` are seeded with 42 before every fit; classes with a `random_state` keep its default.
* **Hardware and limit.** Every (detector, series) pair runs in its own process with a fixed number of threads:
  8 for `KNN` and `LOF`, 4 for `PCA`, 2 for `AutoEncoder`, `LSTMAD` and `AnomalyTransformer`, 1 for the others (their
  code is single-threaded). `AnomalyTransformer` runs on a shared H100, everything else on the CPU. A run is stopped
  after **four hours** of wall time. The JEPA detector needs 66 seconds for its longest series on a shared H100, so
  the limit is over 200 times that; the timing run says that `MatrixProfile`, whose cost grows with the square of
  the length times the number of channels, will still not finish the longest multivariate series.
* **Script.** `benchmarks/bench_tsb_pyod.py` as committed with this file. The server has no `tqdm`; PyOD's deep
  detectors import it for a progress bar, and the script puts an empty stand-in in its place.

## The comparison partner

The default JEPA detector as it was run in sections 7.9 and 7.10: `lejepa`, trained, score `pred`, class defaults,
seed 42. Its numbers are known (mean VUS-PR 0.351, 0.363, 0.378, 0.337 and 0.177 on the five lists). Nothing about
it is re-run or changed.

## Tests fixed in advance

Measure: VUS-PR, paired by series, two-sided Wilcoxon signed-rank test.

* The default JEPA detector against each of the 14 PyOD detectors, on the 200 multivariate series (M-Eva and
  M-Tuning pooled) and on the 870 univariate series (U-Eva, U-Tuning and U-Rest pooled): 28 tests, Holm correction
  over the 28. The lists are pooled because neither side was tuned on any of them.
* Reading of a test: "JEPA ahead" or "JEPA behind" when the corrected p is below 0.05, otherwise "not separated".

## Series without a score

A run that hits the time limit or raises an error gives no score for that series.

* A test uses the series the PyOD detector scored; the JEPA detector has a score for every series. The number of
  series is given with every mean and every test.
* A detector that scored fewer than half of the series of a set is reported as not usable there at its defaults,
  and its test on that set is listed and not read.
* Means of different detectors are compared directly only when both scored every series of the set; otherwise the
  paired difference to the JEPA detector on the common series is what is reported.
* Non-finite scores are handled as for every run so far (`benchmarks/eval_tsb.py`): infinite values go to the ends
  of the finite range, NaN to the median, and a vector with no finite value becomes constant. Such a series counts
  as scored, because that is what the detector returned; the number of series with non-finite and with constant
  scores is reported per detector.

## Reported without a test

* Means per list; all nine TSB-AD measures on the two pooled sets; the place of the default JEPA detector among the
  PyOD detectors that scored every series.
* The rows of earlier sections next to them: the JEPA versions `lewm` and `vicreg`, the `embed` score, the control
  without a network (raw patches), and TSB-AD's PCA / Sub-PCA re-run with its tuned settings.
* For the evaluation lists, the PyOD class at its defaults next to the published column of the same algorithm in
  TSB-AD's table (TSB-AD's implementation, tuned settings), to show what tuning and implementation are worth.
* A view per source dataset, and the run times.
* On M-Eva the JEPA run with constant training channels at unit scale (section 7.9, finding 8: 0.340 instead of
  0.351) is given next to the default, because the PyOD detectors get such channels at unit scale.

## What this cannot show

PyOD's defaults are not tuned for TSB-AD and neither are the JEPA detector's; a detector with a window of 50 on a
series with a period of 500 is at a disadvantage that one argument would remove. The comparison answers "what does
a user get with no arguments", not "which method is better when both are tuned". One seed. Run times are from a
shared machine with different hardware per detector and are orders of magnitude only.

## Not done

No tuning of any PyOD parameter, no second window size, no periodicity estimate; no change to the JEPA detector, to
its default version or to its default score whatever the outcome.
