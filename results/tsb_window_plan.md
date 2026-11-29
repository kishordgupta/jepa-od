# Plan: the scores of whole windows on all of TSB-AD

Written on 2026-11-29, before any run of this plan. What was looked at before, all of it in section 7.15 of the
report, which is exploratory:

* Scores without a network on all 1070 series, with the length of the scored unit, the model and the aggregation
  varied (`benchmarks/diag_tsb_nonet.py`).
* Inside the detector, on a sample of 326 series (every ECG series, 60 drawn of each other kind): the Gaussian and
  the nearest-neighbour score of whole windows of the default network, trained and untrained, and the scores of
  `window_size=100, patch_len=50` (`benchmarks/diag_tsb_window.py`). The score `window` of this plan is the
  "whole window, Gaussian, mean" of that sample; `embed` with `patch_len=50` was seen there too.
* The score `multiscale` has not been computed on any TSB-AD series. It was run on generated series in the unit
  tests only.
* Before this plan was committed the runner was timed on two series (one of 650,000 timestamps, one with 248
  channels) with three settings. No accuracy measure was computed and the score vectors were deleted.

So the choice of what to test was made after results on these same series were seen, for 326 of them with the
very scores tested here. Section "Series the choice has not seen" below says how that is handled.

## Why

Section 7.14 found the default detector behind PyOD's `TimeSeriesOD` with `KNN`, `AutoEncoder` or `LOF`, mostly on
ECG recordings and UCR series. Section 7.15 traced that to the unit that is scored, one patch of 10 timestamps, and
saw two remedies work on a sample: scoring whole windows, and a longer patch. Both lost on point anomalies (YAHOO).
This plan tests the remedies on all series, with the comparisons fixed first.

## What is added to the library (version 0.6.0)

`TSJEPAOD(score=...)` gets two values. The fit of the network is unchanged.

* `'window'`: the embeddings of the tokens of a window are concatenated (`n_tokens * d_model` numbers, 640 at the
  defaults) and scored by their Mahalanobis distance to the windows of the training series, taken at the scoring
  step, at most 50,000 of them, with the ridge of the `embed` score. A timestamp gets the mean (or, with
  `score_aggregation='max'`, the largest) score of the windows that cover it.
* `'multiscale'`: the mean of `embed` and `window`, each standardised with its mean and standard deviation on the
  training series, as `combined` does with `pred` and `embed`. It is meant to keep the short unit for point
  anomalies and add the long one. No other way of combining the two was tried.

The default stays `score='pred'`. It is not changed by this run, whatever the outcome.

## What is run

All five lists of TSB-AD (1070 series), protocol of section 7.9: fit on the training prefix, score the whole series,
class defaults except as stated, seed 42, no tuning, on GPUs. Four runs of every list (20 runs of a list):

| run | setting | scores saved |
|---|---|---|
| A | `TSJEPAOD()`, trained | `pred`, `embed`, `combined`, `window`, `multiscale` |
| A0 | the same with `epochs=0` | the same |
| B | `TSJEPAOD(patch_len=50)`, trained: two tokens of 50 timestamps | the same |
| B0 | the same with `epochs=0` | the same |

Runner: `benchmarks/bench_tsb.py --window-scores` (`QUEUE=window` of `benchmarks/run_tsb.sh`); measures:
`benchmarks/eval_tsb.py`.

## The three candidates

* **W**: run A, score `window`.
* **MS**: run A, score `multiscale`.
* **P50**: run B, score `embed`. It needs no new code, only a parameter the class has.

## Tests fixed in advance

VUS-PR, paired by series, two-sided Wilcoxon signed-rank test, on the 200 multivariate series and on the 870
univariate series (the lists of a kind pooled, as in section 7.14). 26 tests, Holm's correction over the 26. A
difference is read as "ahead" or "behind" when its corrected p is below 0.05, otherwise as "not separated".

| | A | B | tests | expected from section 7.15 |
|---|---|---|---|---|
| a | W, MS, P50 | the default detector: `lejepa`, trained, `pred` (stored, sections 7.9 to 7.11) | 6 | all three ahead on both sets |
| b | W, MS, P50 | PyOD `TimeSeriesOD` + `KNN` (stored, section 7.14) | 6 | W and P50 ahead in the mean on both sets (estimates 0.486 and 0.460 against 0.447 multivariate, 0.448 and 0.456 against 0.405 univariate); MS not known |
| c | W, MS, P50 | PyOD `TimeSeriesOD` + `AutoEncoder` (stored) | 6 | W ahead in the mean on both sets, P50 level on the multivariate and ahead on the univariate series (0.458 and 0.411 for B); MS not known |
| d | W, MS, P50, trained | the same score of the untrained run (A0 `window`, A0 `multiscale`, B0 `embed`) | 6 | W: training ahead on the univariate series, level on the multivariate ones; the others not known |
| e | W | the Gaussian on raw windows of 100 timestamps, mean, without a network (stored, section 7.15) | 2 | W ahead on the multivariate series; on the univariate series not ahead, because of YAHOO |

The expectations are written down so that the report can say how many held. They are not tests.

## Series the choice has not seen

744 series were not in the sample of section 7.15: 91 multivariate and 653 univariate ones (168 UCR, 199 YAHOO,
286 other). No score of a whole window of the network had been computed on them when this plan was written; the
no-network scores of section 7.15 had. None of them is an ECG recording, since the sample took all 86. The 26
comparisons are reported on these 744 series as well, with the mean difference, the number of series won and lost
and the uncorrected p. The tests above are on all series; where the two disagree in sign, the report says so
next to the test.

## Reported without a test

* Mean VUS-PR per list and per kind of series (ECG, UCR, YAHOO, other) for all five scores of the four runs.
* MS against W and against `embed` of run A: the mean difference and the series won and lost, per set and per kind.
* All nine measures on the two pooled sets.
* The place of each candidate among the 14 PyOD detectors of section 7.14 and next to the control without a network.
* Checks: `pred` and `embed` of run A against the stored runs, and W against the exploratory score on the 326
  series of the sample. They should be equal.
* Run time and peak GPU memory, next to the stored default run.

## Series without a score

No JEPA run on TSB-AD has failed on a series so far. If a run of this plan fails on some, the tests use the series
both sides scored, the number is stated, and means are compared only over common series.

## Not done

No tuning of the window length, the ridge, the number of calibration windows or the way the two scores are
combined. No nearest-neighbour score in the class: in section 7.15 it gained nothing from the network. No other
JEPA version than the default. No second seed. No change of a default.
