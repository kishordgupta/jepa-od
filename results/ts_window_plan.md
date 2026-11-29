# Plan: the scores of whole windows on the small benchmarks

Written on 2026-11-29, before any run of this plan. Section 7.16 of the report tested the two scores of version
0.6.0, `window` and `multiscale`, on TSB-AD only. This plan runs them on the three small benchmarks of sections
7.2 and 7.6 (synthetic series, SKAB, NAB), where the default score `pred` was chosen in the first place, to see
what they say about a change of the default score.

What was known when this was written:

* The stored results on these series: the scores `pred`, `embed` and `combined` of the default detector, trained
  and untrained, with five seeds (section 7.6), and PyOD's detectors (section 7.2). Mean ROC-AUC of `pred` /
  `embed`: 0.94 / 0.93 on the synthetic series, 0.83 / 0.82 on SKAB, 0.63 / 0.63 on NAB; PyOD's `TimeSeriesOD`
  with `KNN`: 0.78, 0.99, 0.74; with `AutoEncoder`: 0.78, 0.68, 0.78.
* The results of sections 7.15 and 7.16 on TSB-AD.
* No score of a whole window, with or without a network, had been computed on any of these series. A unit test
  of the library asserts that `window` and `multiscale` exceed a ROC-AUC of 0.6 on one generated series of
  another configuration (two channels, 1500 timestamps, window 40, two epochs); it passes, and its value was not
  looked at.
* Before this plan was committed, the runner and the reference script were run once with one seed and without
  training, to see that they finish and write every row. Only the shape of the files was looked at, no accuracy
  value. The table script was tested on files of that shape filled with random numbers.

## What is run

The 26 series and the protocols of sections 7.2 and 7.6, unchanged:

| group | series | protocol | window, patch |
|---|---|---|---|
| synthetic | 3 kinds (one channel with point anomalies, one channel with sub-sequence anomalies, three channels with both) x 5 seeds = 15 | fit on 3,000 timestamps, score 1,500 others | 60, 5 |
| SKAB valve1 | 16 files of 8 channels | fit on the anomaly-free recording, score each file | 60, 5 |
| NAB realKnownCause | 7 series of one channel | fit on the whole series and score it | 100, 10 |

Default version (`lejepa`), block masking, five seeds (0 to 4), on the CPU with two threads per run. For the
synthetic series the seed makes the series and initialises the network, so each of the 15 is one series; for SKAB
and NAB the measures of a series are averaged over the five seeds. Four runs:

| run | setting | scores recorded |
|---|---|---|
| A | the patch of the benchmark (12 or 10 tokens a window), trained | `pred`, `embed`, `combined`, `window`, `multiscale` |
| A0 | the same with `epochs=0` | the same |
| B | two tokens a window (`patch_len` 30 or 50), trained | the same |
| B0 | the same with `epochs=0` | the same |

References on the same series (`benchmarks/bench_ts_window_ref.py`):

* without a network: the Mahalanobis distance of every raw sub-sequence of a length (the patch, half a window, a
  whole window) to those of the training series, with the ridge of the class, averaged over the sub-sequences
  that cover a timestamp;
* PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder`, with the window of the benchmark and otherwise as
  PyOD ships them, as in section 7.2. `KNN` and the scores without a network have no random part and are run
  once per series; the `AutoEncoder` is run with the five seeds.

Runner: `benchmarks/bench_ts_jepa_final.py --window-scores` (`benchmarks/run_ts_window.sh` starts everything);
tables and tests: `benchmarks/make_ts_window_tables.py`, committed with this plan.

## The three candidates

* **W**: run A, score `window`.
* **MS**: run A, score `multiscale`.
* **P2**: run B, score `embed`: the longer unit that needs no new code (it stands where `patch_len=50` stood in
  section 7.16).

## Tests fixed in advance

Point-wise ROC-AUC, the measure of every test on these benchmarks so far, paired by series, two-sided Wilcoxon
signed-rank test, on the 15 synthetic series and on the 16 SKAB files: 26 tests, Holm's correction over the 26.
A difference is read as "ahead" or "behind" when its corrected p is below 0.05, otherwise as "not separated".

| | A | B | tests | expected |
|---|---|---|---|---|
| a | W, MS, P2 | the default score: `pred` of run A | 6 | synthetic: all three lower than `pred` (a point anomaly is spread over every window that holds it, and `pred` is what finds breaks of structure). SKAB: W higher; MS and P2 not known |
| b | W, MS, P2 | PyOD `TimeSeriesOD` + `KNN` | 6 | synthetic: W and MS higher, P2 not known. SKAB: all three lower (`KNN` has 0.99) |
| c | W, MS, P2 | PyOD `TimeSeriesOD` + `AutoEncoder` | 6 | synthetic: W and MS higher, P2 not known. SKAB: all three higher |
| d | W, MS, P2, trained | the same score of the untrained run (A0 `window`, A0 `multiscale`, B0 `embed`) | 6 | not known; `embed` gains nothing from training on these series (section 7.6) |
| e | W | the Gaussian on raw windows, without a network | 2 | not separated on either group, as on TSB-AD |

NAB has seven series. The smallest two-sided p a signed-rank test can give with seven pairs is 0.016, and no
correction over several comparisons lets that through. So the 13 comparisons are reported on NAB with the mean
difference, the series won and lost and the uncorrected p, and no test is read from them. Expected there: all
three candidates higher than `pred` and lower than PyOD's `AutoEncoder`; the rest not known.

The expectations are written down so that the report can say how many held (the sign of the mean difference, or
"not separated" for family e). They are not tests.

## What the run is allowed to say about the default score

`score='pred'` stays the default whatever comes out; changing it is the user's decision. The report will read
the outcome for each of `window` and `multiscale` by this rule, fixed here:

* **speaks against** making it the default, if it is behind `pred` in the planned test on the synthetic series or
  on SKAB;
* **speaks for** it, if it is ahead of `pred` in at least one of those two tests, behind in none, and its mean
  ROC-AUC on NAB is not below that of `pred`;
* **undecided** otherwise.

Section 7.16 already speaks for the two scores on TSB-AD; this rule is about the small benchmarks only, and the
report puts the two side by side.

## Reported without a test

* Mean ROC-AUC and average precision per group for all five scores of the four runs and for the references.
* The synthetic series by kind of anomaly (point, sub-sequence, both), five series each.
* MS against W and against `embed` of run A, per group.
* Checks: `pred`, `embed` and `combined` of runs A and A0 against the stored runs of section 7.6 (the fit of the
  network is the same, so they should be equal), and PyOD's `KNN` against the stored run of section 7.2 on the
  series both have.
* Fit time and scoring time.

## Not done

No tuning of the window, the ridge or the way the two scores are combined. No other JEPA version than the
default, no forecast masking. No measure that scores ranges of timestamps (the small benchmarks have been read by
point-wise ROC-AUC throughout). No change of a default.
