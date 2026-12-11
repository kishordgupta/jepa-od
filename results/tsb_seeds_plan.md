# Plan: all 37 versions with two more seeds on all of TSB-AD

Written on 2026-12-11, before the runs of this plan were started and before any of their scores was evaluated.

## Why

Every comparison of versions on TSB-AD so far rests on one seed (42), and the summary that compares all 37 versions
on the two pooled sets was computed after the planned tests had been read. This plan repeats that summary with
training runs that nobody has seen, so that (1) the order of the versions can be given with its dependence on the
seed, and (2) the comparison of all 37 versions under one set of tests is fixed before its data exist.

What it cannot do: the series are the 1070 that every earlier plan used. The new runs are new in their random
numbers only (initial weights, masks, order of the batches). This is a test of the seed, not of new data.

## What is known when this is written

* All results with seed 42, for every version, list and score.
* `lejepa`, trained, with the seeds 0 and 1 on M-Eva and U-Eva (REPORT.md section 7.9: the means differ from seed 42
  by at most 0.002).
* `straight`, trained, with the seeds 0 and 1 on all five lists (section 7.11, "not in the plan"). Its tests below
  are therefore not blind; they are kept in the correction and marked.
* A check that the code runs (2026-12-11, `results/check_seeds/` on the server, scores only, no measure computed):
  seed 42 was run again for `lejepa`, `midjepa` (M-Tuning) and `lewm`, `sadl` (U-Tuning) on two series each and gave
  the stored scores exactly (largest difference 0 for all three score types); `lejepa` and `midjepa` were run with
  seed 0 on one series of U-Tuning, trained and with zero epochs, and it was looked at whether the scores are finite
  and differ from those of seed 42. Nothing else of the new seeds has been seen.

## What is run

* **Versions.** All 37 `variant` values of version 0.9.0.
* **Seeds.** `random_state` 0 and 1, in addition to the stored runs with 42.
* **Lists.** All five: M-Eva (180 series), M-Tuning (20), U-Eva (350), U-Tuning (48), U-Rest (472).
* **Protocol.** That of section 7.9, unchanged: class defaults, fit on the training prefix, score the whole series,
  trained (10 epochs) and untrained (0 epochs) with the same seed. `subjepa`, `straight`, `motionjepa` and `logcosh`
  start from the network of `lewm`, so their untrained control is `lewm`'s with the same seed.
* **Classes.** As for seed 42: the PyOD port for the first sixteen versions, `jepa_od.TSJEPAOD` for the other 21.
* **Runs.** 370 trained and 330 untrained (`benchmarks/run_tsb.sh` with `QUEUE=seeds`); the 14 trained runs named
  above exist and are kept. The stored runs took 87 hours (trained) and 21 hours (untrained) of fitting and scoring
  for one seed.
* **Not run again.** The control without a network and the reference detectors do not depend on this seed.

## Tests fixed in advance

Measure: VUS-PR of the default score `pred`. Value of a series: the mean of its two runs with the seeds 0 and 1.
Sets: all 200 multivariate series (M-Eva and M-Tuning) and all 870 univariate series (U-Eva, U-Tuning, U-Rest).
Test: two-sided Wilcoxon signed-rank test on the differences that are not zero, paired by series.

* **(A) Against the default.** Each of the 36 other versions, trained, against `lejepa`, trained: 36 versions x 2
  sets = 72 tests, Holm correction over the 72.
* **(B) Against its own untrained network.** Each of the 37 versions, trained, against its zero-epoch control with
  the same seeds: 74 tests, Holm correction over the 74.

Reading: "ahead" or "behind" when the corrected p is below 0.05, by the sign of the mean difference; otherwise "not
separated"; "mixed" when the corrected p is below 0.05 and the signed ranks have the other sign than the mean.
With every test: the mean difference, the numbers of series better and worse, and a 95 % interval that resamples
the source datasets (the second field of the file name) and then the series within each (10 000 draws). A
difference is called "robust to sources" when that interval excludes zero.

A series whose run fails or gives a score that is not finite is run again once. If it fails again, it is left out of
that version's tests for both seeds and is named.

## Reported without a test, defined here

* **Replication of the seed-42 reading.** The same 72 and 74 tests computed on seed 42 alone, and how many of their
  readings (ahead, behind, not separated) the tests above repeat. A lead or a deficit of seed 42 counts as
  replicated when the test above gives the same reading.
* **The order.** Spearman's and Kendall's rank correlation of the 37 means, per set, between seed 42 and the mean
  of the seeds 0 and 1, and between the seeds 0 and 1; the places of every version with each seed.
* **The size of the seed's effect.** For every version and set, the three means (seeds 42, 0, 1), their range and
  standard deviation; for every version's difference to the default with the same seed, its three values and
  whether they have one sign.
* **The leaderboard.** The mean over the three seeds for every version, with the readings of (A) and (B).
* The scores `embed` and `combined`; the five lists one by one; the source datasets; all nine measures.

## Not done

No constant is changed, no version is added or dropped, and the budget stays at 10 epochs. The default `variant` and
the default `score` stay as they are whatever the outcome. The small benchmarks already have five seeds and are not
run again.
