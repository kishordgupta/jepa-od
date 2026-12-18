# `adajepa` on TSB-AD and the small benchmarks

AdaJEPA (arXiv 2606.32026) is a latent world model for control that adapts while it is used: after every step of the
controller, one gradient step on the prediction loss of the five most recent transitions updates the end of the
predictor and of the encoder, and every episode starts from the trained model. The model that the paper adapts is
that of temporal straightening, `straight` in this library. `adajepa` is trained exactly like `straight`; while a
series is scored it reads the windows in the order of time and takes one such update after every new patch. There
are no actions and no planner, and a series has thousands of patches where an episode of the paper has at most 30
steps: nothing here is a result about AdaJEPA. The tests were fixed in the addendum of 2026-12-18 for `adajepa` of
`results/tsb_more_plan.md` before the runs.

| key in the tables | the run | what it is |
|---|---|---|
| `adajepa` | 10 epochs, adaptation while scoring | the version |
| `adajepa [e0]` | zero epochs, adaptation while scoring | the untrained network of `lewm`, which only learns while it scores |
| `straight` | 10 epochs, no adaptation | the same fitted weights, frozen |
| `lewm [e0]` | zero epochs, no adaptation | the same untrained network, frozen |

The default version is `lejepa`.

*Added 2026-12-18.* The version of Section 4.16 was benchmarked like the versions before it, with three seeds from the start. It is trained exactly like `straight` and differs from it only while a series is scored: every new patch gives one update of the end of the predictor and of the per-patch encoder. So the stored runs of `straight` are this version with the adaptation switched off, and the comparison with them is the question of this section. Nothing here is a result about AdaJEPA: there are no actions and no planner, and a series is far longer than an episode of the paper.

**Setup.** The tests are in the addendum of 2026-12-18 for `adajepa` of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit f02c14f); the script that computes them was committed while the runs were going and before any measure of the version was read (commit 0e990f3). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons: (A) `adajepa` against the default version `lejepa`; (B) `adajepa` against `adajepa [e0]`, the run with zero epochs, which only learns while it scores; (C) `adajepa` against `straight`, the same fitted weights without the adaptation; (D) `adajepa [e0]` against `lewm [e0]`, the same untrained weights without the adaptation. With seed 42: 20 tests on the five lists and 8 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 8 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 8 tests in four families, as for the versions before. On the three small groups, ROC-AUC, five seeds: 12 tests. No measure of detection quality had been computed for the version on any series before the plan. Every constant is as committed and nothing was tuned.

The runs differ from those of the other versions in three ways, all for their cost, and the plan names them. One update of one window takes about 16 ms on a GPU and 3 ms on one CPU core, so the network was fitted on a GPU, as for every version, and moved to the CPU for every pass that adapts. The `pred` and the `embed` score of a series were read from one adapting pass. The three long lists were run in four parts each. Three checks were made before the queue, with scores only. On six series the version without updates, fitted on a GPU, returned the stored scores of `straight` with every value identical, so (C) compares the same fitted weights. On one series of each tuning list, trained and with zero epochs, a second adapting pass returned the scores of the kept pass exactly. On the same four runs the class itself, which adapts on the GPU, differed from the benchmark's scores by 0.1 to 0.4 % of the range of the scores (Spearman correlation 0.9995 to 0.9999): the scores of this section are not those of the class on a GPU to the last digit. All 30 runs have every series and none failed; no score is outside the finite numbers in any run. Fitting and scoring took 42.5 hours in all (65 minutes, up to 56 processes at a time; five were stopped once when another job came to their GPU, and continued).

**Findings.**

1. **On the multivariate series the adaptation hurts, and all of that is one source dataset.** `adajepa` has 0.394 against 0.429 for `straight` with seed 42 and 0.393 against 0.424 with the seeds 0 and 1 (significant on the pooled set, not robust to sources; on neither multivariate list is it separated among the 20 tests). The 25 GHL series fall from 0.348 to 0.016, which is the level of the other versions there (default version 0.015). GHL is where `straight` has its lead over `lewm` on the multivariate series (Section 7.11), and the adaptation removes it. Without GHL the difference is +0.008 with both readings of the seeds and nothing separates the two (not in the plan). The adaptation also loses on Exathlon (0.835 against 0.899) and SVDB, and gains on SMAP (0.431 against 0.373), SMD, CATSv2 and on all 13 TAO series.
2. **On the univariate series the adaptation helps, and all of that is one source dataset as well.** 0.357 against 0.308 with seed 42 and 0.383 against 0.316 with the seeds 0 and 1 (significant, not robust to sources). Of the three univariate lists only the 472 further series show it (0.337 against 0.232); on the evaluation list and the tuning list `adajepa` is not separated from `straight` and its mean is lower (0.382 against 0.398, 0.378 against 0.396). The 259 YAHOO series rise from 0.240 to 0.415. Without YAHOO the difference is -0.003 and -0.004 and nothing separates the two (not in the plan). Beside YAHOO the adaptation gains on WSD (0.543 against 0.412), TODS, MSL, SMAP and SMD, and loses on the 29 univariate OPPORTUNITY series (0.145 against 0.571; 0.588 lower with the seeds 0 and 1), on Exathlon (0.767 against 0.878) and on UCR (0.059 against 0.076, lower on 146 of 228 series).
3. **Where it helps and where it hurts goes with the length of the anomalies** (no tests). In three groups of equal size by the mean length of an anomalous stretch, the difference to `straight` is +0.057, -0.018 and -0.142 on the multivariate and +0.160, +0.056 and -0.067 on the univariate series, from the shortest anomalies (up to 122 and up to 3 timestamps) to the longest. By the length of the series it is +0.046, -0.025 and -0.125, and +0.157, +0.032 and -0.040, from the shortest to the longest. Both go the way that was written down before the runs: a model that keeps learning from the series also learns from an anomaly while the anomaly lasts. But the length of a series and of its anomalies come with the source dataset (YAHOO: series of 1,680 timestamps at the median, with anomalies of single timestamps; GHL: 200,000 timestamps, with anomalous stretches of about 970), so these views do not separate the kind of anomaly from the dataset.
4. **Against the default version it is ahead on both sets with every seed, and not robustly.** 0.394 against 0.352 and 0.357 against 0.267 with seed 42, 0.393 against 0.352 and 0.383 against 0.266 with the seeds 0 and 1; none of the four intervals over sources excludes zero. On the lists it is ahead on the multivariate evaluation list and on the 472 further univariate series (0.337 against 0.177), and not separated on the other three (univariate evaluation list: 0.382 against 0.378).
5. **Training still matters for a network that learns while it scores.** The trained run is ahead of the run with zero epochs by 0.023 and 0.024 on the multivariate and by 0.126 and 0.110 on the univariate series; all four are robust to sources, and four of the five lists show it.
6. **On its own the adaptation does little.** An untrained network that only learns while it scores is not separated from the same network frozen on the multivariate series (0.372 against 0.371; 0.369 against 0.361) and is ahead of it by 0.013 and 0.035 on the univariate ones (significant, not robust to sources; on the lists only the 472 further series show it). It stays far below the trained runs. The updates while scoring do not replace the fit.
7. **All eight readings on the pooled sets repeat** between seed 42 and the seeds 0 and 1.
8. **Against the larger picture** (no tests). Among the 42 versions before it and itself, with the default `pred` score, the version has the highest mean on the univariate series (0.357 with seed 42, 0.375 over the three seeds; the highest before it were 0.348) and the fourth on the multivariate series (0.394; first is `straight`). The optional score `action` of `intact-4od-jepa`, which is not a default score, is higher on the univariate series (0.388 and 0.385). `adajepa` stays below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a network (0.508). Its `embed` score is a little below that of `straight` (0.359 against 0.366 and 0.443 against 0.452).
9. **On the small benchmarks the adaptation hurts on two groups of three.** On the synthetic series `adajepa` is behind `straight` (0.864 against 0.894, on all 15 series) and on SKAB far behind it (0.368 against 0.632); on NAB the two are not separated (0.676 against 0.622). A ROC-AUC below 0.5 means that on SKAB the anomalous stretches get lower scores than the rest; with zero epochs the same happens (0.318 against 0.810 for the frozen network). Why the order turns around was not looked into. Every SKAB series has one anomalous stretch of about 400 of its 1,150 timestamps, a change of operation that lasts, which is the case of finding 3. Against the default version the version is behind on the synthetic series (0.941) and on SKAB (0.825). Training is not separated from zero epochs in any group.
10. **Cost.** Scoring all 1070 series took 6.0 hours against 0.3 for `straight`, 19 times as long, and the fit 1.9 hours against 0.9, because `fit` scores the training part with an adapting pass for its threshold. These are sums over the runs, with the adapting passes on one CPU core each.

**What this means.**

* Adaptation while scoring is not a general gain for this detector. On each set its whole effect is one source dataset: YAHOO up on the univariate series, GHL down on the multivariate ones. Elsewhere it gains on some sources and loses on others, and loses most where an anomaly is a change that lasts (GHL, OPPORTUNITY, SKAB).
* The highest `pred` mean on the univariate series is, like the univariate leads of `strokejepa`, of the score `action` of `intact-4od-jepa` and of the versions of Sections 7.18 and 7.19, a lead on YAHOO and WSD that does not hold when the source datasets are resampled.
* The default version and the default score of the detector are unchanged, as the plan says. The version is behind the default version on the synthetic series and on SKAB, and scoring costs 19 times as much as for `straight`.
* A property of the update that may matter for long series, not tested: the step is the first step of a newly made Adam, which moves every adapted weight by about its rate whatever the size of the error (5e-4 for the end of the predictor, 1e-5 for the encoder). An episode of the paper has at most 30 such steps. A series here has up to 90,000, and nothing pulls the weights back within it.
* The limits: one training budget of 10 epochs; the rates, the number of steps, the buffer, what is adapted and how often are the paper's values for short episodes and were not varied; the fits ran on GPUs and the updates on a CPU, where the class on a GPU gives slightly different scores; all five TSB-AD lists had been used by earlier sections, although nothing about the version was chosen on them. Findings 3, 8 and 10 and the statements about single source datasets in findings 1 and 2 are not planned tests, and the table with one source dataset left out was added after the results were read.

Coverage: the version trained and with zero epochs, both with adaptation, with the seeds 42, 0 and 1 on 5 lists (1070 series), 30 runs; every run has every series; series with an error: 0; fitting and scoring took 42.5 hours in all (the fits on shared GPUs, the passes that adapt on one CPU core each); largest GPU memory of a run 0.2 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled. The rows of `lejepa` and `straight` are the stored runs; the zero-epoch run of `straight` is that of `lewm`, the untrained network without adaptation. The three reference rows are from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| straight | `pred` | 0.427 / 0.369 | 0.444 / 0.391 | 0.398 / 0.309 | 0.396 / 0.304 | 0.232 / 0.143 | 0.429 / 0.371 | 0.308 / 0.219 |
| straight | `embed` | 0.364 / 0.366 | 0.389 / 0.388 | 0.468 / 0.472 | 0.435 / 0.437 | 0.442 / 0.442 | 0.366 / 0.368 | 0.452 / 0.454 |
| straight | `combined` | 0.381 / 0.373 | 0.404 / 0.396 | 0.484 / 0.473 | 0.452 / 0.439 | 0.443 / 0.436 | 0.383 / 0.376 | 0.460 / 0.451 |
| adajepa | `pred` | 0.395 / 0.371 | 0.390 / 0.377 | 0.382 / 0.291 | 0.378 / 0.283 | 0.337 / 0.182 | 0.394 / 0.372 | 0.357 / 0.232 |
| adajepa | `embed` | 0.357 / 0.357 | 0.381 / 0.378 | 0.456 / 0.454 | 0.417 / 0.419 | 0.436 / 0.431 | 0.359 / 0.359 | 0.443 / 0.440 |
| adajepa | `combined` | 0.374 / 0.367 | 0.389 / 0.382 | 0.465 / 0.454 | 0.434 / 0.418 | 0.440 / 0.431 | 0.375 / 0.368 | 0.450 / 0.439 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 20 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 20)

|  | A | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| A | `adajepa` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| C | `adajepa` | `straight`: the same fitted weights, no adaptation | not separated | not separated | not separated | not separated | adaptation helps | 4 not separated, 1 adaptation helps |
| D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | not separated | not separated | not separated | not separated | adaptation helps | 4 not separated, 1 adaptation helps |

#### Seed 42: the 20 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 20) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.395 / 0.351 | +0.044 [+0.022, +0.067] | 122 / 58 | <0.001 | <0.001 | ahead |
| 2 | A | `adajepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.390 / 0.363 | +0.027 [-0.009, +0.065] | 14 / 6 | 0.090 | 0.807 | not separated |
| 3 | A | `adajepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.382 / 0.378 | +0.004 [-0.029, +0.036] | 204 / 143 | 0.012 | 0.146 | not separated |
| 4 | A | `adajepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.378 / 0.337 | +0.042 [-0.037, +0.121] | 27 / 20 | 0.153 | 1.000 | not separated |
| 5 | A | `adajepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.337 / 0.177 | +0.160 [+0.132, +0.189] | 341 / 126 | <0.001 | <0.001 | ahead |
| 6 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M-Eva | 180 | 0.395 / 0.371 | +0.024 [+0.016, +0.032] | 140 / 39 | <0.001 | <0.001 | training helps |
| 7 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M-Tuning | 20 | 0.390 / 0.377 | +0.013 [-0.010, +0.039] | 14 / 6 | 0.189 | 1.000 | not separated |
| 8 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Eva | 350 | 0.382 / 0.291 | +0.091 [+0.073, +0.109] | 303 / 42 | <0.001 | <0.001 | training helps |
| 9 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Tuning | 48 | 0.378 / 0.283 | +0.095 [+0.047, +0.149] | 37 / 9 | <0.001 | <0.001 | training helps |
| 10 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Rest | 472 | 0.337 / 0.182 | +0.154 [+0.133, +0.178] | 413 / 38 | <0.001 | <0.001 | training helps |
| 11 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M-Eva | 180 | 0.395 / 0.427 | -0.033 [-0.060, -0.006] | 73 / 106 | 0.019 | 0.214 | not separated |
| 12 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M-Tuning | 20 | 0.390 / 0.444 | -0.053 [-0.113, -0.005] | 6 / 14 | 0.048 | 0.484 | not separated |
| 13 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Eva | 350 | 0.382 / 0.398 | -0.016 [-0.040, +0.009] | 168 / 178 | 0.255 | 1.000 | not separated |
| 14 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Tuning | 48 | 0.378 / 0.396 | -0.018 [-0.074, +0.034] | 21 / 25 | 0.756 | 1.000 | not separated |
| 15 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Rest | 472 | 0.337 / 0.232 | +0.105 [+0.081, +0.129] | 298 / 160 | <0.001 | <0.001 | adaptation helps |
| 16 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M-Eva | 180 | 0.371 / 0.369 | +0.002 [-0.016, +0.021] | 80 / 99 | 0.536 | 1.000 | not separated |
| 17 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M-Tuning | 20 | 0.377 / 0.391 | -0.013 [-0.033, +0.003] | 6 / 14 | 0.165 | 1.000 | not separated |
| 18 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Eva | 350 | 0.291 / 0.309 | -0.018 [-0.039, +0.003] | 170 / 175 | 0.390 | 1.000 | not separated |
| 19 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Tuning | 48 | 0.283 / 0.304 | -0.020 [-0.083, +0.032] | 24 / 22 | 0.781 | 1.000 | not separated |
| 20 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Rest | 472 | 0.182 / 0.143 | +0.039 [+0.025, +0.053] | 297 / 164 | <0.001 | <0.001 | adaptation helps |

#### Seed 42: the 8 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 8; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 20, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 8) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | M (200) | 200 | 0.394 / 0.352 | +0.042 [+0.022, +0.063] | 136 / 64 | <0.001 | <0.001 | ahead | [-0.002, +0.088] | no |
| 2 | A | `adajepa` | the default version `lejepa`, trained | U (870) | 870 | 0.357 / 0.267 | +0.091 [+0.070, +0.112] | 572 / 289 | <0.001 | <0.001 | ahead | [-0.053, +0.181] | no |
| 3 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M (200) | 200 | 0.394 / 0.372 | +0.023 [+0.015, +0.030] | 154 / 45 | <0.001 | <0.001 | training helps | [+0.009, +0.039] | yes |
| 4 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U (870) | 870 | 0.357 / 0.232 | +0.126 [+0.111, +0.140] | 753 / 89 | <0.001 | <0.001 | training helps | [+0.044, +0.193] | yes |
| 5 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M (200) | 200 | 0.394 / 0.429 | -0.035 [-0.060, -0.010] | 79 / 120 | 0.005 | 0.010 | adaptation hurts | [-0.126, +0.036] | no |
| 6 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U (870) | 870 | 0.357 / 0.308 | +0.050 [+0.033, +0.067] | 487 / 363 | <0.001 | <0.001 | adaptation helps | [-0.058, +0.127] | no |
| 7 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M (200) | 200 | 0.372 / 0.371 | +0.001 [-0.016, +0.018] | 86 / 113 | 0.319 | 0.319 | not separated | [-0.026, +0.026] | no |
| 8 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U (870) | 870 | 0.232 / 0.219 | +0.013 [+0.001, +0.025] | 491 / 361 | <0.001 | <0.001 | adaptation helps | [-0.052, +0.081] | no |

#### The seeds 0 and 1: the 8 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `adajepa` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.020, +0.061] | 134 / 66 | <0.001 | <0.001 | ahead | [-0.003, +0.087] | no |
| 2 | A2 | `adajepa` | the default version `lejepa`, trained | U (870) | 870 | 0.383 / 0.266 | +0.117 [+0.095, +0.139] | 610 / 251 | <0.001 | <0.001 | ahead | [-0.042, +0.216] | no |
| 3 | B2 | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M (200) | 200 | 0.393 / 0.369 | +0.024 [+0.017, +0.032] | 157 / 43 | <0.001 | <0.001 | training helps | [+0.010, +0.040] | yes |
| 4 | B2 | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U (870) | 870 | 0.383 / 0.273 | +0.110 [+0.098, +0.123] | 728 / 106 | <0.001 | <0.001 | training helps | [+0.045, +0.160] | yes |
| 5 | C2 | `adajepa` | `straight`: the same fitted weights, no adaptation | M (200) | 200 | 0.393 / 0.424 | -0.031 [-0.055, -0.007] | 83 / 117 | 0.027 | 0.027 | adaptation hurts | [-0.116, +0.037] | no |
| 6 | C2 | `adajepa` | `straight`: the same fitted weights, no adaptation | U (870) | 870 | 0.383 / 0.316 | +0.067 [+0.048, +0.087] | 507 / 351 | <0.001 | <0.001 | adaptation helps | [-0.078, +0.168] | no |
| 7 | D2 | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M (200) | 200 | 0.369 / 0.361 | +0.008 [-0.010, +0.025] | 89 / 110 | 0.675 | 0.675 | not separated | [-0.021, +0.037] | no |
| 8 | D2 | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U (870) | 870 | 0.273 / 0.238 | +0.035 [+0.018, +0.053] | 482 / 383 | <0.001 | <0.001 | adaptation helps | [-0.082, +0.104] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (8 of 8 repeated)

| comparison | A | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|
| A | `adajepa` | M (200) | ahead | ahead | yes |
| A | `adajepa` | U (870) | ahead | ahead | yes |
| B | `adajepa` | M (200) | training helps | training helps | yes |
| B | `adajepa` | U (870) | training helps | training helps | yes |
| C | `adajepa` | M (200) | adaptation hurts | adaptation hurts | yes |
| C | `adajepa` | U (870) | adaptation helps | adaptation helps | yes |
| D | `adajepa [e0]` | M (200) | not separated | not separated | yes |
| D | `adajepa [e0]` | U (870) | adaptation helps | adaptation helps | yes |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| `lejepa [e0]` | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| `straight` | 0.429 | 0.424 | 0.425 | 0.426 | 0.308 | 0.329 | 0.303 | 0.313 |
| `lewm [e0]` | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| `adajepa` | 0.394 | 0.394 | 0.393 | 0.393 | 0.357 | 0.387 | 0.379 | 0.375 |
| `adajepa [e0]` | 0.372 | 0.368 | 0.370 | 0.370 | 0.232 | 0.270 | 0.276 | 0.259 |

#### Not tested: place of `adajepa` among the 42 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place). Not among them, because it is not a default score: `intact-4od-jepa` with `pred_score='action'`, 0.388 on the univariate set with seed 42 and 0.385 as the mean of the three seeds (Section 7.23)

| by | M (200) | U (870) |
|---|---|---|
| seed 42 | 0.394, 4 of 43 (first: straight 0.429; `lejepa` 20., `straight` 1.) | 0.357, 1 of 43 (first: adajepa 0.357; `lejepa` 23., `straight` 9.) |
| mean of the seeds 42, 0 and 1 | 0.393, 4 of 43 (first: straight 0.426; `lejepa` 20., `straight` 1.) | 0.375, 1 of 43 (first: adajepa 0.375; `lejepa` 24., `straight` 9.) |

#### Not tested: time to fit and to score the runs with seed 42 on all five lists (rough figures: shared GPUs, and many runs at a time on the CPU). For `adajepa` the fit includes the adapting pass over the training part that gives the threshold, and both passes that adapt run on one CPU core; the other versions are scored on the GPU

| run | series | fitting, hours | scoring, hours | both, seconds per series | largest GPU memory, GB |
|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 0.74 | 8.8 | 0.58 |
| `straight` | 1070 | 0.90 | 0.32 | 4.1 | 0.45 |
| `adajepa` | 1070 | 1.91 | 6.02 | 26.7 | 0.23 |
| `adajepa [e0]` | 1070 | 0.88 | 5.84 | 22.6 | 0.19 |

#### Not tested: mean VUS-PR of `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | straight | adajepa | lewm [e0] | adajepa [e0] | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.244 | 0.216 | 0.160 | 0.181 | -0.028 | 9 / 22 |
| Exathlon | 27 | 0.898 | 0.899 | 0.835 | 0.899 | 0.839 | -0.064 | 4 / 23 |
| SMAP | 27 | 0.286 | 0.373 | 0.431 | 0.380 | 0.387 | +0.058 | 17 / 10 |
| GHL | 25 | 0.015 | 0.348 | 0.016 | 0.022 | 0.007 | -0.333 | 1 / 24 |
| SMD | 22 | 0.434 | 0.450 | 0.498 | 0.454 | 0.489 | +0.047 | 15 / 7 |
| MSL | 16 | 0.399 | 0.439 | 0.474 | 0.430 | 0.456 | +0.035 | 6 / 9 |
| MITDB | 13 | 0.074 | 0.113 | 0.092 | 0.080 | 0.076 | -0.021 | 3 / 10 |
| TAO | 13 | 0.841 | 0.858 | 0.888 | 0.869 | 0.866 | +0.030 | 13 / 0 |
| OPPORTUNITY | 8 | 0.128 | 0.132 | 0.120 | 0.131 | 0.119 | -0.012 | 3 / 5 |
| CATSv2 | 6 | 0.161 | 0.136 | 0.269 | 0.119 | 0.139 | +0.133 | 5 / 1 |
| LTDB | 5 | 0.295 | 0.360 | 0.344 | 0.304 | 0.281 | -0.016 | 1 / 4 |
| SWaT | 2 | 0.357 | 0.403 | 0.328 | 0.382 | 0.298 | -0.075 | 0 / 2 |
| CreditCard | 1 | 0.123 | 0.095 | 0.101 | 0.092 | 0.100 | +0.005 | 1 / 0 |
| PSM | 1 | 0.197 | 0.274 | 0.203 | 0.235 | 0.246 | -0.070 | 0 / 1 |
| Genesis | 1 | 0.030 | 0.020 | 0.018 | 0.008 | 0.012 | -0.002 | 0 / 1 |
| GECCO | 1 | 0.039 | 0.329 | 0.709 | 0.037 | 0.653 | +0.380 | 1 / 0 |
| Daphnet | 1 | 0.438 | 0.415 | 0.308 | 0.469 | 0.316 | -0.107 | 0 / 1 |
| all | 200 | 0.352 | 0.429 | 0.394 | 0.371 | 0.372 | -0.035 | 79 / 120 |

#### Not tested: mean VUS-PR of `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | straight | adajepa | lewm [e0] | adajepa [e0] | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.240 | 0.415 | 0.226 | 0.228 | +0.174 | 194 / 55 |
| UCR | 228 | 0.036 | 0.076 | 0.059 | 0.031 | 0.026 | -0.016 | 82 / 146 |
| WSD | 111 | 0.265 | 0.412 | 0.543 | 0.072 | 0.261 | +0.131 | 84 / 20 |
| SMD | 38 | 0.506 | 0.681 | 0.739 | 0.348 | 0.464 | +0.057 | 27 / 11 |
| Exathlon | 32 | 0.923 | 0.878 | 0.767 | 0.882 | 0.756 | -0.111 | 9 / 23 |
| OPPORTUNITY | 29 | 0.804 | 0.571 | 0.145 | 0.519 | 0.135 | -0.426 | 2 / 27 |
| NAB | 28 | 0.276 | 0.307 | 0.289 | 0.291 | 0.222 | -0.018 | 13 / 15 |
| Stock | 20 | 0.719 | 0.690 | 0.711 | 0.700 | 0.689 | +0.021 | 19 / 1 |
| SVDB | 20 | 0.128 | 0.233 | 0.206 | 0.122 | 0.122 | -0.027 | 5 / 15 |
| SMAP | 19 | 0.448 | 0.485 | 0.566 | 0.398 | 0.447 | +0.081 | 13 / 6 |
| IOPS | 17 | 0.375 | 0.371 | 0.320 | 0.147 | 0.253 | -0.051 | 7 / 8 |
| TODS | 15 | 0.487 | 0.500 | 0.592 | 0.456 | 0.504 | +0.092 | 13 / 2 |
| NEK | 9 | 0.947 | 0.938 | 0.941 | 0.921 | 0.916 | +0.002 | 4 / 4 |
| MSL | 9 | 0.388 | 0.415 | 0.503 | 0.337 | 0.387 | +0.088 | 7 / 2 |
| MGAB | 9 | 0.008 | 0.072 | 0.036 | 0.005 | 0.005 | -0.036 | 0 / 9 |
| LTDB | 9 | 0.316 | 0.377 | 0.338 | 0.332 | 0.311 | -0.038 | 2 / 7 |
| MITDB | 8 | 0.101 | 0.155 | 0.140 | 0.105 | 0.107 | -0.014 | 2 / 6 |
| SED | 3 | 0.048 | 0.118 | 0.047 | 0.048 | 0.043 | -0.070 | 0 / 3 |
| TAO | 3 | 0.911 | 0.886 | 0.905 | 0.896 | 0.893 | +0.019 | 3 / 0 |
| CATSv2 | 1 | 0.259 | 0.389 | 0.363 | 0.175 | 0.285 | -0.026 | 0 / 1 |
| SWaT | 1 | 0.428 | 0.430 | 0.165 | 0.294 | 0.144 | -0.264 | 0 / 1 |
| Daphnet | 1 | 0.462 | 0.450 | 0.451 | 0.243 | 0.441 | +0.002 | 1 / 0 |
| Power | 1 | 0.074 | 0.088 | 0.076 | 0.165 | 0.071 | -0.011 | 0 / 1 |
| all | 870 | 0.267 | 0.308 | 0.357 | 0.219 | 0.232 | +0.050 | 487 / 363 |

#### Not in the plan, added after the results were read: (C) with one source dataset left out, for the two source datasets that move the sum of the differences most (`pred`, mean difference in VUS-PR, `adajepa` minus `straight`; the p-values are of a two-sided Wilcoxon signed-rank test, not corrected, and belong to no family of the plan)

| set | seeds | (C) on all series | left out | its series | (C) on its series | (C) on the other series | adajepa / straight better on the others | p on the others (not corrected) |
|---|---|---|---|---|---|---|---|---|
| M (200) | seed 42 | -0.035 | GHL | 25 | -0.333 | +0.008 | 78 / 96 | 0.701 |
| M (200) | seed 42 | -0.035 | Exathlon | 27 | -0.064 | -0.030 | 75 / 97 | 0.062 |
| M (200) | the seeds 0 and 1 | -0.031 | GHL | 25 | -0.308 | +0.008 | 82 / 93 | 0.746 |
| M (200) | the seeds 0 and 1 | -0.031 | Exathlon | 27 | -0.062 | -0.026 | 81 / 92 | 0.188 |
| U (870) | seed 42 | +0.050 | YAHOO | 259 | +0.174 | -0.003 | 293 / 308 | 0.804 |
| U (870) | seed 42 | +0.050 | WSD | 111 | +0.131 | +0.038 | 403 / 343 | <0.001 |
| U (870) | the seeds 0 and 1 | +0.067 | YAHOO | 259 | +0.236 | -0.004 | 313 / 289 | 0.153 |
| U (870) | the seeds 0 and 1 | +0.067 | OPPORTUNITY | 29 | -0.588 | +0.090 | 506 / 323 | <0.001 |

#### Not tested: (C) by the length of the series (timestamps), in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 1,096 | 23,687 | 67 | 0.462 | 0.508 | +0.046 | 42 / 24 |
| M (200) | middle third | 23,689 | 150,000 | 66 | 0.570 | 0.546 | -0.025 | 20 / 46 |
| M (200) | highest third | 150,000 | 650,000 | 67 | 0.257 | 0.131 | -0.125 | 17 / 50 |
| U (870) | lowest third | 1,000 | 4,031 | 290 | 0.271 | 0.428 | +0.157 | 209 / 70 |
| U (870) | middle third | 4,031 | 20,000 | 290 | 0.342 | 0.374 | +0.032 | 180 / 103 |
| U (870) | highest third | 20,000 | 900,000 | 290 | 0.309 | 0.270 | -0.040 | 98 / 190 |

#### Not tested: (C) by the share of anomalous timestamps, in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 0.0016 | 0.0179 | 67 | 0.326 | 0.256 | -0.070 | 23 / 43 |
| M (200) | middle third | 0.0187 | 0.0628 | 66 | 0.332 | 0.322 | -0.009 | 28 / 38 |
| M (200) | highest third | 0.0628 | 0.3156 | 67 | 0.628 | 0.603 | -0.025 | 28 / 39 |
| U (870) | lowest third | 0.0000 | 0.0033 | 290 | 0.172 | 0.272 | +0.100 | 157 / 114 |
| U (870) | middle third | 0.0033 | 0.0098 | 290 | 0.279 | 0.372 | +0.093 | 201 / 89 |
| U (870) | highest third | 0.0099 | 0.3156 | 290 | 0.473 | 0.429 | -0.044 | 129 / 160 |

#### Not tested: (C) by the mean length of an anomalous stretch (timestamps; not named in the addendum, added before any measure was read), in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 1 | 122 | 67 | 0.469 | 0.525 | +0.057 | 47 / 19 |
| M (200) | middle third | 125 | 524 | 66 | 0.265 | 0.247 | -0.018 | 20 / 46 |
| M (200) | highest third | 532 | 18,610 | 67 | 0.551 | 0.409 | -0.142 | 12 / 55 |
| U (870) | lowest third | 1 | 3 | 290 | 0.267 | 0.427 | +0.160 | 226 / 53 |
| U (870) | middle third | 3 | 100 | 290 | 0.302 | 0.358 | +0.056 | 163 / 118 |
| U (870) | highest third | 101 | 1,876 | 290 | 0.354 | 0.287 | -0.067 | 98 / 192 |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero epochs; the zero-epoch run of `straight` is that of `lewm`

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| straight | 0.894 / 0.799 | 0.938 / 0.943 | 0.936 / 0.888 | 0.632 / 0.810 | 0.756 / 0.873 | 0.701 / 0.868 | 0.622 / 0.661 | 0.646 / 0.642 | 0.665 / 0.662 |
| adajepa | 0.864 / 0.830 | 0.938 / 0.939 | 0.926 / 0.905 | 0.368 / 0.318 | 0.793 / 0.887 | 0.624 / 0.753 | 0.676 / 0.586 | 0.659 / 0.670 | 0.691 / 0.664 |

#### Small benchmarks: the readings of the 12 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 12)

|  | A | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| A | `adajepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | not separated | not separated | not separated | 3 not separated |
| C | `adajepa` | `straight`: the same fitted weights, no adaptation | adaptation hurts | adaptation hurts | not separated | 2 adaptation hurts, 1 not separated |
| D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | not separated | adaptation hurts | not separated | 2 not separated, 1 adaptation hurts |

#### Small benchmarks: the 12 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 12) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | synthetic | 15 | 0.864 / 0.941 | -0.077 [-0.098, -0.053] | 1 / 14 | <0.001 | 0.003 | behind |
| 2 | A | `adajepa` | the default version `lejepa`, trained | SKAB | 16 | 0.368 / 0.825 | -0.457 [-0.502, -0.412] | 0 / 16 | <0.001 | <0.001 | behind |
| 3 | A | `adajepa` | the default version `lejepa`, trained | NAB | 7 | 0.676 / 0.628 | +0.048 [-0.024, +0.121] | 4 / 3 | 0.375 | 0.908 | not separated |
| 4 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | synthetic | 15 | 0.864 / 0.830 | +0.034 [-0.006, +0.079] | 6 / 9 | 0.599 | 0.908 | not separated |
| 5 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | SKAB | 16 | 0.368 / 0.318 | +0.050 [+0.000, +0.104] | 10 / 6 | 0.193 | 0.781 | not separated |
| 6 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | NAB | 7 | 0.676 / 0.586 | +0.090 [+0.020, +0.157] | 5 / 2 | 0.078 | 0.547 | not separated |
| 7 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | synthetic | 15 | 0.864 / 0.894 | -0.030 [-0.040, -0.021] | 0 / 15 | <0.001 | <0.001 | adaptation hurts |
| 8 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | SKAB | 16 | 0.368 / 0.632 | -0.264 [-0.346, -0.178] | 2 / 14 | <0.001 | 0.003 | adaptation hurts |
| 9 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | NAB | 7 | 0.676 / 0.622 | +0.054 [+0.014, +0.098] | 5 / 2 | 0.109 | 0.656 | not separated |
| 10 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | synthetic | 15 | 0.830 / 0.799 | +0.031 [+0.003, +0.060] | 8 / 7 | 0.303 | 0.908 | not separated |
| 11 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | SKAB | 16 | 0.318 / 0.810 | -0.492 [-0.539, -0.442] | 0 / 16 | <0.001 | <0.001 | adaptation hurts |
| 12 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | NAB | 7 | 0.586 / 0.661 | -0.075 [-0.167, +0.012] | 2 / 5 | 0.156 | 0.781 | not separated |
