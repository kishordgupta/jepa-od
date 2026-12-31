# `pireg`, `atlas`, `l2wm` and `ananke` on TSB-AD and the small benchmarks

Four versions, three from papers of the end of December 2026 and one from September 2026, each written from its
paper with the parts for actions and planning left out. The tests were fixed in the addendum of 2026-12-31 of
`results/tsb_more_plan.md` before the runs; that addendum also says what was seen of the four before, and that the
predictor of `l2wm` and the weight of the regulariser of `pireg` were fixed after diagnostics on synthetic series.

| key in the tables | paper | what it does |
|---|---|---|
| `pireg` | "On JEPA Isotropy", arXiv 2612.47036 | `lejepa` with the test for a standard Gaussian moved from the embeddings to the predictions |
| `atlas` | ATLAS, arXiv 2609.36333 | `lewm` with SIGReg replaced by WEMReg, a Wasserstein distance between projections of the embeddings and a Gaussian, plus a relational term that keeps the pairwise distances of the hidden layer of the per-patch encoder |
| `atlas [wem]` | the same without the relational term | `relational_weight=0`: `lewm` with WEMReg in place of SIGReg |
| `l2wm` | L2WM, arXiv 2612.39633 | no Transformer in the predictor: the next embedding is the present one plus an update of low rank whose directions depend on the last three states; trained on rollouts with WEMReg |
| `ananke` | Ananke-WM, arXiv 2612.43483 | the embedding of a patch is a set of points on hyperboloids; a causal Transformer gives every point a rotation and a boost in closed form |

The default version is `lejepa`, which `pireg` changes; `lewm` is the version that `atlas` changes and the plain
form of what `l2wm` and `ananke` do. A zero-epoch control is the same network without training; `pireg` has that
of `lejepa` and the two readings of `atlas` have that of `lewm`.

*Added 2026-12-31.* The four versions of Section 4.18 were benchmarked like the versions before them, with three seeds from the start. `pireg` is `lejepa` with the Gaussian test moved from the embeddings to the predictions, so the stored runs of `lejepa` are its reference. `atlas` is `lewm` with two things changed, and it is read twice: as the paper has it, and without its relational term (`atlas [wem]`, a second network: `lewm` with WEMReg in place of SIGReg and nothing else). `l2wm` and `ananke` have predictors of their own. Nothing here is a result about predictive isotropy, ATLAS, L2WM or Ananke-WM as their papers use them: there are no actions and no planner, all four were made for images, and several constants are this library's (Section 4.18).

**Setup.** The tests are in the addendum of 2026-12-31 of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit 53ba348); the script that computes them was committed while the runs were going and before any measure of the versions was read (commit 78d7868). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons, for the five readings: (A) each against the default version `lejepa`; (B) each against its run with zero epochs, which for `pireg` is that of `lejepa` and for the two readings of `atlas` that of `lewm`; (C) `atlas`, `atlas [wem]`, `l2wm` and `ananke` against `lewm`, trained; (D) `atlas` against `atlas [wem]`. With seed 42: 75 tests on the five lists and 30 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 30 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 30 tests in four families, as for the versions before. On the three small groups, ROC-AUC, five seeds: 45 tests. Every constant is as committed and nothing was tuned.

More had been seen before the plan than a check that the code runs, and the addendum lists it. While the four were written, ROC-AUC values on series of the generator of the synthetic group were printed. The mixing matrix of `l2wm` and the weight of the regulariser of `pireg` were changed after diagnostics on such series, and for `pireg` the weight chosen also had the highest ROC-AUC of the five tried there (Section 4.18). So the synthetic group is not unseen for these versions. No measure had been computed on TSB-AD, SKAB or NAB.

All 105 runs (the seven runs of a seed on each of the five lists) have every series and none failed; no score is outside the finite numbers in any run. Before the queue every reading was run on one series of each tuning list, trained and with zero epochs, with scores only; three fits with one seed on a GPU returned the same scores to the last digit for each reading and for the default version. The queue took 3.8 hours with up to 28 processes at a time on GPUs shared with other work; fitting and scoring add up to 37.8 hours over the runs.

**Findings.**

1. **`atlas` cannot be told from `lewm`, with or without its relational term.** Against `lewm` the differences on the pooled sets are +0.001 and -0.002 with seed 42 and +0.001 and -0.003 with the seeds 0 and 1; for `atlas [wem]` they are +0.001 and -0.002, and +0.003 and -0.003. No list and no set separates either reading from `lewm`. Replacing SIGReg by WEMReg gives the same detector under this budget, as replacing it by MIGReg did (Section 7.25). Against the default version `atlas` therefore reads as `lewm` does: ahead on the multivariate series (0.393 against 0.352 with seed 42 and 0.391 against 0.352 with the seeds 0 and 1, robust to sources) and on the univariate ones (0.294 against 0.267 and 0.304 against 0.266, significant, not robust). Four of the five lists show it. Training adds 0.022 and 0.030 on the multivariate series (robust with the seeds 0 and 1) and 0.075 and 0.067 on the univariate ones (robust).
2. **The relational term of `atlas` changes nothing that repeats.** The two readings differ by at most 0.001 in the mean on every list and set. With seed 42 `atlas` is ahead of `atlas [wem]` on the univariate set and on the univariate evaluation list, by less than 0.001; with the seeds 0 and 1 the univariate set is not separated and the multivariate one is mixed (the mean 0.001 lower, 120 of the 196 series that differ higher).
3. **`pireg` is behind the default version on the univariate series and level with it on the multivariate ones.** 0.249 against 0.267 with seed 42 and 0.250 against 0.266 with the seeds 0 and 1; both are significant and robust to sources. Of the three univariate lists the 472 further series show it (0.157 against 0.177). With seed 42 the largest losses are on IOPS (0.273 against 0.375) and WSD (0.178 against 0.265). On the multivariate series the two have 0.351 and 0.352 with seed 42, not separated; with the seeds 0 and 1 the test is significant with a mean difference below 0.001 (126 of the 197 series that differ are higher), not robust. Training still helps `pireg` on the univariate series, by 0.014 and 0.012 over the untrained network (robust to sources). The default version gains 0.032 and 0.028 from the same start. So with the Gaussian test on the predictions, training gains less than half of what it gains with the test on the embeddings. The `embed` score is that of the default version (three-seed means 0.355 and 0.450 against 0.355 and 0.445).
4. **`l2wm` is ahead of the default version on both sets, not robust to sources, and on TSB-AD its training does not help.** 0.388 against 0.352 on the multivariate and 0.310 against 0.267 on the univariate series with seed 42; 0.389 against 0.352 and 0.319 against 0.266 with the seeds 0 and 1. All four are significant and none is robust to sources. Of the lists the multivariate evaluation list and the 472 further univariate series show it. Against `lewm` no list and no set separates it. On the multivariate set the 25 GHL series have 0.132 against 0.015 for the default version, and SMD is lower (0.319 against 0.434); without GHL the difference on the other 175 series is +0.024 and +0.022 (not in the plan). On the univariate set the 259 YAHOO series carry most of the lead (0.337 against 0.215); without them the difference on the other 611 series is +0.009 and +0.015 (not in the plan). On the univariate set the trained network is behind its own run with zero epochs: 0.310 against 0.328 with seed 42 and 0.319 against 0.354 with the seeds 0 and 1 (significant, not robust; of the lists the 472 further series show it, 0.250 against 0.302). With seed 42 training loses on YAHOO (0.337 against 0.384), WSD (0.283 against 0.492) and SMAP (0.337 against 0.549), and gains on OPPORTUNITY (0.454 against 0.058), UCR (0.065 against 0.029) and SVDB (0.325 against 0.178). On the multivariate set the trained and the untrained network have the same mean with seed 42 (0.388) and differ by 0.001 with the seeds 0 and 1 (significant, not robust). The untrained predictor returns the present state, so its `pred` score is the change of the embedding of a random encoder over one to five patches. With three seeds that score has 0.346 on the univariate series, which would be the fifth place among the trained runs of all versions (no test). It was known before the benchmark that the predictor of `l2wm` moves little from the identity in ten epochs (Section 4.18); a longer budget was not run.
5. **`ananke` has the third highest `pred` mean of all versions on the univariate series with seed 42, through two source datasets, and it is there without training.** 0.353 against 0.267 for the default version with seed 42 and 0.323 against 0.266 with the seeds 0 and 1 (significant, not robust to sources). Of the three univariate lists only the 472 further series show it (0.330 against 0.177). The 259 YAHOO series rise from 0.215 to 0.415 and the 111 WSD series from 0.265 to 0.510. Without these two sources the difference on the other 500 series is -0.008 with seed 42 and +0.000 with the seeds 0 and 1 (not in the plan): `ananke` is higher on about two thirds of them and loses much on Exathlon (0.474 against 0.923) and OPPORTUNITY (0.439 against 0.804). Its run with zero epochs, in which every point stays where it is, has 0.332 with seed 42, and 0.397 on YAHOO and 0.515 on WSD. Training adds 0.021 with seed 42 (significant, not robust); with the seeds 0 and 1 the reading is mixed (the mean 0.007 lower, 489 of the 859 series that differ higher). As for `apjepa` (Section 7.25) and the untrained `l2wm`, the lead comes with the form of the score, the change of an embedding from one patch to the next.
6. **On the multivariate series `ananke` is behind `lewm` and not separated from the default version.** 0.316 against 0.392 for `lewm` with seed 42 (robust to sources) and 0.327 against 0.390 with the seeds 0 and 1 (significant, not robust). Against the default version (0.352) no list and no set separates it: the mean is lower and more than half of the series are higher. The 27 Exathlon series fall from 0.898 to 0.544, while the untrained network has 0.895 there; without Exathlon the difference to the default version on the other 173 series is +0.014 and +0.019 (not in the plan). Training does not help on this set: not separated with seed 42 (0.316 against 0.343), mixed with the seeds 0 and 1.
7. **`ananke` changes with the seed more than the other versions.** Its three univariate means are 0.353, 0.359 and 0.287. The drop with seed 1 is on YAHOO (0.415, 0.407 and 0.207), where its untrained network is lower too (0.397, 0.443 and 0.267). The default version has 0.267, 0.266 and 0.266, and `lewm` 0.296, 0.319 and 0.295. So `ananke` is third on the univariate series with seed 42 and seventh over the three seeds (0.333).
8. **23 of the 30 readings on the pooled sets repeat** between seed 42 and the seeds 0 and 1. None changes from ahead to behind or from helping to hurting. The seven that differ: `pireg` against the default version and against its untrained network on the multivariate set, and training for `l2wm` there, are not separated with seed 42 and significant with the other two seeds, with mean differences of at most 0.004; training for `ananke` is mixed on both sets with the seeds 0 and 1 (not separated on the multivariate and helping on the univariate set with seed 42); and the two readings of comparison (D) in finding 2.
9. **Against the larger picture** (no tests). Among the 47 versions before them and itself, with the `pred` score: `atlas` is 6th on the multivariate series, next to `lewm` (8th with seed 42, 9th over the three seeds), and 17th and 14th on the univariate ones (`lewm` 13th and 12th). `l2wm` is 12th and 11th on the multivariate and 9th and 10th on the univariate series. `ananke` is 30th and 31st on the multivariate series and 3rd and 7th on the univariate ones (first with seed 42: `apjepa` 0.373; over the three seeds: `adajepa` 0.375). `pireg` is 26th and 25th, and 31st, a few places behind the default version (about 25th and 27th). All five readings stay below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404) and below the default version with `score='window'` (0.472 and 0.459), and on the univariate series below the Gaussian on raw patches without a network (0.508). The `embed` scores of `atlas` and `l2wm` are those of `lewm` to within 0.002 (three-seed means 0.366 to 0.368 on the multivariate and 0.453 to 0.455 on the univariate series); that of `ananke`, on the logarithms of its points, is a little lower (0.352 and 0.443).
10. **Small benchmarks.** On SKAB `pireg` is ahead of the default version (0.846 against 0.825, higher on 14 of the 16 files), the one place where a reading is ahead of it; `l2wm` (0.765) and `ananke` (0.607) are behind, and the two readings of `atlas` (0.767 and 0.766) are not separated after the correction over 45 tests. On the synthetic series, which had been seen, no reading is ahead: `l2wm` is behind (0.849 against 0.941, on all 15 series), and `pireg` (0.873, lower on 11 of 15), `atlas` (0.939) and `ananke` (0.934) are not separated. The loss of `pireg` is on the series with three channels (0.149 lower) and with subsequence anomalies (0.058 lower). On NAB, with seven series, nothing is separated; `pireg` has 0.710 against 0.628 and is higher on six of the seven. Its SKAB mean is the second highest of the detector's `pred` score among the trained runs of all versions, after `apjepa` (0.867), and its NAB mean the highest (not tested). Against `lewm`, which is low on SKAB (0.726), both readings of `atlas` are ahead there, on all 16 files, and on the synthetic series by 0.006 and 0.005; `l2wm` is behind `lewm` on the synthetic series. Training is ahead of zero epochs on the synthetic series for `pireg`, both readings of `atlas` and `ananke`, and on SKAB for `l2wm` (0.765 against 0.490). The `embed` score of `ananke` is low on SKAB (0.624, where the other readings have 0.823 to 0.887).
11. **Cost.** `pireg` fits in 0.87 of the time of the default version, `atlas` in 0.68 (1.2 times `lewm`; without the relational term as `lewm`), `l2wm` in 1.07, which is twice `lewm` although it has no Transformer, because every patch starts a rollout of five steps, and `ananke` in 2.23, four times `lewm`. The largest GPU memory of a run is 0.58 GB for `pireg` and 0.45 GB for the others.

**What this means.**

* None of the four is a reason to leave the default version. `atlas` is ahead of it on both sets, on the multivariate one robustly, but that is the lead of `lewm`, from which it cannot be told. The univariate leads of `l2wm` and `ananke` are, like those of `apjepa`, `adajepa` and `strokejepa`, carried by YAHOO, and for `ananke` by WSD as well, and do not hold when the source datasets are resampled.
* For this detector WEMReg is SIGReg, as MIGReg was: the three tests for a Gaussian cannot be told apart on any list. The relational term of ATLAS, with the hidden layer of the per-patch encoder as its anchor, adds nothing that repeats.
* Moving the Gaussian test from the embeddings to the predictions costs on the univariate series, robustly to sources, and changes nothing on the multivariate ones. SKAB is the exception, where `pireg` is ahead of the default version on 14 of 16 files. SKAB has 16 files of one test rig, and `pireg` is lower on the synthetic series.
* For `l2wm` and `ananke` what the score measures matters more than what training learns. Untrained, both score a patch by how far its embedding is from that of the patches before it, and that alone has a univariate mean near the top of all versions. Training lowers it for `l2wm` and does not reliably raise it for `ananke`. Whether `l2wm` learns more with a longer budget, and whether `ananke` does with the paper's residual embedding on a pretrained encoder, was not tested.
* `ananke` is the version whose result depends most on the seed (0.287 to 0.359 on the univariate series), and it is the slowest of the four.
* The default version and the default score of the detector are unchanged, as the plan says.
* The limits: one training budget of 10 epochs, which is known to be short for `l2wm`; the constants are the papers' and were not varied, except the two that were changed before the plan after diagnostics on synthetic series, and ROC-AUC values of all four on such series had been printed, so the synthetic group is not a clean test here; all five TSB-AD lists had been used by earlier sections, although nothing about these versions was chosen on them; with the seeds 0 and 1 the correction is per family of 2 to 10 tests. Findings 7, 9 and 11, the statements about single source datasets in findings 3 to 6, the place of the untrained `l2wm` in finding 4 and the places on SKAB and NAB in finding 10 are not planned tests, and the differences with source datasets left out were computed after the results were read.

Coverage: the four versions trained, `atlas` without its relational term trained, and `l2wm` and `ananke` with zero epochs, with the seeds 42, 0 and 1 on 5 lists (1070 series), 105 runs; every run has every series; series with an error: 0; fitting and scoring took 37.8 hours in all; largest GPU memory of a run 0.6 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The zero-epoch column of `pireg` is that of `lejepa`, and that of the two readings of `atlas` is that of `lewm`: they start from those networks

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| pireg | `pred` | 0.351 / 0.347 | 0.354 / 0.353 | 0.364 / 0.346 | 0.323 / 0.304 | 0.157 / 0.146 | 0.351 / 0.347 | 0.249 / 0.235 |
| pireg | `embed` | 0.352 / 0.352 | 0.375 / 0.375 | 0.465 / 0.467 | 0.458 / 0.459 | 0.436 / 0.435 | 0.354 / 0.355 | 0.449 / 0.449 |
| pireg | `combined` | 0.352 / 0.351 | 0.369 / 0.368 | 0.461 / 0.458 | 0.448 / 0.447 | 0.405 / 0.403 | 0.354 / 0.353 | 0.430 / 0.427 |
| atlas | `pred` | 0.388 / 0.369 | 0.441 / 0.391 | 0.396 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 | 0.393 / 0.371 | 0.294 / 0.219 |
| atlas | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.464 / 0.472 | 0.434 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.449 / 0.454 |
| atlas | `combined` | 0.384 / 0.373 | 0.411 / 0.396 | 0.484 / 0.473 | 0.454 / 0.439 | 0.443 / 0.436 | 0.387 / 0.376 | 0.460 / 0.451 |
| atlas [wem] | `pred` | 0.388 / 0.369 | 0.440 / 0.391 | 0.395 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 | 0.393 / 0.371 | 0.294 / 0.219 |
| atlas [wem] | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.467 / 0.472 | 0.434 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.450 / 0.454 |
| atlas [wem] | `combined` | 0.384 / 0.373 | 0.411 / 0.396 | 0.484 / 0.473 | 0.454 / 0.439 | 0.443 / 0.436 | 0.387 / 0.376 | 0.460 / 0.451 |
| l2wm | `pred` | 0.382 / 0.384 | 0.443 / 0.427 | 0.383 / 0.359 | 0.353 / 0.359 | 0.250 / 0.302 | 0.388 / 0.388 | 0.310 / 0.328 |
| l2wm | `embed` | 0.364 / 0.366 | 0.386 / 0.388 | 0.469 / 0.472 | 0.435 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.451 / 0.454 |
| l2wm | `combined` | 0.380 / 0.391 | 0.442 / 0.407 | 0.479 / 0.487 | 0.418 / 0.448 | 0.434 / 0.444 | 0.386 / 0.393 | 0.451 / 0.462 |
| ananke | `pred` | 0.310 / 0.341 | 0.375 / 0.361 | 0.382 / 0.364 | 0.374 / 0.360 | 0.330 / 0.305 | 0.316 / 0.343 | 0.353 / 0.332 |
| ananke | `embed` | 0.351 / 0.348 | 0.377 / 0.377 | 0.471 / 0.471 | 0.447 / 0.452 | 0.438 / 0.434 | 0.354 / 0.351 | 0.452 / 0.450 |
| ananke | `combined` | 0.342 / 0.347 | 0.366 / 0.383 | 0.480 / 0.476 | 0.452 / 0.461 | 0.441 / 0.434 | 0.345 / 0.351 | 0.457 / 0.452 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 75 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 75)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `pireg` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `atlas` | A | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `atlas [wem]` | A | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `l2wm` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `ananke` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `pireg` | B | its zero-epoch control (that of `lejepa`) | not separated | not separated | training helps | training helps | training helps | 3 training helps, 2 not separated |
| `atlas` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `atlas [wem]` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `l2wm` | B | its zero-epoch control | not separated | not separated | not separated | not separated | training hurts | 4 not separated, 1 training hurts |
| `ananke` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `atlas` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `atlas [wem]` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `l2wm` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `ananke` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `atlas` | D | `atlas [wem]`, trained | not separated | not separated | ahead | not separated | not separated | 4 not separated, 1 ahead |

#### Seed 42: the 75 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 75) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | M-Eva | 180 | 0.351 / 0.351 | +0.000 [-0.005, +0.005] | 95 / 79 | 0.316 | 1.000 | not separated |
| 2 | A | `pireg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.354 / 0.363 | -0.009 [-0.030, +0.007] | 10 / 10 | 0.812 | 1.000 | not separated |
| 3 | A | `pireg` | the default version `lejepa`, trained | U-Eva | 350 | 0.364 / 0.378 | -0.015 [-0.023, -0.007] | 151 / 190 | 0.032 | 1.000 | not separated |
| 4 | A | `pireg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.323 / 0.337 | -0.013 [-0.032, -0.000] | 21 / 25 | 0.258 | 1.000 | not separated |
| 5 | A | `pireg` | the default version `lejepa`, trained | U-Rest | 472 | 0.157 / 0.177 | -0.021 [-0.027, -0.015] | 152 / 308 | <0.001 | <0.001 | behind |
| 6 | A | `atlas` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.037 [+0.025, +0.049] | 134 / 46 | <0.001 | <0.001 | ahead |
| 7 | A | `atlas` | the default version `lejepa`, trained | M-Tuning | 20 | 0.441 / 0.363 | +0.078 [+0.034, +0.128] | 17 / 3 | <0.001 | 0.045 | ahead |
| 8 | A | `atlas` | the default version `lejepa`, trained | U-Eva | 350 | 0.396 / 0.378 | +0.017 [-0.004, +0.039] | 204 / 140 | <0.001 | 0.045 | ahead |
| 9 | A | `atlas` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.066 [+0.020, +0.117] | 32 / 14 | 0.005 | 0.238 | not separated |
| 10 | A | `atlas` | the default version `lejepa`, trained | U-Rest | 472 | 0.207 / 0.177 | +0.030 [+0.013, +0.048] | 277 / 192 | <0.001 | 0.006 | ahead |
| 11 | A | `atlas [wem]` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.037 [+0.025, +0.049] | 133 / 47 | <0.001 | <0.001 | ahead |
| 12 | A | `atlas [wem]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.440 / 0.363 | +0.077 [+0.034, +0.127] | 17 / 3 | <0.001 | 0.045 | ahead |
| 13 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Eva | 350 | 0.395 / 0.378 | +0.017 [-0.005, +0.039] | 204 / 140 | <0.001 | 0.045 | ahead |
| 14 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.066 [+0.020, +0.117] | 32 / 14 | 0.005 | 0.241 | not separated |
| 15 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Rest | 472 | 0.207 / 0.177 | +0.030 [+0.013, +0.047] | 279 / 190 | <0.001 | 0.006 | ahead |
| 16 | A | `l2wm` | the default version `lejepa`, trained | M-Eva | 180 | 0.382 / 0.351 | +0.031 [+0.005, +0.056] | 109 / 71 | <0.001 | 0.018 | ahead |
| 17 | A | `l2wm` | the default version `lejepa`, trained | M-Tuning | 20 | 0.443 / 0.363 | +0.080 [+0.002, +0.160] | 13 / 7 | 0.053 | 1.000 | not separated |
| 18 | A | `l2wm` | the default version `lejepa`, trained | U-Eva | 350 | 0.383 / 0.378 | +0.005 [-0.023, +0.033] | 181 / 165 | 0.310 | 1.000 | not separated |
| 19 | A | `l2wm` | the default version `lejepa`, trained | U-Tuning | 48 | 0.353 / 0.337 | +0.017 [-0.052, +0.081] | 28 / 20 | 0.412 | 1.000 | not separated |
| 20 | A | `l2wm` | the default version `lejepa`, trained | U-Rest | 472 | 0.250 / 0.177 | +0.073 [+0.047, +0.100] | 261 / 210 | <0.001 | 0.007 | ahead |
| 21 | A | `ananke` | the default version `lejepa`, trained | M-Eva | 180 | 0.310 / 0.351 | -0.041 [-0.074, -0.011] | 101 / 79 | 0.910 | 1.000 | not separated |
| 22 | A | `ananke` | the default version `lejepa`, trained | M-Tuning | 20 | 0.375 / 0.363 | +0.012 [-0.067, +0.088] | 15 / 5 | 0.177 | 1.000 | not separated |
| 23 | A | `ananke` | the default version `lejepa`, trained | U-Eva | 350 | 0.382 / 0.378 | +0.004 [-0.029, +0.036] | 210 / 138 | 0.002 | 0.116 | not separated |
| 24 | A | `ananke` | the default version `lejepa`, trained | U-Tuning | 48 | 0.374 / 0.337 | +0.038 [-0.040, +0.116] | 31 / 16 | 0.063 | 1.000 | not separated |
| 25 | A | `ananke` | the default version `lejepa`, trained | U-Rest | 472 | 0.330 / 0.177 | +0.152 [+0.123, +0.183] | 325 / 146 | <0.001 | <0.001 | ahead |
| 26 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M-Eva | 180 | 0.351 / 0.347 | +0.004 [+0.001, +0.008] | 107 / 68 | 0.006 | 0.261 | not separated |
| 27 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M-Tuning | 20 | 0.354 / 0.353 | +0.001 [-0.020, +0.022] | 10 / 10 | 0.869 | 1.000 | not separated |
| 28 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Eva | 350 | 0.364 / 0.346 | +0.018 [+0.012, +0.025] | 248 / 84 | <0.001 | <0.001 | training helps |
| 29 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Tuning | 48 | 0.323 / 0.304 | +0.020 [+0.006, +0.040] | 33 / 11 | <0.001 | 0.035 | training helps |
| 30 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Rest | 472 | 0.157 / 0.146 | +0.010 [+0.007, +0.014] | 321 / 117 | <0.001 | <0.001 | training helps |
| 31 | B | `atlas` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.019 [+0.008, +0.032] | 114 / 65 | <0.001 | 0.043 | training helps |
| 32 | B | `atlas` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.441 / 0.391 | +0.050 [+0.004, +0.104] | 15 / 5 | 0.064 | 1.000 | not separated |
| 33 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.396 / 0.309 | +0.087 [+0.064, +0.111] | 242 / 102 | <0.001 | <0.001 | training helps |
| 34 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.402 / 0.304 | +0.099 [+0.038, +0.169] | 27 / 20 | 0.016 | 0.633 | not separated |
| 35 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.207 / 0.143 | +0.064 [+0.044, +0.084] | 295 / 169 | <0.001 | <0.001 | training helps |
| 36 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.019 [+0.008, +0.032] | 112 / 67 | 0.001 | 0.067 | not separated |
| 37 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.440 / 0.391 | +0.050 [+0.004, +0.103] | 15 / 5 | 0.070 | 1.000 | not separated |
| 38 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.395 / 0.309 | +0.086 [+0.063, +0.110] | 242 / 102 | <0.001 | <0.001 | training helps |
| 39 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.402 / 0.304 | +0.099 [+0.038, +0.169] | 27 / 20 | 0.015 | 0.631 | not separated |
| 40 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.207 / 0.143 | +0.064 [+0.044, +0.084] | 294 / 170 | <0.001 | <0.001 | training helps |
| 41 | B | `l2wm` | its zero-epoch control | M-Eva | 180 | 0.382 / 0.384 | -0.002 [-0.033, +0.029] | 102 / 78 | 0.103 | 1.000 | not separated |
| 42 | B | `l2wm` | its zero-epoch control | M-Tuning | 20 | 0.443 / 0.427 | +0.017 [-0.091, +0.112] | 12 / 8 | 0.231 | 1.000 | not separated |
| 43 | B | `l2wm` | its zero-epoch control | U-Eva | 350 | 0.383 / 0.359 | +0.024 [+0.002, +0.047] | 187 / 153 | 0.008 | 0.343 | not separated |
| 44 | B | `l2wm` | its zero-epoch control | U-Tuning | 48 | 0.353 / 0.359 | -0.005 [-0.083, +0.072] | 24 / 24 | 0.559 | 1.000 | not separated |
| 45 | B | `l2wm` | its zero-epoch control | U-Rest | 472 | 0.250 / 0.302 | -0.051 [-0.067, -0.036] | 160 / 276 | <0.001 | <0.001 | training hurts |
| 46 | B | `ananke` | its zero-epoch control | M-Eva | 180 | 0.310 / 0.341 | -0.032 [-0.061, -0.004] | 114 / 66 | 0.234 | 1.000 | not separated |
| 47 | B | `ananke` | its zero-epoch control | M-Tuning | 20 | 0.375 / 0.361 | +0.014 [-0.073, +0.104] | 15 / 5 | 0.294 | 1.000 | not separated |
| 48 | B | `ananke` | its zero-epoch control | U-Eva | 350 | 0.382 / 0.364 | +0.017 [-0.009, +0.044] | 218 / 124 | <0.001 | <0.001 | training helps |
| 49 | B | `ananke` | its zero-epoch control | U-Tuning | 48 | 0.374 / 0.360 | +0.014 [-0.038, +0.064] | 28 / 18 | 0.207 | 1.000 | not separated |
| 50 | B | `ananke` | its zero-epoch control | U-Rest | 472 | 0.330 / 0.305 | +0.024 [+0.015, +0.034] | 284 / 178 | <0.001 | <0.001 | training helps |
| 51 | C | `atlas` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.001 [-0.001, +0.004] | 98 / 79 | 0.089 | 1.000 | not separated |
| 52 | C | `atlas` | `lewm`, trained | M-Tuning | 20 | 0.441 / 0.441 | -0.000 [-0.010, +0.010] | 11 / 9 | 0.841 | 1.000 | not separated |
| 53 | C | `atlas` | `lewm`, trained | U-Eva | 350 | 0.396 / 0.394 | +0.001 [-0.004, +0.007] | 191 / 146 | 0.012 | 0.500 | not separated |
| 54 | C | `atlas` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.004 [-0.005, +0.012] | 32 / 14 | 0.028 | 1.000 | not separated |
| 55 | C | `atlas` | `lewm`, trained | U-Rest | 472 | 0.207 / 0.213 | -0.005 [-0.013, +0.001] | 206 / 239 | 0.470 | 1.000 | not separated |
| 56 | C | `atlas [wem]` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.001 [-0.001, +0.004] | 98 / 79 | 0.163 | 1.000 | not separated |
| 57 | C | `atlas [wem]` | `lewm`, trained | M-Tuning | 20 | 0.440 / 0.441 | -0.001 [-0.010, +0.009] | 11 / 9 | 0.927 | 1.000 | not separated |
| 58 | C | `atlas [wem]` | `lewm`, trained | U-Eva | 350 | 0.395 / 0.394 | +0.001 [-0.004, +0.006] | 192 / 144 | 0.012 | 0.523 | not separated |
| 59 | C | `atlas [wem]` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.004 [-0.005, +0.012] | 32 / 14 | 0.029 | 1.000 | not separated |
| 60 | C | `atlas [wem]` | `lewm`, trained | U-Rest | 472 | 0.207 / 0.213 | -0.006 [-0.013, +0.001] | 207 / 239 | 0.258 | 1.000 | not separated |
| 61 | C | `l2wm` | `lewm`, trained | M-Eva | 180 | 0.382 / 0.386 | -0.005 [-0.028, +0.018] | 84 / 96 | 0.846 | 1.000 | not separated |
| 62 | C | `l2wm` | `lewm`, trained | M-Tuning | 20 | 0.443 / 0.441 | +0.002 [-0.060, +0.063] | 7 / 13 | 0.812 | 1.000 | not separated |
| 63 | C | `l2wm` | `lewm`, trained | U-Eva | 350 | 0.383 / 0.394 | -0.011 [-0.034, +0.011] | 162 / 184 | 0.163 | 1.000 | not separated |
| 64 | C | `l2wm` | `lewm`, trained | U-Tuning | 48 | 0.353 / 0.398 | -0.045 [-0.097, -0.001] | 19 / 29 | 0.114 | 1.000 | not separated |
| 65 | C | `l2wm` | `lewm`, trained | U-Rest | 472 | 0.250 / 0.213 | +0.038 [+0.013, +0.064] | 223 / 242 | 0.415 | 1.000 | not separated |
| 66 | C | `ananke` | `lewm`, trained | M-Eva | 180 | 0.310 / 0.386 | -0.077 [-0.107, -0.050] | 64 / 116 | <0.001 | <0.001 | behind |
| 67 | C | `ananke` | `lewm`, trained | M-Tuning | 20 | 0.375 / 0.441 | -0.066 [-0.128, -0.015] | 6 / 14 | 0.040 | 1.000 | not separated |
| 68 | C | `ananke` | `lewm`, trained | U-Eva | 350 | 0.382 / 0.394 | -0.013 [-0.039, +0.014] | 169 / 179 | 0.815 | 1.000 | not separated |
| 69 | C | `ananke` | `lewm`, trained | U-Tuning | 48 | 0.374 / 0.398 | -0.024 [-0.085, +0.032] | 20 / 28 | 0.373 | 1.000 | not separated |
| 70 | C | `ananke` | `lewm`, trained | U-Rest | 472 | 0.330 / 0.213 | +0.117 [+0.091, +0.144] | 293 / 176 | <0.001 | <0.001 | ahead |
| 71 | D | `atlas` | `atlas [wem]`, trained | M-Eva | 180 | 0.388 / 0.388 | +0.000 [-0.000, +0.000] | 94 / 77 | 0.033 | 1.000 | not separated |
| 72 | D | `atlas` | `atlas [wem]`, trained | M-Tuning | 20 | 0.441 / 0.440 | +0.001 [+0.000, +0.001] | 13 / 7 | 0.083 | 1.000 | not separated |
| 73 | D | `atlas` | `atlas [wem]`, trained | U-Eva | 350 | 0.396 / 0.395 | +0.000 [+0.000, +0.001] | 184 / 124 | <0.001 | 0.043 | ahead |
| 74 | D | `atlas` | `atlas [wem]`, trained | U-Tuning | 48 | 0.402 / 0.402 | -0.000 [-0.001, +0.000] | 20 / 18 | 0.902 | 1.000 | not separated |
| 75 | D | `atlas` | `atlas [wem]`, trained | U-Rest | 472 | 0.207 / 0.207 | +0.000 [-0.000, +0.001] | 204 / 189 | 0.546 | 1.000 | not separated |

#### Seed 42: the 30 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 30; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 75, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 30) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | M (200) | 200 | 0.351 / 0.352 | -0.001 [-0.005, +0.004] | 105 / 89 | 0.378 | 1.000 | not separated | [-0.009, +0.005] | no |
| 2 | A | `pireg` | the default version `lejepa`, trained | U (870) | 870 | 0.249 / 0.267 | -0.018 [-0.023, -0.013] | 324 / 523 | <0.001 | <0.001 | behind | [-0.048, -0.001] | yes |
| 3 | A | `atlas` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.053] | 151 / 49 | <0.001 | <0.001 | ahead | [+0.010, +0.073] | yes |
| 4 | A | `atlas` | the default version `lejepa`, trained | U (870) | 870 | 0.294 / 0.267 | +0.027 [+0.014, +0.040] | 513 / 346 | <0.001 | <0.001 | ahead | [-0.025, +0.084] | no |
| 5 | A | `atlas [wem]` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.053] | 150 / 50 | <0.001 | <0.001 | ahead | [+0.010, +0.074] | yes |
| 6 | A | `atlas [wem]` | the default version `lejepa`, trained | U (870) | 870 | 0.294 / 0.267 | +0.027 [+0.014, +0.040] | 515 / 344 | <0.001 | <0.001 | ahead | [-0.024, +0.084] | no |
| 7 | A | `l2wm` | the default version `lejepa`, trained | M (200) | 200 | 0.388 / 0.352 | +0.036 [+0.011, +0.060] | 122 / 78 | <0.001 | <0.001 | ahead | [-0.021, +0.085] | no |
| 8 | A | `l2wm` | the default version `lejepa`, trained | U (870) | 870 | 0.310 / 0.267 | +0.043 [+0.024, +0.061] | 470 / 395 | <0.001 | 0.003 | ahead | [-0.042, +0.096] | no |
| 9 | A | `ananke` | the default version `lejepa`, trained | M (200) | 200 | 0.316 / 0.352 | -0.036 [-0.066, -0.008] | 116 / 84 | 0.597 | 1.000 | not separated | [-0.148, +0.053] | no |
| 10 | A | `ananke` | the default version `lejepa`, trained | U (870) | 870 | 0.353 / 0.267 | +0.086 [+0.065, +0.108] | 566 / 300 | <0.001 | <0.001 | ahead | [-0.059, +0.165] | no |
| 11 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | 200 | 0.351 / 0.347 | +0.004 [+0.000, +0.008] | 117 / 78 | 0.007 | 0.085 | not separated | [-0.004, +0.012] | no |
| 12 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | 870 | 0.249 / 0.235 | +0.014 [+0.011, +0.017] | 602 / 212 | <0.001 | <0.001 | training helps | [+0.006, +0.031] | yes |
| 13 | B | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.011, +0.035] | 129 / 70 | <0.001 | 0.003 | training helps | [-0.005, +0.061] | no |
| 14 | B | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.294 / 0.219 | +0.075 [+0.060, +0.090] | 564 / 291 | <0.001 | <0.001 | training helps | [+0.003, +0.204] | yes |
| 15 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.010, +0.035] | 127 / 72 | <0.001 | 0.004 | training helps | [-0.005, +0.061] | no |
| 16 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.294 / 0.219 | +0.075 [+0.060, +0.089] | 563 / 292 | <0.001 | <0.001 | training helps | [+0.003, +0.203] | yes |
| 17 | B | `l2wm` | its zero-epoch control | M (200) | 200 | 0.388 / 0.388 | +0.000 [-0.030, +0.030] | 114 / 86 | 0.044 | 0.437 | not separated | [-0.076, +0.065] | no |
| 18 | B | `l2wm` | its zero-epoch control | U (870) | 870 | 0.310 / 0.328 | -0.018 [-0.032, -0.005] | 371 / 453 | <0.001 | 0.012 | training hurts | [-0.093, +0.061] | no |
| 19 | B | `ananke` | its zero-epoch control | M (200) | 200 | 0.316 / 0.343 | -0.027 [-0.056, -0.001] | 129 / 71 | 0.139 | 0.833 | not separated | [-0.139, +0.061] | no |
| 20 | B | `ananke` | its zero-epoch control | U (870) | 870 | 0.353 / 0.332 | +0.021 [+0.009, +0.033] | 530 / 320 | <0.001 | <0.001 | training helps | [-0.034, +0.059] | no |
| 21 | C | `atlas` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.001, +0.003] | 109 / 88 | 0.098 | 0.780 | not separated | [-0.003, +0.005] | no |
| 22 | C | `atlas` | `lewm`, trained | U (870) | 870 | 0.294 / 0.296 | -0.002 [-0.007, +0.002] | 429 / 399 | 0.062 | 0.556 | not separated | [-0.010, +0.010] | no |
| 23 | C | `atlas [wem]` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.001, +0.003] | 109 / 88 | 0.170 | 0.848 | not separated | [-0.003, +0.005] | no |
| 24 | C | `atlas [wem]` | `lewm`, trained | U (870) | 870 | 0.294 / 0.296 | -0.002 [-0.007, +0.002] | 431 / 397 | 0.118 | 0.828 | not separated | [-0.010, +0.010] | no |
| 25 | C | `l2wm` | `lewm`, trained | M (200) | 200 | 0.388 / 0.392 | -0.004 [-0.026, +0.017] | 91 / 109 | 0.894 | 1.000 | not separated | [-0.049, +0.042] | no |
| 26 | C | `l2wm` | `lewm`, trained | U (870) | 870 | 0.310 / 0.296 | +0.014 [-0.003, +0.030] | 404 / 455 | 0.546 | 1.000 | not separated | [-0.063, +0.083] | no |
| 27 | C | `ananke` | `lewm`, trained | M (200) | 200 | 0.316 / 0.392 | -0.076 [-0.103, -0.051] | 70 / 130 | <0.001 | <0.001 | behind | [-0.170, -0.005] | yes |
| 28 | C | `ananke` | `lewm`, trained | U (870) | 870 | 0.353 / 0.296 | +0.057 [+0.039, +0.076] | 482 / 383 | <0.001 | <0.001 | ahead | [-0.067, +0.142] | no |
| 29 | D | `atlas` | `atlas [wem]`, trained | M (200) | 200 | 0.393 / 0.393 | +0.000 [-0.000, +0.000] | 107 / 84 | 0.011 | 0.126 | not separated | [-0.000, +0.000] | no |
| 30 | D | `atlas` | `atlas [wem]`, trained | U (870) | 870 | 0.294 / 0.294 | +0.000 [-0.000, +0.001] | 408 / 331 | 0.003 | 0.045 | ahead | [-0.000, +0.001] | no |

#### The seeds 0 and 1: the 30 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `pireg` | the default version `lejepa`, trained | M (200) | 200 | 0.353 / 0.352 | +0.000 [-0.005, +0.005] | 126 / 71 | 0.003 | 0.005 | ahead | [-0.008, +0.006] | no |
| 2 | A2 | `pireg` | the default version `lejepa`, trained | U (870) | 870 | 0.250 / 0.266 | -0.016 [-0.021, -0.012] | 343 / 504 | <0.001 | <0.001 | behind | [-0.041, -0.002] | yes |
| 3 | A2 | `atlas` | the default version `lejepa`, trained | M (200) | 200 | 0.391 / 0.352 | +0.039 [+0.027, +0.051] | 142 / 58 | <0.001 | <0.001 | ahead | [+0.008, +0.071] | yes |
| 4 | A2 | `atlas` | the default version `lejepa`, trained | U (870) | 870 | 0.304 / 0.266 | +0.038 [+0.028, +0.049] | 556 / 308 | <0.001 | <0.001 | ahead | [-0.003, +0.097] | no |
| 5 | A2 | `atlas [wem]` | the default version `lejepa`, trained | M (200) | 200 | 0.392 / 0.352 | +0.040 [+0.028, +0.052] | 142 / 58 | <0.001 | <0.001 | ahead | [+0.008, +0.074] | yes |
| 6 | A2 | `atlas [wem]` | the default version `lejepa`, trained | U (870) | 870 | 0.304 / 0.266 | +0.038 [+0.028, +0.048] | 555 / 308 | <0.001 | <0.001 | ahead | [-0.003, +0.096] | no |
| 7 | A2 | `l2wm` | the default version `lejepa`, trained | M (200) | 200 | 0.389 / 0.352 | +0.036 [+0.010, +0.061] | 127 / 73 | <0.001 | <0.001 | ahead | [-0.028, +0.091] | no |
| 8 | A2 | `l2wm` | the default version `lejepa`, trained | U (870) | 870 | 0.319 / 0.266 | +0.053 [+0.035, +0.070] | 509 / 359 | <0.001 | <0.001 | ahead | [-0.030, +0.108] | no |
| 9 | A2 | `ananke` | the default version `lejepa`, trained | M (200) | 200 | 0.327 / 0.352 | -0.025 [-0.057, +0.004] | 121 / 79 | 0.075 | 0.075 | not separated | [-0.131, +0.060] | no |
| 10 | A2 | `ananke` | the default version `lejepa`, trained | U (870) | 870 | 0.323 / 0.266 | +0.057 [+0.039, +0.075] | 569 / 296 | <0.001 | <0.001 | ahead | [-0.049, +0.120] | no |
| 11 | B2 | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | 200 | 0.353 / 0.348 | +0.004 [+0.000, +0.009] | 125 / 72 | 0.001 | 0.006 | training helps | [-0.004, +0.013] | no |
| 12 | B2 | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | 870 | 0.250 / 0.238 | +0.012 [+0.010, +0.015] | 610 / 222 | <0.001 | <0.001 | training helps | [+0.004, +0.027] | yes |
| 13 | B2 | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.391 / 0.361 | +0.030 [+0.019, +0.042] | 142 / 56 | <0.001 | <0.001 | training helps | [+0.005, +0.065] | yes |
| 14 | B2 | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.304 / 0.238 | +0.067 [+0.055, +0.079] | 594 / 267 | <0.001 | <0.001 | training helps | [+0.016, +0.151] | yes |
| 15 | B2 | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.392 / 0.361 | +0.031 [+0.020, +0.044] | 140 / 58 | <0.001 | <0.001 | training helps | [+0.006, +0.067] | yes |
| 16 | B2 | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.304 / 0.238 | +0.067 [+0.055, +0.079] | 593 / 268 | <0.001 | <0.001 | training helps | [+0.016, +0.151] | yes |
| 17 | B2 | `l2wm` | its zero-epoch control | M (200) | 200 | 0.389 / 0.387 | +0.001 [-0.029, +0.031] | 114 / 86 | 0.022 | 0.033 | training helps | [-0.079, +0.075] | no |
| 18 | B2 | `l2wm` | its zero-epoch control | U (870) | 870 | 0.319 / 0.354 | -0.035 [-0.051, -0.020] | 386 / 463 | <0.001 | <0.001 | training hurts | [-0.121, +0.068] | no |
| 19 | B2 | `ananke` | its zero-epoch control | M (200) | 200 | 0.327 / 0.339 | -0.012 [-0.042, +0.015] | 127 / 73 | 0.011 | 0.033 | mixed | [-0.115, +0.069] | no |
| 20 | B2 | `ananke` | its zero-epoch control | U (870) | 870 | 0.323 / 0.330 | -0.007 [-0.020, +0.006] | 489 / 370 | 0.015 | 0.033 | mixed | [-0.066, +0.058] | no |
| 21 | C2 | `atlas` | `lewm`, trained | M (200) | 200 | 0.391 / 0.390 | +0.001 [-0.001, +0.004] | 116 / 82 | 0.128 | 0.770 | not separated | [-0.004, +0.007] | no |
| 22 | C2 | `atlas` | `lewm`, trained | U (870) | 870 | 0.304 / 0.307 | -0.003 [-0.005, -0.001] | 408 / 433 | 0.373 | 1.000 | not separated | [-0.008, +0.004] | no |
| 23 | C2 | `atlas [wem]` | `lewm`, trained | M (200) | 200 | 0.392 / 0.390 | +0.003 [-0.001, +0.007] | 117 / 81 | 0.135 | 0.770 | not separated | [-0.003, +0.009] | no |
| 24 | C2 | `atlas [wem]` | `lewm`, trained | U (870) | 870 | 0.304 / 0.307 | -0.003 [-0.005, -0.001] | 409 / 431 | 0.442 | 1.000 | not separated | [-0.009, +0.004] | no |
| 25 | C2 | `l2wm` | `lewm`, trained | M (200) | 200 | 0.389 / 0.390 | -0.001 [-0.024, +0.021] | 100 / 100 | 0.535 | 1.000 | not separated | [-0.055, +0.051] | no |
| 26 | C2 | `l2wm` | `lewm`, trained | U (870) | 870 | 0.319 / 0.307 | +0.012 [-0.005, +0.029] | 405 / 460 | 0.450 | 1.000 | not separated | [-0.085, +0.092] | no |
| 27 | C2 | `ananke` | `lewm`, trained | M (200) | 200 | 0.327 / 0.390 | -0.063 [-0.092, -0.036] | 84 / 116 | 0.003 | 0.025 | behind | [-0.152, +0.003] | no |
| 28 | C2 | `ananke` | `lewm`, trained | U (870) | 870 | 0.323 / 0.307 | +0.016 [+0.002, +0.030] | 455 / 408 | 0.005 | 0.032 | ahead | [-0.076, +0.064] | no |
| 29 | D2 | `atlas` | `atlas [wem]`, trained | M (200) | 200 | 0.391 / 0.392 | -0.001 [-0.005, +0.000] | 120 / 76 | 0.003 | 0.006 | mixed | [-0.007, +0.000] | no |
| 30 | D2 | `atlas` | `atlas [wem]`, trained | U (870) | 870 | 0.304 / 0.304 | +0.000 [-0.000, +0.000] | 384 / 367 | 0.795 | 0.795 | not separated | [-0.000, +0.000] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (23 of 30 repeated)

| comparison | version | against | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|---|
| A | `pireg` | the default version `lejepa`, trained | M (200) | not separated | ahead | no |
| A | `pireg` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| A | `atlas` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `atlas` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `atlas [wem]` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `atlas [wem]` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `l2wm` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `l2wm` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `ananke` | the default version `lejepa`, trained | M (200) | not separated | not separated | yes |
| A | `ananke` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| B | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | not separated | training helps | no |
| B | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | training helps | training helps | yes |
| B | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `l2wm` | its zero-epoch control | M (200) | not separated | training helps | no |
| B | `l2wm` | its zero-epoch control | U (870) | training hurts | training hurts | yes |
| B | `ananke` | its zero-epoch control | M (200) | not separated | mixed | no |
| B | `ananke` | its zero-epoch control | U (870) | training helps | mixed | no |
| C | `atlas` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `atlas` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `atlas [wem]` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `atlas [wem]` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `l2wm` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `l2wm` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `ananke` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `ananke` | `lewm`, trained | U (870) | ahead | ahead | yes |
| D | `atlas` | `atlas [wem]`, trained | M (200) | not separated | mixed | no |
| D | `atlas` | `atlas [wem]`, trained | U (870) | ahead | not separated | no |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| pireg | trained | 0.351 | 0.353 | 0.352 | 0.352 | 0.249 | 0.249 | 0.251 | 0.250 |
| pireg | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| atlas | trained | 0.393 | 0.391 | 0.392 | 0.392 | 0.294 | 0.317 | 0.291 | 0.301 |
| atlas | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| atlas [wem] | trained | 0.393 | 0.390 | 0.395 | 0.393 | 0.294 | 0.317 | 0.291 | 0.301 |
| atlas [wem] | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| l2wm | trained | 0.388 | 0.389 | 0.389 | 0.388 | 0.310 | 0.323 | 0.315 | 0.316 |
| l2wm | zero epochs | 0.388 | 0.384 | 0.390 | 0.387 | 0.328 | 0.359 | 0.350 | 0.346 |
| ananke | trained | 0.316 | 0.331 | 0.323 | 0.323 | 0.353 | 0.359 | 0.287 | 0.333 |
| ananke | zero epochs | 0.343 | 0.338 | 0.340 | 0.340 | 0.332 | 0.351 | 0.309 | 0.331 |

#### Not tested: place of each reading among the 47 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `pireg` | seed 42 | 0.351, 26 of 48 (first: straight 0.429; `lejepa` 24., `lewm` 7.) | 0.249, 31 of 48 (first: apjepa 0.373; `lejepa` 26., `lewm` 13.) |
| `atlas` | seed 42 | 0.393, 6 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 8.) | 0.294, 17 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 13.) |
| `atlas [wem]` | seed 42 | 0.393, 6 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 8.) | 0.294, 17 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 13.) |
| `l2wm` | seed 42 | 0.388, 12 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 7.) | 0.310, 9 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 14.) |
| `ananke` | seed 42 | 0.316, 30 of 48 (first: straight 0.429; `lejepa` 24., `lewm` 7.) | 0.353, 3 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 14.) |
| `pireg` | mean of the seeds 42, 0 and 1 | 0.352, 25 of 48 (first: straight 0.426; `lejepa` 24., `lewm` 8.) | 0.250, 31 of 48 (first: adajepa 0.375; `lejepa` 27., `lewm` 12.) |
| `atlas` | mean of the seeds 42, 0 and 1 | 0.392, 6 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 9.) | 0.301, 14 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 12.) |
| `atlas [wem]` | mean of the seeds 42, 0 and 1 | 0.393, 5 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 9.) | 0.301, 14 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 12.) |
| `l2wm` | mean of the seeds 42, 0 and 1 | 0.388, 11 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 8.) | 0.316, 10 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 13.) |
| `ananke` | mean of the seeds 42, 0 and 1 | 0.323, 31 of 48 (first: straight 0.426; `lejepa` 24., `lewm` 8.) | 0.333, 7 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 13.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `pireg` | 1070 | 1.62 | 5.4 | 0.70 | 0.58 | 0.87 |
| `atlas` | 1070 | 1.28 | 4.3 | 0.30 | 0.45 | 0.68 |
| `atlas [wem]` | 1070 | 1.05 | 3.5 | 0.29 | 0.45 | 0.56 |
| `l2wm` | 1070 | 2.01 | 6.8 | 0.30 | 0.45 | 1.07 |
| `ananke` | 1070 | 4.17 | 14.0 | 0.33 | 0.45 | 2.23 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | pireg | atlas | atlas [wem] | l2wm | ananke | highest |
|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.174 | 0.277 | 0.276 | 0.279 | 0.289 | ananke |
| Exathlon | 27 | 0.898 | 0.901 | 0.898 | 0.901 | 0.901 | 0.891 | 0.544 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.289 | 0.378 | 0.378 | 0.350 | 0.346 | atlas |
| GHL | 25 | 0.015 | 0.014 | 0.013 | 0.015 | 0.015 | 0.132 | 0.016 | l2wm |
| SMD | 22 | 0.434 | 0.436 | 0.436 | 0.428 | 0.427 | 0.319 | 0.359 | lewm |
| MSL | 16 | 0.399 | 0.438 | 0.398 | 0.441 | 0.440 | 0.387 | 0.261 | atlas |
| MITDB | 13 | 0.074 | 0.121 | 0.085 | 0.115 | 0.115 | 0.124 | 0.099 | l2wm |
| TAO | 13 | 0.841 | 0.870 | 0.840 | 0.870 | 0.870 | 0.870 | 0.859 | l2wm |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.127 | 0.124 | 0.127 | 0.153 | 0.104 | l2wm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.087 | 0.172 | 0.171 | 0.125 | 0.143 | atlas |
| LTDB | 5 | 0.295 | 0.409 | 0.296 | 0.422 | 0.421 | 0.442 | 0.440 | l2wm |
| SWaT | 2 | 0.357 | 0.338 | 0.354 | 0.345 | 0.345 | 0.348 | 0.226 | lejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.122 | 0.093 | 0.093 | 0.077 | 0.083 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.151 | 0.242 | 0.243 | 0.232 | 0.253 | ananke |
| Genesis | 1 | 0.030 | 0.211 | 0.013 | 0.278 | 0.294 | 0.342 | 0.215 | l2wm |
| GECCO | 1 | 0.039 | 0.035 | 0.034 | 0.036 | 0.036 | 0.036 | 0.026 | lejepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.432 | 0.363 | 0.365 | 0.420 | 0.380 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.351 | 0.393 | 0.393 | 0.388 | 0.316 | atlas |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | pireg | atlas | atlas [wem] | l2wm | ananke | highest |
|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.205 | 0.202 | 0.201 | 0.337 | 0.415 | ananke |
| UCR | 228 | 0.036 | 0.089 | 0.037 | 0.078 | 0.078 | 0.065 | 0.087 | lewm |
| WSD | 111 | 0.265 | 0.383 | 0.178 | 0.398 | 0.399 | 0.283 | 0.510 | ananke |
| SMD | 38 | 0.506 | 0.689 | 0.455 | 0.701 | 0.701 | 0.731 | 0.595 | l2wm |
| Exathlon | 32 | 0.923 | 0.787 | 0.922 | 0.755 | 0.754 | 0.778 | 0.474 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.804 | 0.556 | 0.553 | 0.454 | 0.439 | pireg |
| NAB | 28 | 0.276 | 0.289 | 0.275 | 0.291 | 0.291 | 0.337 | 0.294 | l2wm |
| Stock | 20 | 0.719 | 0.694 | 0.717 | 0.695 | 0.695 | 0.685 | 0.671 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.164 | 0.305 | 0.306 | 0.325 | 0.324 | l2wm |
| SMAP | 19 | 0.448 | 0.488 | 0.440 | 0.492 | 0.491 | 0.337 | 0.386 | atlas |
| IOPS | 17 | 0.375 | 0.328 | 0.273 | 0.394 | 0.393 | 0.323 | 0.392 | atlas |
| TODS | 15 | 0.487 | 0.488 | 0.485 | 0.491 | 0.491 | 0.462 | 0.619 | ananke |
| NEK | 9 | 0.947 | 0.932 | 0.946 | 0.932 | 0.932 | 0.853 | 0.902 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.334 | 0.410 | 0.410 | 0.456 | 0.394 | l2wm |
| MGAB | 9 | 0.008 | 0.182 | 0.011 | 0.175 | 0.177 | 0.009 | 0.058 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.330 | 0.428 | 0.425 | 0.451 | 0.429 | l2wm |
| MITDB | 8 | 0.101 | 0.168 | 0.107 | 0.155 | 0.156 | 0.175 | 0.156 | l2wm |
| SED | 3 | 0.048 | 0.067 | 0.051 | 0.064 | 0.064 | 0.046 | 0.055 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.911 | 0.889 | 0.889 | 0.880 | 0.855 | lejepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.342 | 0.338 | 0.335 | 0.409 | 0.317 | l2wm |
| SWaT | 1 | 0.428 | 0.413 | 0.406 | 0.334 | 0.334 | 0.340 | 0.475 | ananke |
| Daphnet | 1 | 0.462 | 0.424 | 0.467 | 0.432 | 0.432 | 0.468 | 0.477 | ananke |
| Power | 1 | 0.074 | 0.077 | 0.087 | 0.089 | 0.089 | 0.093 | 0.120 | ananke |
| all | 870 | 0.267 | 0.296 | 0.249 | 0.294 | 0.294 | 0.310 | 0.353 | ananke |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| pireg | 0.873 / 0.798 | 0.930 / 0.932 | 0.904 / 0.877 | 0.846 / 0.831 | 0.823 / 0.828 | 0.831 / 0.829 | 0.710 / 0.671 | 0.633 / 0.619 | 0.668 / 0.658 |
| atlas | 0.939 / 0.799 | 0.940 / 0.943 | 0.950 / 0.888 | 0.767 / 0.810 | 0.885 / 0.873 | 0.842 / 0.868 | 0.594 / 0.661 | 0.641 / 0.642 | 0.647 / 0.662 |
| atlas [wem] | 0.939 / 0.799 | 0.940 / 0.943 | 0.950 / 0.888 | 0.766 / 0.810 | 0.887 / 0.873 | 0.844 / 0.868 | 0.594 / 0.661 | 0.641 / 0.642 | 0.647 / 0.662 |
| l2wm | 0.849 / 0.795 | 0.941 / 0.943 | 0.897 / 0.884 | 0.765 / 0.490 | 0.873 / 0.873 | 0.765 / 0.867 | 0.593 / 0.577 | 0.642 / 0.642 | 0.648 / 0.636 |
| ananke | 0.934 / 0.872 | 0.932 / 0.939 | 0.939 / 0.918 | 0.607 / 0.591 | 0.624 / 0.569 | 0.608 / 0.594 | 0.602 / 0.556 | 0.640 / 0.644 | 0.636 / 0.618 |

#### Small benchmarks: the readings of the 45 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 45)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `pireg` | A | the default version `lejepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `atlas` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `atlas [wem]` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `l2wm` | A | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `ananke` | A | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `pireg` | B | its zero-epoch control (that of `lejepa`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas [wem]` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `l2wm` | B | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `ananke` | B | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `atlas [wem]` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `l2wm` | C | `lewm`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `ananke` | C | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `atlas` | D | `atlas [wem]`, trained | ahead | not separated | not separated | 2 not separated, 1 ahead |

#### Small benchmarks: the 45 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 45) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | synthetic | 15 | 0.873 / 0.941 | -0.069 [-0.104, -0.035] | 4 / 11 | 0.005 | 0.161 | not separated |
| 2 | A | `pireg` | the default version `lejepa`, trained | SKAB | 16 | 0.846 / 0.825 | +0.021 [+0.011, +0.033] | 14 / 2 | <0.001 | 0.009 | ahead |
| 3 | A | `pireg` | the default version `lejepa`, trained | NAB | 7 | 0.710 / 0.628 | +0.081 [+0.031, +0.140] | 6 / 1 | 0.047 | 1.000 | not separated |
| 4 | A | `atlas` | the default version `lejepa`, trained | synthetic | 15 | 0.939 / 0.941 | -0.002 [-0.015, +0.009] | 8 / 7 | 0.978 | 1.000 | not separated |
| 5 | A | `atlas` | the default version `lejepa`, trained | SKAB | 16 | 0.767 / 0.825 | -0.058 [-0.092, -0.024] | 5 / 11 | 0.016 | 0.419 | not separated |
| 6 | A | `atlas` | the default version `lejepa`, trained | NAB | 7 | 0.594 / 0.628 | -0.034 [-0.107, +0.041] | 3 / 4 | 0.469 | 1.000 | not separated |
| 7 | A | `atlas [wem]` | the default version `lejepa`, trained | synthetic | 15 | 0.939 / 0.941 | -0.003 [-0.015, +0.009] | 8 / 7 | 0.978 | 1.000 | not separated |
| 8 | A | `atlas [wem]` | the default version `lejepa`, trained | SKAB | 16 | 0.766 / 0.825 | -0.059 [-0.093, -0.024] | 5 / 11 | 0.016 | 0.419 | not separated |
| 9 | A | `atlas [wem]` | the default version `lejepa`, trained | NAB | 7 | 0.594 / 0.628 | -0.035 [-0.107, +0.041] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | A | `l2wm` | the default version `lejepa`, trained | synthetic | 15 | 0.849 / 0.941 | -0.092 [-0.136, -0.053] | 0 / 15 | <0.001 | 0.003 | behind |
| 11 | A | `l2wm` | the default version `lejepa`, trained | SKAB | 16 | 0.765 / 0.825 | -0.059 [-0.083, -0.040] | 1 / 15 | <0.001 | 0.003 | behind |
| 12 | A | `l2wm` | the default version `lejepa`, trained | NAB | 7 | 0.593 / 0.628 | -0.035 [-0.100, +0.039] | 2 / 5 | 0.469 | 1.000 | not separated |
| 13 | A | `ananke` | the default version `lejepa`, trained | synthetic | 15 | 0.934 / 0.941 | -0.008 [-0.020, +0.004] | 5 / 10 | 0.188 | 1.000 | not separated |
| 14 | A | `ananke` | the default version `lejepa`, trained | SKAB | 16 | 0.607 / 0.825 | -0.218 [-0.274, -0.163] | 1 / 15 | <0.001 | 0.003 | behind |
| 15 | A | `ananke` | the default version `lejepa`, trained | NAB | 7 | 0.602 / 0.628 | -0.027 [-0.094, +0.043] | 2 / 5 | 0.688 | 1.000 | not separated |
| 16 | B | `pireg` | its zero-epoch control (that of `lejepa`) | synthetic | 15 | 0.873 / 0.798 | +0.075 [+0.042, +0.111] | 15 / 0 | <0.001 | 0.003 | training helps |
| 17 | B | `pireg` | its zero-epoch control (that of `lejepa`) | SKAB | 16 | 0.846 / 0.831 | +0.015 [+0.006, +0.025] | 12 / 4 | 0.008 | 0.221 | not separated |
| 18 | B | `pireg` | its zero-epoch control (that of `lejepa`) | NAB | 7 | 0.710 / 0.671 | +0.039 [-0.013, +0.091] | 5 / 2 | 0.297 | 1.000 | not separated |
| 19 | B | `atlas` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.939 / 0.799 | +0.140 [+0.088, +0.195] | 15 / 0 | <0.001 | 0.003 | training helps |
| 20 | B | `atlas` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.767 / 0.810 | -0.043 [-0.098, +0.015] | 6 / 10 | 0.175 | 1.000 | not separated |
| 21 | B | `atlas` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.594 / 0.661 | -0.067 [-0.172, +0.041] | 3 / 4 | 0.375 | 1.000 | not separated |
| 22 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.939 / 0.799 | +0.140 [+0.088, +0.195] | 15 / 0 | <0.001 | 0.003 | training helps |
| 23 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.766 / 0.810 | -0.044 [-0.100, +0.014] | 6 / 10 | 0.175 | 1.000 | not separated |
| 24 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.594 / 0.661 | -0.067 [-0.172, +0.041] | 3 / 4 | 0.375 | 1.000 | not separated |
| 25 | B | `l2wm` | its zero-epoch control | synthetic | 15 | 0.849 / 0.795 | +0.054 [+0.020, +0.094] | 12 / 3 | 0.008 | 0.234 | not separated |
| 26 | B | `l2wm` | its zero-epoch control | SKAB | 16 | 0.765 / 0.490 | +0.275 [+0.228, +0.324] | 16 / 0 | <0.001 | 0.001 | training helps |
| 27 | B | `l2wm` | its zero-epoch control | NAB | 7 | 0.593 / 0.577 | +0.016 [-0.054, +0.096] | 3 / 4 | 1.000 | 1.000 | not separated |
| 28 | B | `ananke` | its zero-epoch control | synthetic | 15 | 0.934 / 0.872 | +0.061 [+0.043, +0.081] | 14 / 1 | <0.001 | 0.004 | training helps |
| 29 | B | `ananke` | its zero-epoch control | SKAB | 16 | 0.607 / 0.591 | +0.016 [-0.050, +0.081] | 7 / 9 | 0.744 | 1.000 | not separated |
| 30 | B | `ananke` | its zero-epoch control | NAB | 7 | 0.602 / 0.556 | +0.045 [-0.026, +0.112] | 4 / 3 | 0.375 | 1.000 | not separated |
| 31 | C | `atlas` | `lewm`, trained | synthetic | 15 | 0.939 / 0.933 | +0.006 [+0.004, +0.008] | 14 / 1 | <0.001 | 0.004 | ahead |
| 32 | C | `atlas` | `lewm`, trained | SKAB | 16 | 0.767 / 0.726 | +0.041 [+0.027, +0.056] | 16 / 0 | <0.001 | 0.001 | ahead |
| 33 | C | `atlas` | `lewm`, trained | NAB | 7 | 0.594 / 0.622 | -0.028 [-0.078, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 34 | C | `atlas [wem]` | `lewm`, trained | synthetic | 15 | 0.939 / 0.933 | +0.005 [+0.003, +0.007] | 14 / 1 | <0.001 | 0.006 | ahead |
| 35 | C | `atlas [wem]` | `lewm`, trained | SKAB | 16 | 0.766 / 0.726 | +0.040 [+0.026, +0.055] | 16 / 0 | <0.001 | 0.001 | ahead |
| 36 | C | `atlas [wem]` | `lewm`, trained | NAB | 7 | 0.594 / 0.622 | -0.029 [-0.079, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 37 | C | `l2wm` | `lewm`, trained | synthetic | 15 | 0.849 / 0.933 | -0.084 [-0.132, -0.041] | 0 / 15 | <0.001 | 0.003 | behind |
| 38 | C | `l2wm` | `lewm`, trained | SKAB | 16 | 0.765 / 0.726 | +0.039 [-0.014, +0.092] | 10 / 6 | 0.231 | 1.000 | not separated |
| 39 | C | `l2wm` | `lewm`, trained | NAB | 7 | 0.593 / 0.622 | -0.029 [-0.094, +0.038] | 2 / 5 | 0.375 | 1.000 | not separated |
| 40 | C | `ananke` | `lewm`, trained | synthetic | 15 | 0.934 / 0.933 | +0.000 [-0.008, +0.010] | 7 / 8 | 0.978 | 1.000 | not separated |
| 41 | C | `ananke` | `lewm`, trained | SKAB | 16 | 0.607 / 0.726 | -0.119 [-0.211, -0.030] | 5 / 11 | 0.029 | 0.725 | not separated |
| 42 | C | `ananke` | `lewm`, trained | NAB | 7 | 0.602 / 0.622 | -0.021 [-0.076, +0.026] | 3 / 4 | 0.688 | 1.000 | not separated |
| 43 | D | `atlas` | `atlas [wem]`, trained | synthetic | 15 | 0.939 / 0.939 | +0.000 [+0.000, +0.000] | 15 / 0 | <0.001 | 0.003 | ahead |
| 44 | D | `atlas` | `atlas [wem]`, trained | SKAB | 16 | 0.767 / 0.766 | +0.001 [+0.000, +0.002] | 11 / 5 | 0.058 | 1.000 | not separated |
| 45 | D | `atlas` | `atlas [wem]`, trained | NAB | 7 | 0.594 / 0.594 | +0.000 [-0.000, +0.001] | 4 / 3 | 0.688 | 1.000 | not separated |
