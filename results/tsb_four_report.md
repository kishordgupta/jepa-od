# Four further JEPA versions on TSB-AD and the small benchmarks: `glimpse`, `decjepa`, `strokejepa`, `tdcare`

This is Section 7.21 of `REPORT.md` as a document of its own. Section 4.14 of the report says for each version what
is the paper's and what is ours; the tests were fixed in the addendum of 2026-12-15 of `results/tsb_more_plan.md`
before the runs.

| `variant` | paper | what trains the network | `pred` score |
|---|---|---|---|
| `glimpse` | GLIMPSE, arXiv 2612.22218 (gaze and pupil series) | hidden samples replaced at the input, the encoder reads the whole masked window; latent prediction towards an EMA copy of the whole encoder plus reconstruction of the hidden samples | squared error of the predicted embedding of a hidden patch |
| `decjepa` | DecJEPA, arXiv 2612.18609 (ultrasound images) | `ijepa` with a cosine loss, random spectral corruption of the context, and a decoder of the window | cosine distance of the predicted embedding of a hidden patch |
| `strokejepa` | Stroke-JEPA, arXiv 2612.18513 (sketches), its model with one level | causal prediction of the next patch towards an EMA copy that reads the whole window; a floor on the spread of the embeddings | squared error of the predicted embedding of every patch |
| `tdcare` | arXiv 2612.16728, its model for video without actions | `lewm` with temporal discrimination and CARE, two auxiliary classifiers | that of `lewm`: squared error of the predicted embedding of the next patch |

The default version is `lejepa`. `ijepa` (hidden patches, EMA target) is the plain version of what the first two do,
`lewm` (the next patch from the patches before it) of what the last two do. A zero-epoch control is the same network
without training; `tdcare` shares that of `lewm`.

*Added 2026-12-15.* The four versions of Section 4.14 were benchmarked like the three versions of Section 7.19.

**Setup.** The tests are in the addendum of 2026-12-15 of `results/tsb_more_plan.md`, committed with the code and with the script that computes them (commit 435301f) before any benchmark run. Default score `pred`. On the five TSB-AD lists, trained, VUS-PR: (A) each of the four against the default version `lejepa`, (B) each against its own zero-epoch control, (C) each against the plain version of what it does, `ijepa` for `glimpse` and `decjepa` and `lewm` for `strokejepa` and `tdcare`: 60 tests, Holm over the 60. On the two pooled sets (200 multivariate and 870 univariate series): (A) and (B), 16 tests, Holm over the 16, with an interval that resamples the source datasets; they use the same runs and are a second reading of them. In the three small groups, ROC-AUC, five seeds: (A), (B) and (C), 36 tests, Holm over the 36. Before the plan was written the four had been fitted on one series of the generator that also makes the synthetic group (the plan says what was printed and what was changed afterwards), so that group is not unseen for them; TSB-AD, SKAB and NAB are. Every constant is as committed; nothing was tuned afterwards. All 35 TSB-AD runs have every series and none failed. Fitting and scoring took 10.8 hours in all (about 55 minutes on three or four shared H100s, up to 20 runs at a time; the queue was started again after a few minutes to leave out a GPU without free memory, and finished series were kept).

**Findings.**

1. **No version is ahead of the default on more than two of the five lists.** `tdcare` is ahead on the two multivariate lists (by 0.034 and 0.068). `strokejepa` (by 0.109) and `glimpse` (by 0.046) are ahead on the 472 further univariate series and on no other list. `decjepa` is ahead on none and behind on the multivariate evaluation list (by 0.094). The other 15 of these 20 tests do not separate the version from the default.
2. **On the pooled sets one lead is robust to sources: `tdcare` on the multivariate series** (0.390 against 0.352; interval over sources 0.012 to 0.064). `glimpse` (+0.020), `strokejepa` (+0.020) and `tdcare` (+0.007) are ahead on the univariate series, and `decjepa` (both sets, by 0.085 and 0.055) and `strokejepa` (multivariate, by 0.087) are behind; none of these six is robust to sources.
3. **What the papers add helps in one case of four.**
   * `tdcare` does nothing for `lewm`: the two auxiliary tasks leave it level on the multivariate lists and on the univariate tuning list, and behind on the two large univariate lists (by 0.022 and 0.023). Its lead over the default in findings 1 and 2 is the lead that `lewm` has (0.392 pooled).
   * `glimpse` is ahead of `ijepa` on three lists (by 0.046 to 0.079; on the univariate evaluation list the corrected p is 0.0496) and level on the two tuning lists.
   * `decjepa` is behind `ijepa` on two lists (by 0.031 and 0.012) and level on the others.
   * `strokejepa` is behind `lewm` on three lists (by 0.104 to 0.133) and ahead on the 472 further series (by 0.074). It changes several things at once (the target sees the whole window, an EMA copy in place of SIGReg, the order of the patches enters by the causal mask), and which of them costs the score was not tested.
4. **The lead of `strokejepa` is YAHOO and WSD** (not in the plan), as for the versions of Sections 7.18 and 7.19. On the 259 YAHOO series it has 0.367 against 0.215 for the default, on the 111 WSD series 0.377 against 0.265, and on the 611 univariate series that are not YAHOO 0.253 against 0.289. It is strong on GHL (0.216 against 0.015 for the default on 25 multivariate series; only `straight` is higher there, 0.348, and every other version has 0.045 or less) and breaks down on Exathlon (0.377 against 0.898; univariate 0.424 against 0.923) and on the univariate OPPORTUNITY series (0.106 against 0.804).
5. **`glimpse` has one of the better `embed` scores, and it is there before training** (no test). The Mahalanobis distance of its embeddings has the second highest mean of the 41 versions on the multivariate series (0.398; `cfjepa` 0.444) and the third highest on the univariate ones (0.472; `tsjepa` 0.495, `hepa` 0.476). Untrained it has 0.390 and 0.469. What sets its network apart from the others here is the convolution inside each patch, which `tsjepa` has as well; that this is the reason was not tested.
6. **Training helps the default score of all four, most where the untrained score is worst.** 17 of the 20 tests on the lists and all 8 on the pooled sets are significant, all with the trained model ahead; the three others are on the two small tuning lists. The untrained `glimpse`, `decjepa` and `strokejepa` have 0.059 to 0.170 on the pooled sets, far below the untrained default (0.347 and 0.235), like `ijepa` (0.137 and 0.090). So the gain of training says little about the score that is reached: `decjepa` gains 0.141 on the multivariate series and ends 0.085 below the default.
7. **On SKAB all four are behind the default**, by 0.156 to 0.283 (default 0.825). `glimpse` (0.669) and `decjepa` (0.610) are ahead of `ijepa` there (0.431); `strokejepa` (0.542) and `tdcare` (0.659) are behind `lewm` (0.726). Training does not help `tdcare` on SKAB (0.810 before, 0.659 after; not separated after the correction). The `embed` score of `glimpse` has 0.909 on SKAB (0.881 untrained; default 0.825; the second highest of the versions after `svreg`; no test). On the synthetic series and on NAB none of the four is separated from the default.
8. **None of the four changes the larger picture** (no tests). Their places among the 41 versions, pooled, are 7th (`tdcare`), 20th (`glimpse`), 37th (`decjepa`) and 38th (`strokejepa`) on the multivariate series and 15th (`glimpse`), 16th (`strokejepa`), 18th (`tdcare`) and 37th (`decjepa`) on the univariate ones; none is first on any list. All are below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a network (0.508).
9. **Cost.** The four fit in 0.83 to 1.06 times the time of the default. `glimpse` encodes the whole window once per mask position when it scores, so it needs more memory there: up to 5.3 GB of GPU memory in these runs, which score 2,048 windows at a time (the class scores 64 at a time); the others stay below 0.6 GB.

**What this means.**

* None of the four is a reason to leave the default. `tdcare` has a lead on multivariate series, but `lewm` has the same one without the two classifiers and fits faster. `strokejepa` is a further version for point anomalies of the YAHOO kind, with the restriction of the others: its univariate lead is YAHOO and WSD, and it loses much on Exathlon and OPPORTUNITY.
* Of the two reconstruction versions, replacing the hidden samples at the input and encoding the whole window (`glimpse`) does better in this detector than I-JEPA's scheme; adding a decoder and a spectral corruption to I-JEPA (`decjepa`) does not. Both differ from `ijepa` in more than one thing, so neither result can be given to a single change.
* The `embed` score of `glimpse` is the part worth a planned test of its own; here it was not tested.
* The default version and the default score are unchanged, as the plan says.
* The limits: one seed on TSB-AD, where the other 37 versions have three, and five on the small benchmarks; one training budget of 10 epochs; every recipe is the paper's objective inside this detector, on tokens, masks and sizes that are not the paper's, and what was left out is in Section 4.14, so the results say nothing about the papers' own tasks. All five TSB-AD lists had been used by earlier sections, although nothing about the four was chosen on them. Findings 4, 5 and 8 contain numbers that are not planned tests.

Coverage: the four versions, trained and with zero epochs (the control of `tdcare` is the stored one of `lewm`), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 10.8 hours in all; largest GPU memory of a run 5.3 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa`, `ijepa` and `lewm` are from Sections 7.9 to 7.11, the three reference rows from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| ijepa | `pred` | 0.288 / 0.135 | 0.359 / 0.159 | 0.315 / 0.141 | 0.305 / 0.127 | 0.144 / 0.048 | 0.295 / 0.137 | 0.222 / 0.090 |
| ijepa | `embed` | 0.288 / 0.287 | 0.328 / 0.319 | 0.299 / 0.288 | 0.287 / 0.282 | 0.404 / 0.396 | 0.292 / 0.290 | 0.355 / 0.346 |
| ijepa | `combined` | 0.301 / 0.286 | 0.355 / 0.314 | 0.347 / 0.294 | 0.381 / 0.282 | 0.430 / 0.404 | 0.306 / 0.289 | 0.394 / 0.353 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| glimpse | `pred` | 0.345 / 0.163 | 0.391 / 0.230 | 0.361 / 0.081 | 0.373 / 0.084 | 0.223 / 0.039 | 0.350 / 0.170 | 0.287 / 0.059 |
| glimpse | `embed` | 0.393 / 0.385 | 0.448 / 0.431 | 0.532 / 0.524 | 0.507 / 0.508 | 0.425 / 0.424 | 0.398 / 0.390 | 0.472 / 0.469 |
| glimpse | `combined` | 0.393 / 0.382 | 0.441 / 0.427 | 0.523 / 0.525 | 0.507 / 0.508 | 0.417 / 0.436 | 0.398 / 0.386 | 0.465 / 0.475 |
| decjepa | `pred` | 0.257 / 0.123 | 0.356 / 0.155 | 0.305 / 0.226 | 0.306 / 0.172 | 0.133 / 0.053 | 0.267 / 0.126 | 0.212 / 0.129 |
| decjepa | `embed` | 0.262 / 0.287 | 0.312 / 0.319 | 0.305 / 0.288 | 0.298 / 0.282 | 0.406 / 0.396 | 0.267 / 0.290 | 0.359 / 0.346 |
| decjepa | `combined` | 0.270 / 0.287 | 0.337 / 0.314 | 0.350 / 0.302 | 0.389 / 0.286 | 0.443 / 0.411 | 0.277 / 0.289 | 0.403 / 0.360 |
| strokejepa | `pred` | 0.254 / 0.162 | 0.371 / 0.214 | 0.290 / 0.201 | 0.271 / 0.143 | 0.286 / 0.082 | 0.265 / 0.167 | 0.287 / 0.133 |
| strokejepa | `embed` | 0.266 / 0.266 | 0.354 / 0.348 | 0.469 / 0.471 | 0.434 / 0.441 | 0.466 / 0.467 | 0.275 / 0.274 | 0.466 / 0.467 |
| strokejepa | `combined` | 0.263 / 0.269 | 0.354 / 0.350 | 0.461 / 0.471 | 0.429 / 0.439 | 0.466 / 0.467 | 0.272 / 0.277 | 0.462 / 0.467 |
| tdcare | `pred` | 0.385 / 0.369 | 0.431 / 0.391 | 0.373 / 0.309 | 0.382 / 0.304 | 0.190 / 0.143 | 0.390 / 0.371 | 0.274 / 0.219 |
| tdcare | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.462 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.368 / 0.368 | 0.448 / 0.454 |
| tdcare | `combined` | 0.383 / 0.373 | 0.406 / 0.396 | 0.478 / 0.473 | 0.452 / 0.439 | 0.439 / 0.436 | 0.385 / 0.376 | 0.455 / 0.451 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### The readings of the 60 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 60)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `glimpse` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `decjepa` | the default version `lejepa`, trained | behind | not separated | not separated | not separated | not separated | 4 not separated, 1 behind |
| `strokejepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `tdcare` | the default version `lejepa`, trained | ahead | ahead | not separated | not separated | not separated | 3 not separated, 2 ahead |
| `glimpse` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `decjepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `strokejepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `tdcare` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `glimpse` | `ijepa`, trained | ahead | not separated | ahead | not separated | ahead | 3 ahead, 2 not separated |
| `decjepa` | `ijepa`, trained | behind | not separated | not separated | not separated | behind | 3 not separated, 2 behind |
| `strokejepa` | `lewm`, trained | behind | not separated | behind | behind | ahead | 3 behind, 1 not separated, 1 ahead |
| `tdcare` | `lewm`, trained | not separated | not separated | behind | not separated | behind | 3 not separated, 2 behind |

#### The 60 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 60) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | M-Eva | 180 | 0.345 / 0.351 | -0.005 [-0.034, +0.023] | 87 / 93 | 0.748 | 1.000 | not separated |
| 2 | A | `glimpse` | the default version `lejepa`, trained | M-Tuning | 20 | 0.391 / 0.363 | +0.028 [-0.031, +0.090] | 6 / 14 | 0.812 | 1.000 | not separated |
| 3 | A | `glimpse` | the default version `lejepa`, trained | U-Eva | 350 | 0.361 / 0.378 | -0.017 [-0.045, +0.010] | 182 / 165 | 0.684 | 1.000 | not separated |
| 4 | A | `glimpse` | the default version `lejepa`, trained | U-Tuning | 48 | 0.373 / 0.337 | +0.036 [-0.040, +0.111] | 23 / 24 | 0.759 | 1.000 | not separated |
| 5 | A | `glimpse` | the default version `lejepa`, trained | U-Rest | 472 | 0.223 / 0.177 | +0.046 [+0.029, +0.064] | 269 / 198 | <0.001 | 0.003 | ahead |
| 6 | A | `decjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.257 / 0.351 | -0.094 [-0.126, -0.062] | 65 / 115 | <0.001 | <0.001 | behind |
| 7 | A | `decjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.356 / 0.363 | -0.007 [-0.089, +0.079] | 5 / 15 | 0.330 | 1.000 | not separated |
| 8 | A | `decjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.305 / 0.378 | -0.073 [-0.106, -0.042] | 181 / 169 | 0.051 | 0.916 | not separated |
| 9 | A | `decjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.306 / 0.337 | -0.030 [-0.121, +0.057] | 23 / 25 | 0.424 | 1.000 | not separated |
| 10 | A | `decjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.133 / 0.177 | -0.044 [-0.063, -0.026] | 235 / 234 | 0.006 | 0.173 | not separated |
| 11 | A | `strokejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.254 / 0.351 | -0.097 [-0.143, -0.053] | 80 / 100 | 0.010 | 0.238 | not separated |
| 12 | A | `strokejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.371 / 0.363 | +0.008 [-0.113, +0.119] | 11 / 9 | 0.648 | 1.000 | not separated |
| 13 | A | `strokejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.290 / 0.378 | -0.088 [-0.127, -0.050] | 173 / 176 | 0.017 | 0.391 | not separated |
| 14 | A | `strokejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.271 / 0.337 | -0.065 [-0.150, +0.009] | 26 / 22 | 0.658 | 1.000 | not separated |
| 15 | A | `strokejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.286 / 0.177 | +0.109 [+0.081, +0.137] | 321 / 150 | <0.001 | <0.001 | ahead |
| 16 | A | `tdcare` | the default version `lejepa`, trained | M-Eva | 180 | 0.385 / 0.351 | +0.034 [+0.024, +0.046] | 141 / 39 | <0.001 | <0.001 | ahead |
| 17 | A | `tdcare` | the default version `lejepa`, trained | M-Tuning | 20 | 0.431 / 0.363 | +0.068 [+0.032, +0.107] | 18 / 2 | <0.001 | 0.005 | ahead |
| 18 | A | `tdcare` | the default version `lejepa`, trained | U-Eva | 350 | 0.373 / 0.378 | -0.005 [-0.024, +0.013] | 193 / 151 | 0.062 | 1.000 | not separated |
| 19 | A | `tdcare` | the default version `lejepa`, trained | U-Tuning | 48 | 0.382 / 0.337 | +0.045 [+0.009, +0.086] | 31 / 16 | 0.018 | 0.391 | not separated |
| 20 | A | `tdcare` | the default version `lejepa`, trained | U-Rest | 472 | 0.190 / 0.177 | +0.013 [-0.002, +0.028] | 252 / 215 | 0.092 | 1.000 | not separated |
| 21 | B | `glimpse` | its zero-epoch control | M-Eva | 180 | 0.345 / 0.163 | +0.182 [+0.146, +0.221] | 155 / 25 | <0.001 | <0.001 | training helps |
| 22 | B | `glimpse` | its zero-epoch control | M-Tuning | 20 | 0.391 / 0.230 | +0.162 [+0.073, +0.262] | 17 / 3 | 0.001 | 0.036 | training helps |
| 23 | B | `glimpse` | its zero-epoch control | U-Eva | 350 | 0.361 / 0.081 | +0.280 [+0.246, +0.314] | 305 / 45 | <0.001 | <0.001 | training helps |
| 24 | B | `glimpse` | its zero-epoch control | U-Tuning | 48 | 0.373 / 0.084 | +0.289 [+0.187, +0.394] | 42 / 6 | <0.001 | <0.001 | training helps |
| 25 | B | `glimpse` | its zero-epoch control | U-Rest | 472 | 0.223 / 0.039 | +0.184 [+0.159, +0.211] | 370 / 102 | <0.001 | <0.001 | training helps |
| 26 | B | `decjepa` | its zero-epoch control | M-Eva | 180 | 0.257 / 0.123 | +0.134 [+0.104, +0.166] | 138 / 42 | <0.001 | <0.001 | training helps |
| 27 | B | `decjepa` | its zero-epoch control | M-Tuning | 20 | 0.356 / 0.155 | +0.201 [+0.100, +0.317] | 15 / 5 | 0.001 | 0.042 | training helps |
| 28 | B | `decjepa` | its zero-epoch control | U-Eva | 350 | 0.305 / 0.226 | +0.079 [+0.053, +0.103] | 254 / 96 | <0.001 | <0.001 | training helps |
| 29 | B | `decjepa` | its zero-epoch control | U-Tuning | 48 | 0.306 / 0.172 | +0.134 [+0.067, +0.209] | 37 / 11 | <0.001 | <0.001 | training helps |
| 30 | B | `decjepa` | its zero-epoch control | U-Rest | 472 | 0.133 / 0.053 | +0.080 [+0.065, +0.095] | 345 / 127 | <0.001 | <0.001 | training helps |
| 31 | B | `strokejepa` | its zero-epoch control | M-Eva | 180 | 0.254 / 0.162 | +0.092 [+0.057, +0.126] | 126 / 54 | <0.001 | <0.001 | training helps |
| 32 | B | `strokejepa` | its zero-epoch control | M-Tuning | 20 | 0.371 / 0.214 | +0.157 [+0.058, +0.266] | 15 / 5 | 0.007 | 0.190 | not separated |
| 33 | B | `strokejepa` | its zero-epoch control | U-Eva | 350 | 0.290 / 0.201 | +0.089 [+0.062, +0.117] | 241 / 109 | <0.001 | <0.001 | training helps |
| 34 | B | `strokejepa` | its zero-epoch control | U-Tuning | 48 | 0.271 / 0.143 | +0.128 [+0.065, +0.197] | 41 / 7 | <0.001 | <0.001 | training helps |
| 35 | B | `strokejepa` | its zero-epoch control | U-Rest | 472 | 0.286 / 0.082 | +0.204 [+0.180, +0.230] | 413 / 59 | <0.001 | <0.001 | training helps |
| 36 | B | `tdcare` | its zero-epoch control | M-Eva | 180 | 0.385 / 0.369 | +0.017 [+0.006, +0.027] | 125 / 54 | <0.001 | <0.001 | training helps |
| 37 | B | `tdcare` | its zero-epoch control | M-Tuning | 20 | 0.431 / 0.391 | +0.040 [+0.003, +0.082] | 16 / 4 | 0.014 | 0.327 | not separated |
| 38 | B | `tdcare` | its zero-epoch control | U-Eva | 350 | 0.373 / 0.309 | +0.064 [+0.045, +0.083] | 230 / 113 | <0.001 | <0.001 | training helps |
| 39 | B | `tdcare` | its zero-epoch control | U-Tuning | 48 | 0.382 / 0.304 | +0.078 [+0.032, +0.132] | 26 / 22 | 0.018 | 0.391 | not separated |
| 40 | B | `tdcare` | its zero-epoch control | U-Rest | 472 | 0.190 / 0.143 | +0.047 [+0.030, +0.063] | 285 / 179 | <0.001 | <0.001 | training helps |
| 41 | C | `glimpse` | `ijepa`, trained | M-Eva | 180 | 0.345 / 0.288 | +0.057 [+0.035, +0.081] | 126 / 54 | <0.001 | <0.001 | ahead |
| 42 | C | `glimpse` | `ijepa`, trained | M-Tuning | 20 | 0.391 / 0.359 | +0.032 [-0.009, +0.073] | 13 / 7 | 0.165 | 1.000 | not separated |
| 43 | C | `glimpse` | `ijepa`, trained | U-Eva | 350 | 0.361 / 0.315 | +0.046 [+0.021, +0.073] | 192 / 158 | 0.002 | 0.050 | ahead |
| 44 | C | `glimpse` | `ijepa`, trained | U-Tuning | 48 | 0.373 / 0.305 | +0.067 [+0.003, +0.139] | 29 / 19 | 0.068 | 1.000 | not separated |
| 45 | C | `glimpse` | `ijepa`, trained | U-Rest | 472 | 0.223 / 0.144 | +0.079 [+0.056, +0.103] | 268 / 202 | <0.001 | <0.001 | ahead |
| 46 | C | `decjepa` | `ijepa`, trained | M-Eva | 180 | 0.257 / 0.288 | -0.031 [-0.045, -0.018] | 47 / 133 | <0.001 | <0.001 | behind |
| 47 | C | `decjepa` | `ijepa`, trained | M-Tuning | 20 | 0.356 / 0.359 | -0.003 [-0.030, +0.024] | 9 / 11 | 0.729 | 1.000 | not separated |
| 48 | C | `decjepa` | `ijepa`, trained | U-Eva | 350 | 0.305 / 0.315 | -0.010 [-0.022, +0.001] | 154 / 194 | 0.042 | 0.801 | not separated |
| 49 | C | `decjepa` | `ijepa`, trained | U-Tuning | 48 | 0.306 / 0.305 | +0.001 [-0.016, +0.018] | 21 / 27 | 0.749 | 1.000 | not separated |
| 50 | C | `decjepa` | `ijepa`, trained | U-Rest | 472 | 0.133 / 0.144 | -0.012 [-0.018, -0.006] | 182 / 288 | <0.001 | <0.001 | behind |
| 51 | C | `strokejepa` | `lewm`, trained | M-Eva | 180 | 0.254 / 0.386 | -0.133 [-0.177, -0.089] | 59 / 121 | <0.001 | <0.001 | behind |
| 52 | C | `strokejepa` | `lewm`, trained | M-Tuning | 20 | 0.371 / 0.441 | -0.070 [-0.185, +0.037] | 6 / 14 | 0.261 | 1.000 | not separated |
| 53 | C | `strokejepa` | `lewm`, trained | U-Eva | 350 | 0.290 / 0.394 | -0.104 [-0.138, -0.071] | 127 / 222 | <0.001 | <0.001 | behind |
| 54 | C | `strokejepa` | `lewm`, trained | U-Tuning | 48 | 0.271 / 0.398 | -0.127 [-0.199, -0.067] | 13 / 35 | <0.001 | <0.001 | behind |
| 55 | C | `strokejepa` | `lewm`, trained | U-Rest | 472 | 0.286 / 0.213 | +0.074 [+0.048, +0.100] | 274 / 194 | <0.001 | <0.001 | ahead |
| 56 | C | `tdcare` | `lewm`, trained | M-Eva | 180 | 0.385 / 0.386 | -0.001 [-0.006, +0.003] | 102 / 75 | 0.539 | 1.000 | not separated |
| 57 | C | `tdcare` | `lewm`, trained | M-Tuning | 20 | 0.431 / 0.441 | -0.010 [-0.028, +0.005] | 9 / 11 | 0.430 | 1.000 | not separated |
| 58 | C | `tdcare` | `lewm`, trained | U-Eva | 350 | 0.373 / 0.394 | -0.022 [-0.030, -0.014] | 131 / 203 | <0.001 | <0.001 | behind |
| 59 | C | `tdcare` | `lewm`, trained | U-Tuning | 48 | 0.382 / 0.398 | -0.017 [-0.036, +0.003] | 19 / 27 | 0.033 | 0.654 | not separated |
| 60 | C | `tdcare` | `lewm`, trained | U-Rest | 472 | 0.190 / 0.213 | -0.023 [-0.032, -0.015] | 171 / 264 | <0.001 | <0.001 | behind |

#### The 16 tests on the two pooled sets (trained, `pred`, VUS-PR; Holm over the 16; first CI: bootstrap over series, second: over source datasets and the series within each)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | M (200) | 200 | 0.350 / 0.352 | -0.002 [-0.028, +0.024] | 93 / 107 | 0.690 | 0.690 | not separated | [-0.060, +0.057] | no |
| 2 | A | `glimpse` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [+0.005, +0.035] | 474 / 387 | 0.002 | 0.006 | ahead | [-0.063, +0.067] | no |
| 3 | A | `decjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.267 / 0.352 | -0.085 [-0.116, -0.056] | 70 / 130 | <0.001 | <0.001 | behind | [-0.181, +0.014] | no |
| 4 | A | `decjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.212 / 0.267 | -0.055 [-0.073, -0.038] | 439 / 428 | <0.001 | 0.004 | behind | [-0.134, +0.006] | no |
| 5 | A | `strokejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.265 / 0.352 | -0.087 [-0.131, -0.045] | 91 / 109 | 0.022 | 0.044 | behind | [-0.249, +0.055] | no |
| 6 | A | `strokejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [-0.003, +0.043] | 520 / 348 | <0.001 | <0.001 | ahead | [-0.166, +0.097] | no |
| 7 | A | `tdcare` | the default version `lejepa`, trained | M (200) | 200 | 0.390 / 0.352 | +0.038 [+0.027, +0.048] | 159 / 41 | <0.001 | <0.001 | ahead | [+0.012, +0.064] | yes |
| 8 | A | `tdcare` | the default version `lejepa`, trained | U (870) | 870 | 0.274 / 0.267 | +0.007 [-0.004, +0.019] | 476 / 382 | 0.002 | 0.006 | ahead | [-0.032, +0.038] | no |
| 9 | B | `glimpse` | its zero-epoch control | M (200) | 200 | 0.350 / 0.170 | +0.180 [+0.147, +0.215] | 172 / 28 | <0.001 | <0.001 | training helps | [+0.083, +0.298] | yes |
| 10 | B | `glimpse` | its zero-epoch control | U (870) | 870 | 0.287 / 0.059 | +0.228 [+0.207, +0.250] | 717 / 153 | <0.001 | <0.001 | training helps | [+0.125, +0.381] | yes |
| 11 | B | `decjepa` | its zero-epoch control | M (200) | 200 | 0.267 / 0.126 | +0.141 [+0.112, +0.171] | 153 / 47 | <0.001 | <0.001 | training helps | [+0.051, +0.246] | yes |
| 12 | B | `decjepa` | its zero-epoch control | U (870) | 870 | 0.212 / 0.129 | +0.082 [+0.069, +0.096] | 636 / 234 | <0.001 | <0.001 | training helps | [+0.038, +0.146] | yes |
| 13 | B | `strokejepa` | its zero-epoch control | M (200) | 200 | 0.265 / 0.167 | +0.098 [+0.065, +0.131] | 141 / 59 | <0.001 | <0.001 | training helps | [+0.036, +0.151] | yes |
| 14 | B | `strokejepa` | its zero-epoch control | U (870) | 870 | 0.287 / 0.133 | +0.154 [+0.135, +0.173] | 695 / 175 | <0.001 | <0.001 | training helps | [+0.051, +0.239] | yes |
| 15 | B | `tdcare` | its zero-epoch control | M (200) | 200 | 0.390 / 0.371 | +0.019 [+0.009, +0.030] | 141 / 58 | <0.001 | <0.001 | training helps | [-0.002, +0.049] | no |
| 16 | B | `tdcare` | its zero-epoch control | U (870) | 870 | 0.274 / 0.219 | +0.055 [+0.043, +0.067] | 541 / 314 | <0.001 | <0.001 | training helps | [+0.001, +0.148] | yes |

#### Not tested: place of each version among the 41 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|
| `glimpse` | 0.345, 22 of 41 | 0.391, 13 of 41 | 0.361, 21 of 41 | 0.373, 11 of 41 | 0.223, 10 of 41 | 0.350, 20 of 41 | 0.287, 15 of 41 |
| `decjepa` | 0.257, 37 of 41 | 0.356, 29 of 41 | 0.305, 36 of 41 | 0.306, 30 of 41 | 0.133, 37 of 41 | 0.267, 37 of 41 | 0.212, 37 of 41 |
| `strokejepa` | 0.254, 39 of 41 | 0.371, 21 of 41 | 0.290, 39 of 41 | 0.271, 39 of 41 | 0.286, 6 of 41 | 0.265, 38 of 41 | 0.287, 16 of 41 |
| `tdcare` | 0.385, 7 of 41 | 0.431, 8 of 41 | 0.373, 17 of 41 | 0.382, 9 of 41 | 0.190, 18 of 41 | 0.390, 7 of 41 | 0.274, 18 of 41 |
| first of the 41 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 | straight 0.429 | lenepa 0.348 |
| the default version `lejepa` | 0.351, 18 of 41 | 0.363, 25 of 41 | 0.378, 15 of 41 | 0.337, 20 of 41 | 0.177, 22 of 41 | 0.352, 18 of 41 | 0.267, 21 of 41 |
| `ijepa` | 0.288, 31 of 41 | 0.359, 27 of 41 | 0.315, 33 of 41 | 0.305, 33 of 41 | 0.144, 31 of 41 | 0.295, 31 of 41 | 0.222, 33 of 41 |
| `lewm` | 0.386, 6 of 41 | 0.441, 5 of 41 | 0.394, 7 of 41 | 0.398, 5 of 41 | 0.213, 13 of 41 | 0.392, 5 of 41 | 0.296, 10 of 41 |

#### Not tested: time to fit and to score the trained runs on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `ijepa` | 1070 | 1.41 | 4.7 | 0.70 | 0.58 | 0.75 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `glimpse` | 1070 | 1.55 | 5.2 | 0.73 | 5.31 | 0.83 |
| `decjepa` | 1070 | 1.99 | 6.7 | 0.66 | 0.54 | 1.06 |
| `strokejepa` | 1070 | 1.89 | 6.4 | 0.36 | 0.45 | 1.01 |
| `tdcare` | 1070 | 1.71 | 5.7 | 0.31 | 0.45 | 0.91 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | ijepa | lewm | glimpse | decjepa | strokejepa | tdcare | highest |
|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.284 | 0.270 | 0.290 | 0.250 | 0.267 | 0.256 | glimpse |
| Exathlon | 27 | 0.898 | 0.675 | 0.901 | 0.854 | 0.564 | 0.377 | 0.902 | tdcare |
| SMAP | 27 | 0.286 | 0.169 | 0.376 | 0.278 | 0.125 | 0.189 | 0.376 | tdcare |
| GHL | 25 | 0.015 | 0.021 | 0.014 | 0.014 | 0.013 | 0.216 | 0.028 | strokejepa |
| SMD | 22 | 0.434 | 0.259 | 0.436 | 0.326 | 0.253 | 0.211 | 0.443 | tdcare |
| MSL | 16 | 0.399 | 0.230 | 0.438 | 0.240 | 0.213 | 0.223 | 0.438 | tdcare |
| MITDB | 13 | 0.074 | 0.121 | 0.121 | 0.150 | 0.104 | 0.116 | 0.105 | glimpse |
| TAO | 13 | 0.841 | 0.815 | 0.870 | 0.841 | 0.822 | 0.754 | 0.871 | tdcare |
| OPPORTUNITY | 8 | 0.128 | 0.132 | 0.134 | 0.129 | 0.098 | 0.123 | 0.132 | lewm |
| CATSv2 | 6 | 0.161 | 0.102 | 0.171 | 0.280 | 0.174 | 0.088 | 0.142 | glimpse |
| LTDB | 5 | 0.295 | 0.365 | 0.409 | 0.399 | 0.346 | 0.383 | 0.385 | lewm |
| SWaT | 2 | 0.357 | 0.462 | 0.338 | 0.382 | 0.493 | 0.299 | 0.352 | decjepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.092 | 0.057 | 0.178 | 0.023 | 0.093 | decjepa |
| PSM | 1 | 0.197 | 0.321 | 0.207 | 0.194 | 0.171 | 0.146 | 0.298 | ijepa |
| Genesis | 1 | 0.030 | 0.023 | 0.211 | 0.067 | 0.045 | 0.045 | 0.032 | lewm |
| GECCO | 1 | 0.039 | 0.244 | 0.035 | 0.184 | 0.508 | 0.192 | 0.046 | decjepa |
| Daphnet | 1 | 0.438 | 0.271 | 0.334 | 0.219 | 0.186 | 0.129 | 0.360 | lejepa |
| all | 200 | 0.352 | 0.295 | 0.392 | 0.350 | 0.267 | 0.265 | 0.390 | lewm |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | ijepa | lewm | glimpse | decjepa | strokejepa | tdcare | highest |
|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.125 | 0.208 | 0.268 | 0.120 | 0.367 | 0.206 | strokejepa |
| UCR | 228 | 0.036 | 0.092 | 0.089 | 0.052 | 0.077 | 0.071 | 0.069 | ijepa |
| WSD | 111 | 0.265 | 0.232 | 0.383 | 0.371 | 0.217 | 0.377 | 0.298 | lewm |
| SMD | 38 | 0.506 | 0.401 | 0.689 | 0.643 | 0.430 | 0.435 | 0.625 | lewm |
| Exathlon | 32 | 0.923 | 0.762 | 0.787 | 0.683 | 0.674 | 0.424 | 0.802 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.302 | 0.568 | 0.285 | 0.328 | 0.106 | 0.568 | lejepa |
| NAB | 28 | 0.276 | 0.256 | 0.289 | 0.264 | 0.243 | 0.216 | 0.286 | lewm |
| Stock | 20 | 0.719 | 0.699 | 0.694 | 0.699 | 0.702 | 0.673 | 0.696 | lejepa |
| SVDB | 20 | 0.128 | 0.321 | 0.299 | 0.305 | 0.269 | 0.277 | 0.274 | ijepa |
| SMAP | 19 | 0.448 | 0.449 | 0.488 | 0.549 | 0.440 | 0.380 | 0.462 | glimpse |
| IOPS | 17 | 0.375 | 0.197 | 0.328 | 0.303 | 0.179 | 0.196 | 0.346 | lejepa |
| TODS | 15 | 0.487 | 0.608 | 0.488 | 0.581 | 0.607 | 0.604 | 0.486 | ijepa |
| NEK | 9 | 0.947 | 0.611 | 0.932 | 0.864 | 0.695 | 0.706 | 0.934 | lejepa |
| MSL | 9 | 0.388 | 0.263 | 0.410 | 0.455 | 0.252 | 0.235 | 0.409 | glimpse |
| MGAB | 9 | 0.008 | 0.016 | 0.182 | 0.020 | 0.011 | 0.073 | 0.035 | lewm |
| LTDB | 9 | 0.316 | 0.393 | 0.413 | 0.396 | 0.371 | 0.396 | 0.397 | lewm |
| MITDB | 8 | 0.101 | 0.145 | 0.168 | 0.146 | 0.130 | 0.109 | 0.148 | lewm |
| SED | 3 | 0.048 | 0.077 | 0.067 | 0.061 | 0.079 | 0.416 | 0.064 | strokejepa |
| TAO | 3 | 0.911 | 0.919 | 0.889 | 0.906 | 0.921 | 0.913 | 0.889 | decjepa |
| CATSv2 | 1 | 0.259 | 0.322 | 0.339 | 0.341 | 0.285 | 0.275 | 0.327 | glimpse |
| SWaT | 1 | 0.428 | 0.390 | 0.413 | 0.394 | 0.416 | 0.230 | 0.353 | lejepa |
| Daphnet | 1 | 0.462 | 0.377 | 0.424 | 0.410 | 0.375 | 0.395 | 0.399 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.077 | 0.086 | 0.078 | 0.075 | 0.101 | tdcare |
| all | 870 | 0.267 | 0.222 | 0.296 | 0.287 | 0.212 | 0.287 | 0.274 | lewm |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| ijepa | 0.885 / 0.519 | 0.904 / 0.891 | 0.901 / 0.879 | 0.431 / 0.422 | 0.530 / 0.749 | 0.472 / 0.710 | 0.614 / 0.521 | 0.589 / 0.552 | 0.609 / 0.536 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| glimpse | 0.895 / 0.493 | 0.933 / 0.937 | 0.925 / 0.837 | 0.669 / 0.622 | 0.909 / 0.881 | 0.909 / 0.881 | 0.582 / 0.517 | 0.722 / 0.700 | 0.679 / 0.669 |
| decjepa | 0.869 / 0.507 | 0.895 / 0.891 | 0.889 / 0.876 | 0.610 / 0.398 | 0.698 / 0.749 | 0.671 / 0.703 | 0.606 / 0.552 | 0.584 / 0.552 | 0.604 / 0.538 |
| strokejepa | 0.920 / 0.486 | 0.936 / 0.937 | 0.938 / 0.910 | 0.542 / 0.574 | 0.682 / 0.632 | 0.660 / 0.655 | 0.622 / 0.513 | 0.585 / 0.588 | 0.615 / 0.605 |
| tdcare | 0.927 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.659 / 0.810 | 0.769 / 0.873 | 0.735 / 0.868 | 0.620 / 0.661 | 0.642 / 0.642 | 0.649 / 0.662 |

#### Small benchmarks: the readings of the 36 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 36)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `glimpse` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `decjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `strokejepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `tdcare` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `glimpse` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `decjepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `strokejepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `tdcare` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `glimpse` | `ijepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `decjepa` | `ijepa`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `strokejepa` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `tdcare` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 36 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 36) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | synthetic | 15 | 0.895 / 0.941 | -0.046 [-0.077, -0.017] | 5 / 10 | 0.018 | 0.397 | not separated |
| 2 | A | `glimpse` | the default version `lejepa`, trained | SKAB | 16 | 0.669 / 0.825 | -0.156 [-0.184, -0.128] | 0 / 16 | <0.001 | 0.001 | behind |
| 3 | A | `glimpse` | the default version `lejepa`, trained | NAB | 7 | 0.582 / 0.628 | -0.046 [-0.140, +0.028] | 3 / 4 | 0.469 | 1.000 | not separated |
| 4 | A | `decjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.869 / 0.941 | -0.072 [-0.129, -0.022] | 3 / 12 | 0.030 | 0.603 | not separated |
| 5 | A | `decjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.610 / 0.825 | -0.215 [-0.274, -0.157] | 0 / 16 | <0.001 | 0.001 | behind |
| 6 | A | `decjepa` | the default version `lejepa`, trained | NAB | 7 | 0.606 / 0.628 | -0.022 [-0.091, +0.051] | 3 / 4 | 0.578 | 1.000 | not separated |
| 7 | A | `strokejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.920 / 0.941 | -0.022 [-0.051, +0.007] | 3 / 12 | 0.107 | 1.000 | not separated |
| 8 | A | `strokejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.542 / 0.825 | -0.283 [-0.343, -0.223] | 0 / 16 | <0.001 | 0.001 | behind |
| 9 | A | `strokejepa` | the default version `lejepa`, trained | NAB | 7 | 0.622 / 0.628 | -0.006 [-0.091, +0.084] | 4 / 3 | 1.000 | 1.000 | not separated |
| 10 | A | `tdcare` | the default version `lejepa`, trained | synthetic | 15 | 0.927 / 0.941 | -0.014 [-0.027, -0.003] | 5 / 10 | 0.095 | 1.000 | not separated |
| 11 | A | `tdcare` | the default version `lejepa`, trained | SKAB | 16 | 0.659 / 0.825 | -0.166 [-0.243, -0.091] | 3 / 13 | 0.001 | 0.023 | behind |
| 12 | A | `tdcare` | the default version `lejepa`, trained | NAB | 7 | 0.620 / 0.628 | -0.008 [-0.055, +0.040] | 3 / 4 | 0.812 | 1.000 | not separated |
| 13 | B | `glimpse` | its zero-epoch control | synthetic | 15 | 0.895 / 0.493 | +0.402 [+0.316, +0.492] | 15 / 0 | <0.001 | 0.002 | training helps |
| 14 | B | `glimpse` | its zero-epoch control | SKAB | 16 | 0.669 / 0.622 | +0.047 [+0.003, +0.094] | 10 / 6 | 0.117 | 1.000 | not separated |
| 15 | B | `glimpse` | its zero-epoch control | NAB | 7 | 0.582 / 0.517 | +0.066 [-0.020, +0.160] | 5 / 2 | 0.219 | 1.000 | not separated |
| 16 | B | `decjepa` | its zero-epoch control | synthetic | 15 | 0.869 / 0.507 | +0.363 [+0.295, +0.428] | 15 / 0 | <0.001 | 0.002 | training helps |
| 17 | B | `decjepa` | its zero-epoch control | SKAB | 16 | 0.610 / 0.398 | +0.212 [+0.133, +0.298] | 14 / 2 | <0.001 | 0.004 | training helps |
| 18 | B | `decjepa` | its zero-epoch control | NAB | 7 | 0.606 / 0.552 | +0.054 [-0.055, +0.150] | 6 / 1 | 0.219 | 1.000 | not separated |
| 19 | B | `strokejepa` | its zero-epoch control | synthetic | 15 | 0.920 / 0.486 | +0.434 [+0.353, +0.517] | 15 / 0 | <0.001 | 0.002 | training helps |
| 20 | B | `strokejepa` | its zero-epoch control | SKAB | 16 | 0.542 / 0.574 | -0.033 [-0.080, +0.005] | 5 / 11 | 0.144 | 1.000 | not separated |
| 21 | B | `strokejepa` | its zero-epoch control | NAB | 7 | 0.622 / 0.513 | +0.109 [-0.019, +0.232] | 5 / 2 | 0.297 | 1.000 | not separated |
| 22 | B | `tdcare` | its zero-epoch control | synthetic | 15 | 0.927 / 0.799 | +0.128 [+0.080, +0.180] | 15 / 0 | <0.001 | 0.002 | training helps |
| 23 | B | `tdcare` | its zero-epoch control | SKAB | 16 | 0.659 / 0.810 | -0.151 [-0.251, -0.053] | 4 / 12 | 0.025 | 0.524 | not separated |
| 24 | B | `tdcare` | its zero-epoch control | NAB | 7 | 0.620 / 0.661 | -0.040 [-0.111, +0.034] | 3 / 4 | 0.469 | 1.000 | not separated |
| 25 | C | `glimpse` | `ijepa`, trained | synthetic | 15 | 0.895 / 0.885 | +0.010 [-0.042, +0.059] | 10 / 5 | 0.599 | 1.000 | not separated |
| 26 | C | `glimpse` | `ijepa`, trained | SKAB | 16 | 0.669 / 0.431 | +0.238 [+0.152, +0.317] | 15 / 1 | <0.001 | 0.006 | ahead |
| 27 | C | `glimpse` | `ijepa`, trained | NAB | 7 | 0.582 / 0.614 | -0.032 [-0.137, +0.067] | 5 / 2 | 0.938 | 1.000 | not separated |
| 28 | C | `decjepa` | `ijepa`, trained | synthetic | 15 | 0.869 / 0.885 | -0.016 [-0.024, -0.008] | 3 / 12 | <0.001 | 0.021 | behind |
| 29 | C | `decjepa` | `ijepa`, trained | SKAB | 16 | 0.610 / 0.431 | +0.179 [+0.125, +0.221] | 15 / 1 | <0.001 | 0.003 | ahead |
| 30 | C | `decjepa` | `ijepa`, trained | NAB | 7 | 0.606 / 0.614 | -0.008 [-0.020, +0.003] | 2 / 5 | 0.219 | 1.000 | not separated |
| 31 | C | `strokejepa` | `lewm`, trained | synthetic | 15 | 0.920 / 0.933 | -0.014 [-0.032, +0.005] | 5 / 10 | 0.169 | 1.000 | not separated |
| 32 | C | `strokejepa` | `lewm`, trained | SKAB | 16 | 0.542 / 0.726 | -0.185 [-0.273, -0.099] | 2 / 14 | <0.001 | 0.019 | behind |
| 33 | C | `strokejepa` | `lewm`, trained | NAB | 7 | 0.622 / 0.622 | -0.000 [-0.082, +0.059] | 5 / 2 | 0.578 | 1.000 | not separated |
| 34 | C | `tdcare` | `lewm`, trained | synthetic | 15 | 0.927 / 0.933 | -0.006 [-0.016, +0.001] | 7 / 8 | 0.639 | 1.000 | not separated |
| 35 | C | `tdcare` | `lewm`, trained | SKAB | 16 | 0.659 / 0.726 | -0.067 [-0.102, -0.036] | 1 / 15 | <0.001 | 0.006 | behind |
| 36 | C | `tdcare` | `lewm`, trained | NAB | 7 | 0.620 / 0.622 | -0.002 [-0.027, +0.027] | 2 / 5 | 0.938 | 1.000 | not separated |
