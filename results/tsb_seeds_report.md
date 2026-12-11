# All 37 versions of `TSJEPAOD` with two more seeds on all of TSB-AD

This is Section 7.20 of `REPORT.md` as a document of its own. The tests were fixed in `results/tsb_seeds_plan.md`
before the runs. The default version is `lejepa`; a zero-epoch control is the same network without training.

*Added 2026-12-11.* Every earlier section on TSB-AD has one seed (42) for 35 of the 37 versions. This section runs all 37 with two more seeds and tests whether the readings of one seed hold.

**Setup.** The plan is `results/tsb_seeds_plan.md`, committed and pushed (commit 08ab0d1) before any run of it. The table script was committed (9a01f08) before any measure of the new runs existed; on seed 42 alone it gives 28 leads and 20 deficits against the default version. The runs: the seeds 0 and 1, all 37 versions trained and the 33 networks with zero epochs (four versions share the network of `lewm` and its control), on the five lists, 700 runs. Fourteen of them existed: `lejepa` on the two evaluation lists (read in Section 7.9) and `straight` on all five (read in Section 7.11). The seed sets the initial weights, the mini-batches, the masks and the noise; everything else is as in the earlier runs (class defaults, 10 epochs, no tuning).

The value of a series is its mean VUS-PR over the seeds 0 and 1, default score `pred`. The series are pooled into the 200 multivariate and the 870 univariate ones. (A) Each of the 36 other versions against the default version `lejepa`: 72 tests, Holm over the 72. (B) Each of the 37 versions against its own zero-epoch control with the same seeds: 74 tests, Holm over the 74. Two-sided Wilcoxon signed-rank test over series. The 95 % interval of a mean difference comes from a bootstrap that draws source datasets and then series; a difference is called robust to sources when this interval excludes zero. Seed 42 is in no test. It is what the readings are compared with: the same tests were run on seed 42 alone.

Before the queue, two series each of four runs with seed 42 were run again and gave the stored scores exactly; four runs with seed 0 gave other, finite scores. No measure was computed in that check. All 700 runs have every series. Thirteen series of three runs with seed 1 on the multivariate evaluation list (`ijepa` 6, `lewm` 6, `gmmjepa` 1) failed once, because the memory of a shared GPU was full for half a minute, and were run again once, as the plan allows; no series is left out of any test. The 686 new runs took 255.9 hours of fitting and scoring (197.1 trained, 58.8 untrained), 10 hours 12 minutes on five H100s shared with other jobs, 32 runs at a time.

**Findings.**

1. **The readings against the default version are repeated.** Of the 72 tests (A), 28 are leads, 20 are deficits and 24 are not separated; the same tests on seed 42 alone give 28, 20, 23 and one mixed reading. 65 of the 72 readings are the same. Of the 48 leads and deficits of seed 42, 45 are repeated (26 of 27 on the multivariate set, 19 of 21 on the univariate one), and no lead became a deficit or the reverse.
2. **Seven readings changed, and one of them is a lead that is gone: `dpc` on the univariate set.** With seed 42 it is ahead by 0.037; with the new seeds the difference is -0.009 and not separated (its mean is 0.304 with seed 42, 0.250 and 0.264 with the new seeds; the default has 0.267, 0.266 and 0.266). On the 472 further univariate series, where Section 7.19 found its lead, it has 0.237 and 0.251 against 0.177 for the default; with seed 42 it had 0.316, so about half of that lead is left. This plan has no test for single lists. Two deficits are no longer separated (`vjepa21` on the univariate set, -0.050; `harjepa` on the multivariate one, -0.004), and the mixed reading of `kerjepa` on the univariate set is now "not separated". Three readings are new, all on the multivariate set: `tsjepa` (-0.015) and `phijepa` (-0.060) are behind, and `scorejepa` is ahead (+0.009, better on 141 of the 200 series).
3. **Half of the leads rest on particular source datasets, as before.** 14 of the 28 leads and 6 of the 20 deficits are robust to sources (seed 42: 12 and 7). The robust leads on the multivariate set are those of `straight` (+0.072), `lindjepa` (+0.047), `lewm`, `motionjepa`, `logcosh`, `svreg`, `subjepa` (+0.029 to +0.037) and `vicreg` (+0.011); on the univariate set those of `sadl` (+0.067), `vicreg` (+0.056), `straight` (+0.050), `scorejepa` (+0.042), `madjepa` (+0.033) and `lambdajepa` (+0.032). The lead of `hepa` on the multivariate set (+0.062) is no longer robust: its interval is -0.005 to +0.130. The four largest leads on the univariate set (`lindjepa`, `midjepa`, `svreg`, `lenepa`; +0.072 to +0.087) are not robust either: their intervals start between -0.089 and -0.029.
4. **Training helps the default score in 64 of the 74 tests (B) and hurts in none; for the default version on the multivariate series it is not separated from no training.** Seed 42 alone gives 70. All six changes go from "training helps" to "not separated". On the multivariate set: `lejepa` (+0.004; better on 100 series, worse on 93), `kerjepa` (+0.004), `lpjepa` (+0.009), `scjepa` (+0.010) and `cfjepa` (+0.016, after +0.050 with seed 42). On the univariate set: `svreg` (+0.004). With `hepa`, `midjepa`, `lenepa` and `harjepa`, which seed 42 did not separate either, nine versions show no gain of training on the multivariate series that can be separated. On the univariate set every version but `svreg` gains, the default by 0.029. 61 of the 64 gains are robust to sources.
5. **The order of the 37 versions holds on the multivariate set and less on the univariate one.** The rank correlation (Spearman) of the 37 means between seed 42 and the mean of the new seeds is 0.977 and 0.959; between the seeds 0 and 1 it is 0.978 and 0.908. On the multivariate set the same ten versions hold the first ten places with each seed, the first three in the same order (`straight`, `hepa`, `lindjepa`), and the same 16 versions are above the default with each seed. The mean of a version moves by 0.005 between the three seeds (median of the ranges) and at most by 0.043 (`tjepa`: 0.311, 0.354, 0.341). On the univariate set the median range is 0.012, 13 versions move by more than 0.02, and one version has the same place with all three seeds. Four versions are among the first five with each seed (`lindjepa`, `midjepa`, `svreg`, `lenepa`), and 15 are above the default with each.
6. **The sign of the difference to the default is the same with all three seeds for 34 of the 36 versions on the multivariate set and for 30 of 36 on the univariate one.** The exceptions are `tjepa` and `lenepa` (multivariate) and `lpjepa`, `cfjepa`, `ststjepa`, `hepa`, `dpc` and `scjepa` (univariate). All of these differences but those of `scjepa` are within 0.041 of zero with every seed. `scjepa` has 0.140, 0.111 and 0.277 on the univariate set: last of the 37 with two seeds and 15th with the third.
7. **The seed's effect on the univariate set is mostly YAHOO (not in the plan).** YAHOO has 259 of the 870 series. On them the mean of a version has a standard deviation over the three seeds of 0.017 (median of the 37 versions) and of up to 0.258; on the other 611 series it is 0.007 and at most 0.018. The rank correlation of the versions between the seeds 0 and 1 is 0.739 on YAHOO and 0.982 on the other 611 series. `scjepa` has 0.120, 0.052 and 0.530 on YAHOO, and its untrained network has 0.066, 0.047 and 0.304, so most of this is in the initial weights. `dpc` has 0.421, 0.268 and 0.331 there (untrained 0.121, 0.051, 0.080) and `sadl` 0.176, 0.280 and 0.211; the default has 0.215, 0.216 and 0.220. Sections 7.18 and 7.19 found that the leads on the 472 further series are leads on YAHOO and WSD; YAHOO is also where one seed says least.
8. **The three seeds together** (no test). On the multivariate set: `straight` 0.426, `hepa` 0.417, `lindjepa` 0.400, `sadl` 0.392, `lewm` 0.391; the default has 0.352 and place 17. On the univariate set: `lindjepa` 0.348, `midjepa` 0.347, `svreg` 0.343, `lenepa` 0.341, `sadl` 0.323; the default has 0.266 and place 19. `lenepa`, first on the univariate set with seed 42, is 5th and 4th with the new seeds; `sadl` goes from 9th with seed 42 to 5th over the three.
9. **The other two scores** (no test). On the univariate set `embed` and `combined` are above `pred` for all 37 versions with the new seeds, as with seed 42. The highest cell on the multivariate set is again `cfjepa` with `embed` (0.448, against 0.424 for `straight` with `pred`), and on the univariate set `tsjepa` with `embed` (0.483).

**What this means.**

* The readings that the earlier sections made with one seed stand as far as the seed is concerned: 45 of the 48 leads and deficits against the default hold with two other seeds, and none is reversed.
* Three statements of the earlier sections do not hold with the new seeds. `dpc` is not ahead of the default on the univariate set. The gain of training for the default version on the multivariate series (0.004) is not separated from zero. The gain of training for `cfjepa` on the multivariate series is a third of what seed 42 showed and not separated.
* A place on the univariate leaderboard that comes from one seed can be off by several places, mostly through YAHOO; four versions are among the first five with each seed. On the multivariate set one seed gives the first ten.
* The default version and the default score are unchanged, as the plan says.
* The limits. This section varies the seed and nothing else: the series, the constants and the budget are those of the earlier runs, all five lists had been used before, and what Section 8 says about selection, source datasets and the budget is unchanged. There are two new seeds and three in all. The planned tests use the mean of two seeds and the tests they are compared with use one seed, so the two do not have the same power. Fourteen of the 700 runs existed before the plan, and the two tests of `straight` in (A) had been read. Findings 7 to 9 are outside the plan. The small benchmarks were not run again.

Coverage: 37 versions trained and 33 networks with zero epochs, the seeds 0 and 1, five lists (1070 series), 700 runs of which 686 are new; every run has every series; series that failed once and were run again: 13; series left out: 0; largest GPU memory of a run 5,162 MiB (`tsjepa` on the multivariate OPPORTUNITY series). The seed's effect per version, the five lists, the other two scores, the nine measures and all 146 tests are in `results/tsb_seeds_tables.md`; the tests are also in `results/tsb_seeds_tests.csv`, the means in `results/tsb_seeds_means.csv` and the differences per source dataset in `results/tsb_seeds_sources.csv`.

#### The planned tests: counts

| tests | n | ahead | behind | not separated | mixed | ahead, robust to sources | behind, robust to sources |
|---|---|---|---|---|---|---|---|
| (A) multivariate (200 series) | 36 | 14 | 15 | 7 | 0 | 8 | 4 |
| (A) univariate (870 series) | 36 | 14 | 5 | 17 | 0 | 6 | 2 |

| tests | n | training helps | training hurts | not separated | mixed | training helps, robust to sources | training hurts, robust to sources |
|---|---|---|---|---|---|---|---|
| (B) multivariate (200 series) | 37 | 28 | 0 | 9 | 0 | 26 | 0 |
| (B) univariate (870 series) | 37 | 36 | 0 | 1 | 0 | 35 | 0 |

#### Are the readings of seed 42 repeated?

The same tests on seed 42 alone (rows) against the planned tests on the new seeds (columns).

| (A) multivariate (200 series): seed 42 \ new seeds | ahead | behind | not separated |
|---|---|---|---|
| ahead | 13 | 0 | 0 |
| behind | 0 | 13 | 1 |
| not separated | 1 | 2 | 6 |

Of the 27 leads and deficits of seed 42, 26 are repeated; of all 36 readings, 32.

| (A) univariate (870 series): seed 42 \ new seeds | ahead | behind | not separated |
|---|---|---|---|
| ahead | 14 | 0 | 1 |
| behind | 0 | 5 | 1 |
| mixed | 0 | 0 | 1 |
| not separated | 0 | 0 | 14 |

Of the 21 leads and deficits of seed 42, 19 are repeated; of all 36 readings, 33.

| (B) multivariate (200 series): seed 42 \ new seeds | not separated | training helps |
|---|---|---|
| not separated | 4 | 0 |
| training helps | 5 | 28 |

Of the 33 leads and deficits of seed 42, 28 are repeated; of all 37 readings, 32.

| (B) univariate (870 series): seed 42 \ new seeds | not separated | training helps |
|---|---|---|
| training helps | 1 | 36 |

Of the 37 leads and deficits of seed 42, 36 are repeated; of all 37 readings, 36.

Readings that changed:

| test | version | set | difference, seed 42 | reading, seed 42 | difference, new seeds | reading, new seeds |
|---|---|---|---|---|---|---|
| A | `tsjepa` | M | -0.018 | not separated | -0.015 | behind |
| A | `phijepa` | M | -0.044 | not separated | -0.060 | behind |
| A | `harjepa` | M | -0.005 | behind | -0.004 | not separated |
| A | `scorejepa` | M | +0.011 | not separated | +0.009 | ahead |
| A | `vjepa21` | U | -0.059 | behind | -0.050 | not separated |
| A | `kerjepa` | U | +0.001 | mixed | +0.002 | not separated |
| A | `dpc` | U | +0.037 | ahead | -0.009 | not separated |
| B | `lejepa` | M | +0.005 | training helps | +0.004 | not separated |
| B | `kerjepa` | M | +0.004 | training helps | +0.004 | not separated |
| B | `lpjepa` | M | +0.008 | training helps | +0.009 | not separated |
| B | `cfjepa` | M | +0.050 | training helps | +0.016 | not separated |
| B | `scjepa` | M | +0.015 | training helps | +0.010 | not separated |
| B | `svreg` | U | +0.007 | training helps | +0.004 | not separated |

#### The order of the 37 versions between seeds

| set | between | versions | Spearman | Kendall | largest change of a mean | largest change of a place |
|---|---|---|---|---|---|---|
| multivariate (200 series) | seed 42 and the mean of the new seeds | 37 | 0.977 | 0.910 | 0.036 | 7 |
| multivariate (200 series) | seed 42 and seed 0 | 37 | 0.978 | 0.907 | 0.043 | 6 |
| multivariate (200 series) | seed 42 and seed 1 | 37 | 0.968 | 0.889 | 0.033 | 10 |
| multivariate (200 series) | seed 0 and seed 1 | 37 | 0.978 | 0.904 | 0.020 | 7 |
| univariate (870 series) | seed 42 and the mean of the new seeds | 37 | 0.959 | 0.853 | 0.054 | 13 |
| univariate (870 series) | seed 42 and seed 0 | 37 | 0.947 | 0.844 | 0.054 | 15 |
| univariate (870 series) | seed 42 and seed 1 | 37 | 0.894 | 0.778 | 0.137 | 22 |
| univariate (870 series) | seed 0 and seed 1 | 37 | 0.908 | 0.790 | 0.166 | 22 |

#### Leaderboard, multivariate (200 series)

Mean VUS-PR with each seed and over the three seeds; place by the mean of the three seeds and with each seed alone; (A) and (B) are the readings of the planned tests on the seeds 0 and 1. The difference of (A) is to the default version, with the interval over sources; * marks a difference that is robust to sources.

| version | seed 42 | seed 0 | seed 1 | three seeds | range | place | place, seed 42 | place, seed 0 | place, seed 1 | untrained, new seeds | (A) difference | (A) | (B) gain | (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `straight` | 0.429 | 0.424 | 0.425 | 0.426 | 0.005 | 1 | 1 | 1 | 1 | 0.361 | +0.072 [+0.017, +0.145]* | ahead | +0.063 | training helps |
| `hepa` | 0.421 | 0.414 | 0.415 | 0.417 | 0.007 | 2 | 2 | 2 | 2 | 0.394 | +0.062 [-0.005, +0.130] | ahead | +0.020 | not separated |
| `lindjepa` | 0.401 | 0.396 | 0.403 | 0.400 | 0.006 | 3 | 3 | 3 | 3 | 0.358 | +0.047 [+0.016, +0.079]* | ahead | +0.041 | training helps |
| `sadl` | 0.393 | 0.395 | 0.388 | 0.392 | 0.006 | 4 | 4 | 4 | 6 | 0.341 | +0.039 [-0.006, +0.086] | ahead | +0.050 | training helps |
| `lewm` | 0.392 | 0.389 | 0.391 | 0.391 | 0.003 | 5 | 5 | 5 | 4 | 0.361 | +0.037 [+0.009, +0.067]* | ahead | +0.029 | training helps |
| `midjepa` | 0.391 | 0.387 | 0.390 | 0.389 | 0.004 | 6 | 6 | 6 | 5 | 0.391 | +0.036 [-0.022, +0.113] | not separated | -0.003 | not separated |
| `motionjepa` | 0.389 | 0.386 | 0.388 | 0.388 | 0.002 | 7 | 7 | 7 | 7 | 0.361 | +0.035 [+0.007, +0.064]* | ahead | +0.026 | training helps |
| `logcosh` | 0.388 | 0.383 | 0.383 | 0.385 | 0.005 | 8 | 8 | 8 | 9 | 0.361 | +0.031 [+0.006, +0.056]* | ahead | +0.022 | training helps |
| `svreg` | 0.385 | 0.380 | 0.384 | 0.383 | 0.005 | 9 | 9 | 10 | 8 | 0.352 | +0.030 [+0.003, +0.058]* | ahead | +0.030 | training helps |
| `subjepa` | 0.385 | 0.381 | 0.382 | 0.383 | 0.004 | 10 | 10 | 9 | 10 | 0.361 | +0.029 [+0.002, +0.056]* | ahead | +0.020 | training helps |
| `madjepa` | 0.365 | 0.364 | 0.364 | 0.365 | 0.001 | 11 | 11 | 11 | 11 | 0.349 | +0.012 [-0.003, +0.031] | ahead | +0.015 | training helps |
| `vicreg` | 0.363 | 0.364 | 0.363 | 0.363 | 0.001 | 12 | 12 | 12 | 12 | 0.348 | +0.011 [+0.002, +0.024]* | ahead | +0.015 | training helps |
| `scorejepa` | 0.363 | 0.360 | 0.362 | 0.362 | 0.002 | 13 | 13 | 13 | 13 | 0.346 | +0.009 [-0.000, +0.018] | ahead | +0.015 | training helps |
| `ststjepa` | 0.358 | 0.359 | 0.358 | 0.358 | 0.001 | 14 | 14 | 14 | 14 | 0.348 | +0.006 [-0.002, +0.016] | ahead | +0.010 | training helps |
| `lambdajepa` | 0.357 | 0.358 | 0.356 | 0.357 | 0.001 | 15 | 15 | 15 | 15 | 0.348 | +0.005 [-0.002, +0.011] | ahead | +0.009 | training helps |
| `lpjepa` | 0.356 | 0.357 | 0.356 | 0.356 | 0.001 | 16 | 16 | 16 | 16 | 0.348 | +0.004 [-0.004, +0.015] | not separated | +0.009 | not separated |
| `lejepa` | 0.352 | 0.353 | 0.352 | 0.352 | 0.001 | 17 | 17 | 18 | 18 | 0.348 | reference | reference | +0.004 | not separated |
| `kerjepa` | 0.351 | 0.353 | 0.351 | 0.352 | 0.001 | 18 | 18 | 20 | 19 | 0.348 | -0.000 [-0.002, +0.001] | not separated | +0.004 | not separated |
| `lenepa` | 0.348 | 0.353 | 0.355 | 0.352 | 0.007 | 19 | 19 | 19 | 17 | 0.350 | +0.001 [-0.037, +0.042] | not separated | +0.004 | not separated |
| `harjepa` | 0.347 | 0.349 | 0.348 | 0.348 | 0.002 | 20 | 20 | 21 | 20 | 0.348 | -0.004 [-0.013, +0.002] | not separated | +0.000 | not separated |
| `tsjepa` | 0.334 | 0.344 | 0.332 | 0.336 | 0.012 | 21 | 21 | 22 | 22 | 0.175 | -0.015 [-0.059, +0.022] | behind | +0.162 | training helps |
| `tjepa` | 0.311 | 0.354 | 0.341 | 0.335 | 0.043 | 22 | 22 | 17 | 21 | 0.153 | -0.005 [-0.081, +0.065] | not separated | +0.195 | training helps |
| `cjepa` | 0.301 | 0.307 | 0.303 | 0.304 | 0.006 | 23 | 27 | 23 | 26 | 0.140 | -0.047 [-0.128, +0.037] | behind | +0.165 | training helps |
| `variational` | 0.305 | 0.295 | 0.311 | 0.304 | 0.016 | 24 | 25 | 28 | 24 | 0.131 | -0.049 [-0.142, +0.038] | not separated | +0.172 | training helps |
| `sjepa` | 0.302 | 0.301 | 0.306 | 0.303 | 0.004 | 25 | 26 | 26 | 25 | 0.140 | -0.049 [-0.122, +0.028] | behind | +0.164 | training helps |
| `salt` | 0.310 | 0.302 | 0.289 | 0.300 | 0.021 | 26 | 23 | 25 | 31 | 0.126 | -0.057 [-0.139, +0.021] | behind | +0.170 | training helps |
| `phijepa` | 0.308 | 0.294 | 0.291 | 0.298 | 0.016 | 27 | 24 | 29 | 30 | 0.111 | -0.060 [-0.144, +0.025] | behind | +0.182 | training helps |
| `hitsjepa` | 0.289 | 0.304 | 0.296 | 0.297 | 0.015 | 28 | 30 | 24 | 28 | 0.141 | -0.052 [-0.096, -0.008]* | behind | +0.159 | training helps |
| `ijepa` | 0.295 | 0.297 | 0.295 | 0.296 | 0.002 | 29 | 29 | 27 | 29 | 0.140 | -0.057 [-0.137, +0.029] | behind | +0.156 | training helps |
| `gmmjepa` | 0.279 | 0.293 | 0.312 | 0.294 | 0.033 | 30 | 33 | 30 | 23 | 0.140 | -0.050 [-0.120, +0.022] | behind | +0.162 | training helps |
| `vjepa` | 0.286 | 0.280 | 0.300 | 0.288 | 0.020 | 31 | 32 | 31 | 27 | 0.140 | -0.063 [-0.142, +0.014] | behind | +0.150 | training helps |
| `rejepa` | 0.286 | 0.274 | 0.286 | 0.282 | 0.012 | 32 | 31 | 33 | 32 | 0.146 | -0.072 [-0.120, -0.026]* | behind | +0.134 | training helps |
| `vjepa21` | 0.297 | 0.261 | 0.281 | 0.280 | 0.036 | 33 | 28 | 34 | 33 | 0.146 | -0.082 [-0.170, +0.003] | behind | +0.125 | training helps |
| `njepa` | 0.274 | 0.276 | 0.274 | 0.275 | 0.002 | 34 | 34 | 32 | 34 | 0.140 | -0.078 [-0.137, -0.019]* | behind | +0.135 | training helps |
| `cfjepa` | 0.265 | 0.248 | 0.245 | 0.253 | 0.019 | 35 | 35 | 35 | 35 | 0.230 | -0.106 [-0.286, +0.028] | behind | +0.016 | not separated |
| `dpc` | 0.218 | 0.218 | 0.222 | 0.219 | 0.005 | 36 | 36 | 36 | 36 | 0.145 | -0.133 [-0.298, +0.003] | behind | +0.075 | training helps |
| `scjepa` | 0.128 | 0.130 | 0.133 | 0.130 | 0.005 | 37 | 37 | 37 | 37 | 0.121 | -0.221 [-0.413, -0.061]* | behind | +0.010 | not separated |

#### Leaderboard, univariate (870 series)

Mean VUS-PR with each seed and over the three seeds; place by the mean of the three seeds and with each seed alone; (A) and (B) are the readings of the planned tests on the seeds 0 and 1. The difference of (A) is to the default version, with the interval over sources; * marks a difference that is robust to sources.

| version | seed 42 | seed 0 | seed 1 | three seeds | range | place | place, seed 42 | place, seed 0 | place, seed 1 | untrained, new seeds | (A) difference | (A) | (B) gain | (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lindjepa` | 0.338 | 0.355 | 0.351 | 0.348 | 0.017 | 1 | 2 | 2 | 1 | 0.303 | +0.087 [-0.029, +0.154] | ahead | +0.050 | training helps |
| `midjepa` | 0.335 | 0.359 | 0.346 | 0.347 | 0.024 | 2 | 3 | 1 | 3 | 0.305 | +0.086 [-0.056, +0.173] | ahead | +0.047 | training helps |
| `svreg` | 0.330 | 0.349 | 0.350 | 0.343 | 0.020 | 3 | 4 | 4 | 2 | 0.345 | +0.083 [-0.064, +0.168] | ahead | +0.004 | not separated |
| `lenepa` | 0.348 | 0.341 | 0.336 | 0.341 | 0.012 | 4 | 1 | 5 | 4 | 0.295 | +0.072 [-0.089, +0.155] | ahead | +0.044 | training helps |
| `sadl` | 0.303 | 0.351 | 0.316 | 0.323 | 0.048 | 5 | 9 | 3 | 6 | 0.187 | +0.067 [+0.009, +0.115]* | ahead | +0.146 | training helps |
| `vicreg` | 0.322 | 0.321 | 0.324 | 0.322 | 0.003 | 6 | 5 | 7 | 5 | 0.238 | +0.056 [+0.012, +0.141]* | ahead | +0.085 | training helps |
| `straight` | 0.308 | 0.329 | 0.303 | 0.313 | 0.026 | 7 | 7 | 6 | 7 | 0.238 | +0.050 [+0.018, +0.096]* | ahead | +0.079 | training helps |
| `scorejepa` | 0.309 | 0.313 | 0.302 | 0.308 | 0.011 | 8 | 6 | 11 | 8 | 0.242 | +0.042 [+0.000, +0.115]* | ahead | +0.065 | training helps |
| `lewm` | 0.296 | 0.319 | 0.295 | 0.304 | 0.024 | 9 | 10 | 9 | 11 | 0.238 | +0.041 [-0.001, +0.098] | ahead | +0.070 | training helps |
| `subjepa` | 0.292 | 0.320 | 0.289 | 0.300 | 0.031 | 10 | 13 | 8 | 14 | 0.238 | +0.038 [-0.002, +0.096] | ahead | +0.067 | training helps |
| `madjepa` | 0.296 | 0.303 | 0.296 | 0.298 | 0.008 | 11 | 11 | 13 | 10 | 0.242 | +0.033 [+0.010, +0.079]* | ahead | +0.058 | training helps |
| `motionjepa` | 0.287 | 0.314 | 0.292 | 0.297 | 0.027 | 12 | 15 | 10 | 12 | 0.238 | +0.037 [-0.003, +0.093] | ahead | +0.065 | training helps |
| `lambdajepa` | 0.295 | 0.298 | 0.297 | 0.297 | 0.003 | 13 | 12 | 14 | 9 | 0.238 | +0.032 [+0.002, +0.099]* | ahead | +0.060 | training helps |
| `logcosh` | 0.288 | 0.313 | 0.290 | 0.297 | 0.025 | 14 | 14 | 12 | 13 | 0.238 | +0.035 [-0.006, +0.091] | ahead | +0.064 | training helps |
| `dpc` | 0.304 | 0.250 | 0.264 | 0.273 | 0.054 | 15 | 8 | 23 | 20 | 0.081 | -0.009 [-0.174, +0.054] | not separated | +0.176 | training helps |
| `kerjepa` | 0.267 | 0.268 | 0.269 | 0.268 | 0.001 | 16 | 17 | 16 | 17 | 0.238 | +0.002 [-0.002, +0.010] | not separated | +0.031 | training helps |
| `lpjepa` | 0.262 | 0.271 | 0.268 | 0.267 | 0.009 | 17 | 19 | 15 | 18 | 0.239 | +0.004 [-0.022, +0.015] | not separated | +0.031 | training helps |
| `ststjepa` | 0.268 | 0.268 | 0.263 | 0.266 | 0.005 | 18 | 16 | 17 | 21 | 0.238 | -0.000 [-0.014, +0.016] | not separated | +0.028 | training helps |
| `lejepa` | 0.267 | 0.266 | 0.266 | 0.266 | 0.001 | 19 | 18 | 19 | 19 | 0.238 | reference | reference | +0.029 | training helps |
| `hepa` | 0.260 | 0.266 | 0.255 | 0.260 | 0.012 | 20 | 20 | 18 | 22 | 0.217 | -0.006 [-0.052, +0.064] | not separated | +0.043 | training helps |
| `cfjepa` | 0.241 | 0.252 | 0.274 | 0.256 | 0.033 | 21 | 24 | 21 | 16 | 0.158 | -0.003 [-0.067, +0.052] | not separated | +0.105 | training helps |
| `tjepa` | 0.254 | 0.261 | 0.236 | 0.250 | 0.025 | 22 | 21 | 20 | 25 | 0.081 | -0.018 [-0.074, +0.040] | not separated | +0.168 | training helps |
| `tsjepa` | 0.254 | 0.250 | 0.236 | 0.246 | 0.018 | 23 | 22 | 22 | 27 | 0.079 | -0.023 [-0.075, +0.041] | behind | +0.164 | training helps |
| `hitsjepa` | 0.240 | 0.249 | 0.236 | 0.242 | 0.013 | 24 | 25 | 24 | 26 | 0.091 | -0.024 [-0.092, +0.039] | not separated | +0.151 | training helps |
| `variational` | 0.249 | 0.243 | 0.231 | 0.241 | 0.018 | 25 | 23 | 25 | 28 | 0.077 | -0.029 [-0.121, +0.040] | not separated | +0.160 | training helps |
| `harjepa` | 0.238 | 0.238 | 0.240 | 0.239 | 0.002 | 26 | 26 | 26 | 24 | 0.238 | -0.027 [-0.064, -0.009]* | behind | +0.002 | training helps |
| `phijepa` | 0.228 | 0.234 | 0.251 | 0.238 | 0.023 | 27 | 28 | 27 | 23 | 0.089 | -0.024 [-0.103, +0.027] | not separated | +0.153 | training helps |
| `salt` | 0.233 | 0.224 | 0.225 | 0.228 | 0.009 | 28 | 27 | 32 | 30 | 0.077 | -0.041 [-0.121, +0.024] | not separated | +0.148 | training helps |
| `gmmjepa` | 0.220 | 0.231 | 0.228 | 0.227 | 0.011 | 29 | 31 | 28 | 29 | 0.089 | -0.036 [-0.117, +0.034] | not separated | +0.141 | training helps |
| `cjepa` | 0.224 | 0.231 | 0.225 | 0.226 | 0.007 | 30 | 29 | 29 | 31 | 0.089 | -0.038 [-0.117, +0.030] | not separated | +0.139 | training helps |
| `ijepa` | 0.222 | 0.229 | 0.224 | 0.225 | 0.007 | 31 | 30 | 30 | 32 | 0.089 | -0.040 [-0.113, +0.028] | not separated | +0.137 | training helps |
| `sjepa` | 0.219 | 0.229 | 0.220 | 0.223 | 0.009 | 32 | 32 | 31 | 33 | 0.091 | -0.042 [-0.120, +0.024] | not separated | +0.133 | training helps |
| `vjepa` | 0.212 | 0.216 | 0.215 | 0.215 | 0.004 | 33 | 33 | 33 | 35 | 0.089 | -0.050 [-0.123, +0.014] | not separated | +0.127 | training helps |
| `vjepa21` | 0.208 | 0.214 | 0.218 | 0.213 | 0.010 | 34 | 34 | 34 | 34 | 0.072 | -0.050 [-0.132, +0.005] | not separated | +0.144 | training helps |
| `njepa` | 0.206 | 0.210 | 0.207 | 0.208 | 0.004 | 35 | 35 | 35 | 36 | 0.089 | -0.058 [-0.123, +0.003] | behind | +0.120 | training helps |
| `rejepa` | 0.168 | 0.168 | 0.196 | 0.177 | 0.028 | 36 | 36 | 36 | 37 | 0.072 | -0.084 [-0.162, -0.022]* | behind | +0.110 | training helps |
| `scjepa` | 0.140 | 0.111 | 0.277 | 0.176 | 0.166 | 37 | 37 | 37 | 15 | 0.127 | -0.072 [-0.306, +0.016] | behind | +0.067 | training helps |
