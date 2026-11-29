#### What ran. Hours: the sum over the series of a set; ten runs shared four GPUs, and the first 183 series ran while the processors were oversubscribed, so the times are an upper bound.

| run | M: scored | M: failed | M: non-finite scores | M: hours to fit / to score | M: peak GPU memory (GB) | U: scored | U: failed | U: non-finite scores | U: hours to fit / to score | U: peak GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: defaults, trained | 200 of 200 | 0 | 0 | 0.61 / 0.34 | 0.6 | 870 of 870 | 0 | 0 | 1.31 / 0.49 | 0.4 |
| A0: defaults, untrained | 200 of 200 | 0 | 0 | 0.04 / 0.30 | 0.5 | 870 of 870 | 0 | 0 | 0.07 / 0.40 | 0.3 |
| B: `patch_len=50`, trained | 200 of 200 | 0 | 0 | 0.19 / 0.18 | 0.5 | 870 of 870 | 0 | 0 | 0.40 / 0.19 | 0.1 |
| B0: `patch_len=50`, untrained | 200 of 200 | 0 | 0 | 0.02 / 0.12 | 0.4 | 870 of 870 | 0 | 0 | 0.02 / 0.13 | 0.0 |
| stored default run (Sections 7.9 and 7.10), two scores |  |  |  | 0.58 / 0.28 |  |  |  |  | 1.29 / 0.46 |  |

#### Checks: scores that should be equal to stored ones

| check | set | series | largest difference in VUS-PR | series that differ by more than 0.001 |
|---|---|---|---|---|
| `pred` of run A against the stored run | multivariate | 200 | 0.0000 | 0 |
| `embed` of run A against the stored run | multivariate | 200 | 0.0000 | 0 |
| `window` of run A against the exploratory score of Section 7.15 | multivariate | 109 | 0.0032 | 4 |
| `pred` of run A against the stored run | univariate | 870 | 0.0000 | 0 |
| `embed` of run A against the stored run | univariate | 870 | 0.0000 | 0 |
| `window` of run A against the exploratory score of Section 7.15 | univariate | 217 | 0.0000 | 0 |

#### The 26 tests of the plan: VUS-PR, paired by series, two-sided Wilcoxon signed-rank, Holm over the 26; CI: bootstrap over series. Expected: what Section 7.15 led to expect, as written in the plan. Last column: the same difference on the series that were not in the sample of Section 7.15 (number of series; won / lost; p not corrected), marked where its sign is not that of the test.

|  | family | A | B | set | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading | expected | on the 744 series outside the sample |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | W: `window` | the default detector (`pred`) | multivariate | 200 | 0.472 / 0.352 | +0.120 [+0.087, +0.154] | 142 / 58 | <0.001 | <0.001 | A ahead | ahead | +0.028 (91; 55 / 36; p 0.326) |
| 2 | a | W: `window` | the default detector (`pred`) | univariate | 870 | 0.459 / 0.267 | +0.192 [+0.166, +0.217] | 622 / 241 | <0.001 | <0.001 | A ahead | ahead | +0.181 (653; 472 / 177; p <0.001) |
| 3 | a | MS: `multiscale` | the default detector (`pred`) | multivariate | 200 | 0.461 / 0.352 | +0.109 [+0.077, +0.141] | 141 / 59 | <0.001 | <0.001 | A ahead | ahead | +0.020 (91; 54 / 37; p 0.369) |
| 4 | a | MS: `multiscale` | the default detector (`pred`) | univariate | 870 | 0.478 / 0.267 | +0.211 [+0.186, +0.235] | 652 / 210 | <0.001 | <0.001 | A ahead | ahead | +0.201 (653; 495 / 153; p <0.001) |
| 5 | a | P50: `embed`, `patch_len=50` | the default detector (`pred`) | multivariate | 200 | 0.446 / 0.352 | +0.094 [+0.068, +0.120] | 143 / 57 | <0.001 | <0.001 | A ahead | ahead | +0.028 (91; 57 / 34; p 0.064) |
| 6 | a | P50: `embed`, `patch_len=50` | the default detector (`pred`) | univariate | 870 | 0.452 / 0.267 | +0.185 [+0.163, +0.207] | 641 / 223 | <0.001 | <0.001 | A ahead | ahead | +0.179 (653; 493 / 157; p <0.001) |
| 7 | b | W: `window` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.472 / 0.452 | +0.020 [-0.015, +0.055] | 94 / 106 | 0.558 | 1.000 | not separated | ahead in the mean | +0.005 (91; 38 / 53; p 0.707) |
| 8 | b | W: `window` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.459 / 0.404 | +0.054 [+0.038, +0.071] | 441 / 427 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.058 (653; 339 / 313; p <0.001) |
| 9 | b | MS: `multiscale` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.461 / 0.452 | +0.008 [-0.025, +0.042] | 84 / 116 | 0.512 | 1.000 | not separated |  | -0.003 (91; 36 / 55; p 0.610) **other sign** |
| 10 | b | MS: `multiscale` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.478 / 0.404 | +0.073 [+0.056, +0.092] | 468 / 400 | <0.001 | <0.001 | A ahead |  | +0.078 (653; 359 / 293; p <0.001) |
| 11 | b | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.446 / 0.452 | -0.007 [-0.038, +0.025] | 67 / 133 | <0.001 | 0.002 | A behind | ahead in the mean | +0.005 (91; 37 / 54; p 0.692) **other sign** |
| 12 | b | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.452 / 0.404 | +0.047 [+0.029, +0.067] | 457 / 411 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.056 (653; 357 / 295; p <0.001) |
| 13 | c | W: `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.472 / 0.440 | +0.032 [+0.013, +0.052] | 118 / 82 | <0.001 | 0.006 | A ahead | ahead in the mean | +0.025 (91; 51 / 40; p 0.146) |
| 14 | c | W: `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.459 / 0.408 | +0.051 [+0.033, +0.068] | 475 / 394 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.051 (653; 355 / 298; p <0.001) |
| 15 | c | MS: `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.461 / 0.440 | +0.021 [+0.003, +0.037] | 115 / 85 | 0.009 | 0.083 | not separated |  | +0.017 (91; 51 / 40; p 0.159) |
| 16 | c | MS: `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.478 / 0.408 | +0.070 [+0.053, +0.086] | 528 / 341 | <0.001 | <0.001 | A ahead |  | +0.071 (653; 399 / 254; p <0.001) |
| 17 | c | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.446 / 0.440 | +0.006 [-0.006, +0.018] | 97 / 103 | 0.720 | 1.000 | not separated | level | +0.025 (91; 54 / 37; p 0.014) |
| 18 | c | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.452 / 0.408 | +0.044 [+0.029, +0.059] | 493 / 376 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.048 (653; 379 / 274; p <0.001) |
| 19 | d | W: `window` | the same score, untrained | multivariate | 200 | 0.472 / 0.464 | +0.008 [+0.003, +0.013] | 107 / 84 | 0.013 | 0.105 | not separated | level | -0.003 (91; 37 / 51; p 0.184) **other sign** |
| 20 | d | W: `window` | the same score, untrained | univariate | 870 | 0.459 / 0.431 | +0.028 [+0.021, +0.035] | 467 / 331 | <0.001 | <0.001 | A ahead | ahead | +0.024 (653; 338 / 262; p <0.001) |
| 21 | d | MS: `multiscale` | the same score, untrained | multivariate | 200 | 0.461 / 0.455 | +0.006 [+0.002, +0.009] | 112 / 78 | 0.002 | 0.017 | A ahead |  | -0.003 (91; 40 / 48; p 0.454) **other sign** |
| 22 | d | MS: `multiscale` | the same score, untrained | univariate | 870 | 0.478 / 0.466 | +0.011 [+0.005, +0.018] | 413 / 372 | <0.001 | <0.001 | A ahead |  | +0.006 (653; 301 / 287; p 0.015) |
| 23 | d | P50: `embed`, `patch_len=50` | the same score, untrained | multivariate | 200 | 0.446 / 0.443 | +0.002 [-0.001, +0.005] | 108 / 88 | 0.172 | 0.858 | not separated |  | +0.000 (91; 49 / 41; p 0.095) |
| 24 | d | P50: `embed`, `patch_len=50` | the same score, untrained | univariate | 870 | 0.452 / 0.454 | -0.002 [-0.007, +0.002] | 393 / 383 | 0.922 | 1.000 | not separated |  | -0.003 (653; 290 / 292; p 0.417) |
| 25 | e | W: `window` | Gaussian on raw windows of 100 timestamps | multivariate | 200 | 0.472 / 0.465 | +0.007 [-0.030, +0.043] | 115 / 83 | 0.107 | 0.645 | not separated | ahead | -0.023 (91; 48 / 41; p 0.852) **other sign** |
| 26 | e | W: `window` | Gaussian on raw windows of 100 timestamps | univariate | 870 | 0.459 / 0.471 | -0.012 [-0.035, +0.010] | 379 / 439 | 0.031 | 0.219 | not separated | not ahead | -0.027 (653; 266 / 349; p <0.001) |

#### Tally of the readings per family

| family | A ahead | A behind | not separated |
|---|---|---|---|
| a: against the default detector (`pred`) | 6 | 0 | 0 |
| b: against PyOD `TimeSeriesOD` + `KNN` | 3 | 1 | 2 |
| c: against PyOD `TimeSeriesOD` + `AutoEncoder` | 4 | 0 | 2 |
| d: against the same score, untrained | 3 | 0 | 3 |
| e: against Gaussian on raw windows of 100 timestamps | 0 | 0 | 2 |

#### Mean VUS-PR per list and on the two pooled sets

| score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | all multivariate (200) | all univariate (870) |
|---|---|---|---|---|---|---|---|
| A: defaults, trained, `pred` | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 | 0.352 | 0.267 |
| A: defaults, trained, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 | 0.355 | 0.445 |
| A: defaults, trained, `combined` | 0.352 | 0.368 | 0.455 | 0.443 | 0.401 | 0.354 | 0.425 |
| A: defaults, trained, `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| A: defaults, trained, `multiscale` | 0.453 | 0.529 | 0.597 | 0.558 | 0.381 | 0.461 | 0.478 |
| A0: defaults, untrained, `pred` | 0.347 | 0.353 | 0.346 | 0.304 | 0.146 | 0.347 | 0.235 |
| A0: defaults, untrained, `embed` | 0.352 | 0.375 | 0.467 | 0.459 | 0.435 | 0.355 | 0.449 |
| A0: defaults, untrained, `combined` | 0.351 | 0.368 | 0.458 | 0.447 | 0.403 | 0.353 | 0.427 |
| A0: defaults, untrained, `window` | 0.458 | 0.523 | 0.553 | 0.503 | 0.333 | 0.464 | 0.431 |
| A0: defaults, untrained, `multiscale` | 0.448 | 0.520 | 0.582 | 0.542 | 0.373 | 0.455 | 0.466 |
| B: `patch_len=50`, trained, `pred` | 0.429 | 0.477 | 0.443 | 0.385 | 0.146 | 0.434 | 0.278 |
| B: `patch_len=50`, trained, `embed` | 0.438 | 0.516 | 0.560 | 0.516 | 0.365 | 0.446 | 0.452 |
| B: `patch_len=50`, trained, `combined` | 0.436 | 0.508 | 0.548 | 0.506 | 0.361 | 0.444 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.462 | 0.541 | 0.595 | 0.546 | 0.352 | 0.470 | 0.460 |
| B: `patch_len=50`, trained, `multiscale` | 0.458 | 0.534 | 0.594 | 0.547 | 0.384 | 0.466 | 0.478 |
| B0: `patch_len=50`, untrained, `pred` | 0.409 | 0.453 | 0.392 | 0.309 | 0.112 | 0.413 | 0.235 |
| B0: `patch_len=50`, untrained, `embed` | 0.435 | 0.517 | 0.559 | 0.515 | 0.370 | 0.443 | 0.454 |
| B0: `patch_len=50`, untrained, `combined` | 0.428 | 0.510 | 0.545 | 0.499 | 0.365 | 0.437 | 0.445 |
| B0: `patch_len=50`, untrained, `window` | 0.459 | 0.549 | 0.590 | 0.551 | 0.350 | 0.468 | 0.457 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.455 | 0.537 | 0.589 | 0.544 | 0.389 | 0.463 | 0.478 |
| default detector, `pred` (stored) | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 | 0.352 | 0.267 |
| default detector, `embed` (stored) | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 | 0.355 | 0.445 |
| PyOD `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 | 0.440 | 0.408 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.458 | 0.532 | 0.545 | 0.512 | 0.412 | 0.465 | 0.471 |

#### Mean VUS-PR by kind of series, multivariate series (ECG: SVDB, MITDB, LTDB)

| score | ECG (49) | other (151) | all (200) |
|---|---|---|---|
| A: defaults, trained, `pred` | 0.156 | 0.416 | 0.352 |
| A: defaults, trained, `embed` | 0.165 | 0.416 | 0.355 |
| A: defaults, trained, `combined` | 0.162 | 0.416 | 0.354 |
| A: defaults, trained, `window` | 0.508 | 0.460 | 0.472 |
| A: defaults, trained, `multiscale` | 0.479 | 0.455 | 0.461 |
| A0: defaults, untrained, `pred` | 0.142 | 0.414 | 0.347 |
| A0: defaults, untrained, `embed` | 0.167 | 0.416 | 0.355 |
| A0: defaults, untrained, `combined` | 0.159 | 0.416 | 0.353 |
| A0: defaults, untrained, `window` | 0.471 | 0.462 | 0.464 |
| A0: defaults, untrained, `multiscale` | 0.450 | 0.457 | 0.455 |
| B: `patch_len=50`, trained, `pred` | 0.358 | 0.459 | 0.434 |
| B: `patch_len=50`, trained, `embed` | 0.398 | 0.461 | 0.446 |
| B: `patch_len=50`, trained, `combined` | 0.391 | 0.461 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.524 | 0.452 | 0.470 |
| B: `patch_len=50`, trained, `multiscale` | 0.488 | 0.459 | 0.466 |
| B0: `patch_len=50`, untrained, `pred` | 0.282 | 0.456 | 0.413 |
| B0: `patch_len=50`, untrained, `embed` | 0.391 | 0.460 | 0.443 |
| B0: `patch_len=50`, untrained, `combined` | 0.367 | 0.459 | 0.437 |
| B0: `patch_len=50`, untrained, `window` | 0.516 | 0.452 | 0.468 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.478 | 0.458 | 0.463 |
| default detector, `pred` (stored) | 0.156 | 0.416 | 0.352 |
| default detector, `embed` (stored) | 0.165 | 0.416 | 0.355 |
| PyOD `TimeSeriesOD` + `KNN` | 0.497 | 0.438 | 0.452 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.444 | 0.439 | 0.440 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.151 | 0.412 | 0.348 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.444 | 0.472 | 0.465 |

#### Mean VUS-PR by kind of series, univariate series (ECG: SVDB, MITDB, LTDB)

| score | ECG (37) | UCR (228) | YAHOO (259) | other (346) | all (870) |
|---|---|---|---|---|---|
| A: defaults, trained, `pred` | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| A: defaults, trained, `embed` | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| A: defaults, trained, `combined` | 0.159 | 0.068 | 0.552 | 0.594 | 0.425 |
| A: defaults, trained, `window` | 0.579 | 0.450 | 0.279 | 0.586 | 0.459 |
| A: defaults, trained, `multiscale` | 0.542 | 0.383 | 0.332 | 0.642 | 0.478 |
| A0: defaults, untrained, `pred` | 0.158 | 0.028 | 0.203 | 0.404 | 0.235 |
| A0: defaults, untrained, `embed` | 0.151 | 0.097 | 0.601 | 0.599 | 0.449 |
| A0: defaults, untrained, `combined` | 0.155 | 0.071 | 0.554 | 0.597 | 0.427 |
| A0: defaults, untrained, `window` | 0.486 | 0.414 | 0.287 | 0.543 | 0.431 |
| A0: defaults, untrained, `multiscale` | 0.457 | 0.351 | 0.350 | 0.630 | 0.466 |
| B: `patch_len=50`, trained, `pred` | 0.366 | 0.086 | 0.145 | 0.495 | 0.278 |
| B: `patch_len=50`, trained, `embed` | 0.421 | 0.304 | 0.364 | 0.618 | 0.452 |
| B: `patch_len=50`, trained, `combined` | 0.401 | 0.284 | 0.364 | 0.614 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.590 | 0.426 | 0.271 | 0.610 | 0.460 |
| B: `patch_len=50`, trained, `multiscale` | 0.575 | 0.371 | 0.364 | 0.622 | 0.478 |
| B0: `patch_len=50`, untrained, `pred` | 0.306 | 0.063 | 0.130 | 0.420 | 0.235 |
| B0: `patch_len=50`, untrained, `embed` | 0.407 | 0.303 | 0.377 | 0.616 | 0.454 |
| B0: `patch_len=50`, untrained, `combined` | 0.373 | 0.281 | 0.377 | 0.611 | 0.445 |
| B0: `patch_len=50`, untrained, `window` | 0.577 | 0.418 | 0.279 | 0.604 | 0.457 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.563 | 0.366 | 0.377 | 0.619 | 0.478 |
| default detector, `pred` (stored) | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| default detector, `embed` (stored) | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| PyOD `TimeSeriesOD` + `KNN` | 0.554 | 0.414 | 0.158 | 0.566 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.493 | 0.283 | 0.298 | 0.564 | 0.408 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.128 | 0.125 | 0.812 | 0.574 | 0.508 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.295 | 0.300 | 0.502 | 0.580 | 0.471 |

#### Not a test: `multiscale` against its two parts, run A. Mean difference in VUS-PR, in brackets the series won / lost.

| set | `multiscale` minus | all | ECG | UCR | YAHOO | other |
|---|---|---|---|---|---|---|
| multivariate | `window` | -0.011 (87 / 94) | -0.029 (18 / 31) |  |  | -0.006 (69 / 63) |
| multivariate | `embed` | +0.106 (140 / 60) | +0.314 (48 / 1) |  |  | +0.038 (92 / 59) |
| univariate | `window` | +0.019 (451 / 342) | -0.037 (10 / 27) | -0.067 (47 / 167) | +0.053 (174 / 61) | +0.056 (220 / 87) |
| univariate | `embed` | +0.033 (458 / 377) | +0.392 (34 / 3) | +0.295 (215 / 13) | -0.269 (17 / 220) | +0.047 (192 / 141) |

#### All nine measures, multivariate series (200), sorted by VUS-PR: the three candidates, four rows of earlier sections and the PyOD detectors of Section 7.14 that scored every series. Among those 12 PyOD detectors and itself: W number 1, MS number 1, P50 number 2 of 13.

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| **W: `window`** | 0.472 | 0.792 | 0.445 | 0.778 | 0.492 | 0.574 | 0.518 | 0.470 | 0.838 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.465 | 0.778 | 0.429 | 0.756 | 0.475 | 0.598 | 0.518 | 0.450 | 0.841 |
| **MS: `multiscale`** | 0.461 | 0.791 | 0.431 | 0.774 | 0.479 | 0.585 | 0.518 | 0.453 | 0.837 |
| PyOD `TimeSeriesOD` + `KNN` | 0.452 | 0.769 | 0.418 | 0.747 | 0.470 | 0.577 | 0.515 | 0.470 | 0.848 |
| **P50: `embed`, `patch_len=50`** | 0.446 | 0.771 | 0.416 | 0.748 | 0.463 | 0.592 | 0.531 | 0.431 | 0.834 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.440 | 0.764 | 0.400 | 0.745 | 0.460 | 0.553 | 0.494 | 0.409 | 0.833 |
| PyOD `TimeSeriesOD` + `LOF` | 0.423 | 0.774 | 0.384 | 0.755 | 0.440 | 0.569 | 0.498 | 0.409 | 0.839 |
| PyOD `TimeSeriesOD` + `COPOD` | 0.413 | 0.762 | 0.381 | 0.741 | 0.436 | 0.596 | 0.497 | 0.420 | 0.825 |
| PyOD `TimeSeriesOD` + `PCA` | 0.408 | 0.725 | 0.376 | 0.703 | 0.430 | 0.537 | 0.475 | 0.424 | 0.825 |
| PyOD `TimeSeriesOD` + `ECOD` | 0.406 | 0.766 | 0.376 | 0.744 | 0.430 | 0.616 | 0.503 | 0.403 | 0.830 |
| PyOD `TimeSeriesOD` + `HBOS` | 0.361 | 0.734 | 0.328 | 0.711 | 0.381 | 0.555 | 0.460 | 0.381 | 0.812 |
| default detector, `embed` (stored) | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| PyOD `TimeSeriesOD` + `IForest` | 0.353 | 0.715 | 0.323 | 0.687 | 0.373 | 0.550 | 0.453 | 0.376 | 0.805 |
| default detector, `pred` (stored) | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| PyOD `LSTMAD` | 0.329 | 0.740 | 0.295 | 0.685 | 0.359 | 0.673 | 0.582 | 0.341 | 0.858 |
| PyOD `AnomalyTransformer` | 0.254 | 0.704 | 0.210 | 0.630 | 0.270 | 0.643 | 0.452 | 0.176 | 0.810 |
| PyOD `SpectralResidual` | 0.237 | 0.709 | 0.229 | 0.667 | 0.285 | 0.906 | 0.508 | 0.264 | 0.813 |
| PyOD `SAND` | 0.226 | 0.655 | 0.174 | 0.605 | 0.244 | 0.448 | 0.304 | 0.196 | 0.775 |

Highest per measure: VUS-PR W: `window`; VUS-ROC W: `window`; AUC-PR W: `window`; AUC-ROC W: `window`; Standard-F1 W: `window`; PA-F1 PyOD `SpectralResidual`; Event-based-F1 PyOD `LSTMAD`; R-based-F1 W: `window`; Affiliation-F PyOD `LSTMAD`.

#### All nine measures, univariate series (870), sorted by VUS-PR: the three candidates, four rows of earlier sections and the PyOD detectors of Section 7.14 that scored every series. Among those 13 PyOD detectors and itself: W number 1, MS number 1, P50 number 1 of 14.

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.508 | 0.841 | 0.446 | 0.802 | 0.486 | 0.703 | 0.611 | 0.504 | 0.908 |
| **MS: `multiscale`** | 0.478 | 0.866 | 0.453 | 0.853 | 0.487 | 0.615 | 0.555 | 0.515 | 0.879 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.471 | 0.844 | 0.417 | 0.824 | 0.463 | 0.523 | 0.471 | 0.483 | 0.886 |
| **W: `window`** | 0.459 | 0.856 | 0.429 | 0.845 | 0.467 | 0.554 | 0.504 | 0.490 | 0.876 |
| **P50: `embed`, `patch_len=50`** | 0.452 | 0.853 | 0.404 | 0.835 | 0.444 | 0.570 | 0.511 | 0.489 | 0.879 |
| default detector, `embed` (stored) | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.408 | 0.839 | 0.278 | 0.818 | 0.343 | 0.435 | 0.386 | 0.328 | 0.876 |
| PyOD `TimeSeriesOD` + `KNN` | 0.404 | 0.846 | 0.315 | 0.828 | 0.374 | 0.456 | 0.415 | 0.356 | 0.882 |
| PyOD `LSTMAD` | 0.389 | 0.847 | 0.426 | 0.795 | 0.476 | 0.847 | 0.737 | 0.483 | 0.927 |
| PyOD `TimeSeriesOD` + `LOF` | 0.372 | 0.834 | 0.280 | 0.818 | 0.345 | 0.443 | 0.388 | 0.324 | 0.867 |
| PyOD `SpectralResidual` | 0.366 | 0.836 | 0.398 | 0.784 | 0.452 | 0.871 | 0.703 | 0.480 | 0.898 |
| default detector, `pred` (stored) | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| PyOD `TimeSeriesOD` + `PCA` | 0.245 | 0.694 | 0.205 | 0.662 | 0.244 | 0.303 | 0.266 | 0.234 | 0.801 |
| PyOD `KShape` | 0.224 | 0.741 | 0.115 | 0.688 | 0.167 | 0.271 | 0.204 | 0.153 | 0.804 |
| PyOD `TimeSeriesOD` + `COPOD` | 0.222 | 0.679 | 0.182 | 0.648 | 0.216 | 0.287 | 0.249 | 0.221 | 0.782 |
| PyOD `TimeSeriesOD` + `IForest` | 0.217 | 0.715 | 0.174 | 0.687 | 0.212 | 0.283 | 0.239 | 0.205 | 0.791 |
| PyOD `TimeSeriesOD` + `ECOD` | 0.208 | 0.664 | 0.174 | 0.633 | 0.211 | 0.288 | 0.240 | 0.206 | 0.776 |
| PyOD `TimeSeriesOD` + `HBOS` | 0.199 | 0.676 | 0.159 | 0.644 | 0.196 | 0.256 | 0.215 | 0.185 | 0.776 |
| PyOD `SAND` | 0.189 | 0.691 | 0.097 | 0.631 | 0.146 | 0.257 | 0.182 | 0.139 | 0.785 |
| PyOD `AnomalyTransformer` | 0.168 | 0.739 | 0.141 | 0.639 | 0.198 | 0.561 | 0.377 | 0.191 | 0.806 |

Highest per measure: VUS-PR no network: raw patches of 10, Gaussian (Section 7.9); VUS-ROC MS: `multiscale`; AUC-PR MS: `multiscale`; AUC-ROC MS: `multiscale`; Standard-F1 MS: `multiscale`; PA-F1 PyOD `SpectralResidual`; Event-based-F1 PyOD `LSTMAD`; R-based-F1 MS: `multiscale`; Affiliation-F PyOD `LSTMAD`.
