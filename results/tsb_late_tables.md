Coverage: the four versions trained, `apjepa` and `phasejepa` with zero epochs, and `phasejepa` with the paper's score trained and with zero epochs, with the seeds 42, 0 and 1 on 5 lists (1070 series), 120 runs; every run has every series; series with an error: 0; fitting and scoring took 23.8 hours in all; largest GPU memory of a run 1.0 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa`, `lewm` and `subjepa` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The two readings of `phasejepa` are one network after the same training, fitted in two runs: over all series and the three seeds their `embed` measures differ by at most 0.0000

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| subjepa | `pred` | 0.380 / 0.369 | 0.426 / 0.391 | 0.397 / 0.309 | 0.401 / 0.304 | 0.203 / 0.143 | 0.385 / 0.371 | 0.292 / 0.219 |
| subjepa | `embed` | 0.364 / 0.366 | 0.385 / 0.388 | 0.466 / 0.472 | 0.433 / 0.437 | 0.438 / 0.442 | 0.367 / 0.368 | 0.449 / 0.454 |
| subjepa | `combined` | 0.381 / 0.373 | 0.403 / 0.396 | 0.482 / 0.473 | 0.450 / 0.439 | 0.440 / 0.436 | 0.383 / 0.376 | 0.457 / 0.451 |
| rewm | `pred` | 0.380 / 0.369 | 0.430 / 0.391 | 0.383 / 0.309 | 0.392 / 0.304 | 0.205 / 0.143 | 0.385 / 0.371 | 0.287 / 0.219 |
| rewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.448 / 0.454 |
| rewm | `combined` | 0.383 / 0.373 | 0.406 / 0.396 | 0.481 / 0.473 | 0.451 / 0.439 | 0.438 / 0.436 | 0.385 / 0.376 | 0.456 / 0.451 |
| migreg | `pred` | 0.386 / 0.369 | 0.442 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.211 / 0.143 | 0.392 / 0.371 | 0.295 / 0.219 |
| migreg | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.465 / 0.472 | 0.433 / 0.437 | 0.438 / 0.442 | 0.367 / 0.368 | 0.448 / 0.454 |
| migreg | `combined` | 0.385 / 0.373 | 0.415 / 0.396 | 0.486 / 0.473 | 0.455 / 0.439 | 0.443 / 0.436 | 0.388 / 0.376 | 0.461 / 0.451 |
| apjepa | `pred` | 0.370 / 0.367 | 0.382 / 0.368 | 0.413 / 0.383 | 0.413 / 0.377 | 0.340 / 0.320 | 0.371 / 0.367 | 0.373 / 0.348 |
| apjepa | `embed` | 0.363 / 0.366 | 0.385 / 0.388 | 0.473 / 0.472 | 0.456 / 0.437 | 0.443 / 0.442 | 0.365 / 0.368 | 0.455 / 0.454 |
| apjepa | `combined` | 0.371 / 0.373 | 0.387 / 0.387 | 0.472 / 0.472 | 0.443 / 0.443 | 0.443 / 0.442 | 0.373 / 0.375 | 0.455 / 0.454 |
| phasejepa | `pred` | 0.376 / 0.377 | 0.444 / 0.410 | 0.360 / 0.361 | 0.314 / 0.310 | 0.127 / 0.118 | 0.382 / 0.381 | 0.231 / 0.226 |
| phasejepa | `embed` | 0.361 / 0.362 | 0.389 / 0.391 | 0.426 / 0.446 | 0.408 / 0.436 | 0.358 / 0.361 | 0.364 / 0.365 | 0.388 / 0.399 |
| phasejepa | `combined` | 0.386 / 0.380 | 0.429 / 0.414 | 0.446 / 0.457 | 0.437 / 0.445 | 0.354 / 0.355 | 0.391 / 0.384 | 0.396 / 0.401 |
| phasejepa [paper] | `pred` | 0.380 / 0.371 | 0.431 / 0.397 | 0.372 / 0.357 | 0.314 / 0.322 | 0.127 / 0.133 | 0.385 / 0.374 | 0.236 / 0.234 |
| phasejepa [paper] | `embed` | 0.361 / 0.362 | 0.389 / 0.391 | 0.426 / 0.446 | 0.408 / 0.436 | 0.358 / 0.361 | 0.364 / 0.365 | 0.388 / 0.399 |
| phasejepa [paper] | `combined` | 0.382 / 0.379 | 0.426 / 0.407 | 0.442 / 0.454 | 0.431 / 0.441 | 0.351 / 0.354 | 0.387 / 0.381 | 0.392 / 0.399 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 85 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 85)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `rewm` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | not separated | 4 not separated, 1 ahead |
| `migreg` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `apjepa` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `phasejepa` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `phasejepa [paper]` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | behind | 3 not separated, 1 ahead, 1 behind |
| `rewm` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `migreg` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `apjepa` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `phasejepa` | B | its zero-epoch control | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `phasejepa [paper]` | B | its zero-epoch control | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `rewm` | C | `lewm`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `migreg` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `apjepa` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `phasejepa` | C | `lewm`, trained | not separated | not separated | behind | not separated | behind | 3 not separated, 2 behind |
| `phasejepa [paper]` | C | `lewm`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `migreg` | C' | `subjepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `phasejepa [paper]` | D | the default score of `phasejepa`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |

#### Seed 42: the 85 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 85) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | M-Eva | 180 | 0.380 / 0.351 | +0.030 [+0.019, +0.041] | 129 / 51 | <0.001 | <0.001 | ahead |
| 2 | A | `rewm` | the default version `lejepa`, trained | M-Tuning | 20 | 0.430 / 0.363 | +0.067 [+0.029, +0.109] | 16 / 4 | 0.002 | 0.111 | not separated |
| 3 | A | `rewm` | the default version `lejepa`, trained | U-Eva | 350 | 0.383 / 0.378 | +0.005 [-0.016, +0.026] | 193 / 152 | 0.038 | 1.000 | not separated |
| 4 | A | `rewm` | the default version `lejepa`, trained | U-Tuning | 48 | 0.392 / 0.337 | +0.056 [+0.013, +0.104] | 31 / 16 | 0.021 | 0.894 | not separated |
| 5 | A | `rewm` | the default version `lejepa`, trained | U-Rest | 472 | 0.205 / 0.177 | +0.027 [+0.011, +0.045] | 270 / 198 | 0.004 | 0.196 | not separated |
| 6 | A | `migreg` | the default version `lejepa`, trained | M-Eva | 180 | 0.386 / 0.351 | +0.035 [+0.023, +0.048] | 129 / 51 | <0.001 | <0.001 | ahead |
| 7 | A | `migreg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.442 / 0.363 | +0.079 [+0.034, +0.130] | 17 / 3 | 0.001 | 0.063 | not separated |
| 8 | A | `migreg` | the default version `lejepa`, trained | U-Eva | 350 | 0.394 / 0.378 | +0.016 [-0.005, +0.037] | 202 / 143 | 0.001 | 0.079 | not separated |
| 9 | A | `migreg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.398 / 0.337 | +0.061 [+0.020, +0.109] | 34 / 14 | 0.004 | 0.211 | not separated |
| 10 | A | `migreg` | the default version `lejepa`, trained | U-Rest | 472 | 0.211 / 0.177 | +0.034 [+0.017, +0.052] | 278 / 190 | <0.001 | 0.006 | ahead |
| 11 | A | `apjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.370 / 0.351 | +0.019 [+0.009, +0.030] | 114 / 66 | <0.001 | <0.001 | ahead |
| 12 | A | `apjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.382 / 0.363 | +0.019 [-0.001, +0.041] | 13 / 7 | 0.143 | 1.000 | not separated |
| 13 | A | `apjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.413 / 0.378 | +0.034 [+0.006, +0.063] | 187 / 161 | 0.010 | 0.468 | not separated |
| 14 | A | `apjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.413 / 0.337 | +0.076 [+0.011, +0.149] | 29 / 17 | 0.018 | 0.793 | not separated |
| 15 | A | `apjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.340 / 0.177 | +0.163 [+0.133, +0.195] | 309 / 158 | <0.001 | <0.001 | ahead |
| 16 | A | `phasejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.376 / 0.351 | +0.025 [+0.004, +0.044] | 98 / 82 | 0.014 | 0.672 | not separated |
| 17 | A | `phasejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.444 / 0.363 | +0.081 [+0.021, +0.156] | 11 / 9 | 0.133 | 1.000 | not separated |
| 18 | A | `phasejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.360 / 0.378 | -0.018 [-0.041, +0.006] | 183 / 163 | 0.438 | 1.000 | not separated |
| 19 | A | `phasejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.314 / 0.337 | -0.023 [-0.091, +0.040] | 24 / 24 | 0.899 | 1.000 | not separated |
| 20 | A | `phasejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.127 / 0.177 | -0.050 [-0.066, -0.034] | 164 / 306 | <0.001 | <0.001 | behind |
| 21 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M-Eva | 180 | 0.380 / 0.351 | +0.029 [+0.015, +0.044] | 108 / 72 | <0.001 | 0.006 | ahead |
| 22 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.431 / 0.363 | +0.068 [+0.012, +0.143] | 10 / 10 | 0.245 | 1.000 | not separated |
| 23 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Eva | 350 | 0.372 / 0.378 | -0.006 [-0.027, +0.014] | 180 / 166 | 0.173 | 1.000 | not separated |
| 24 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.314 / 0.337 | -0.023 [-0.085, +0.032] | 20 / 27 | 0.727 | 1.000 | not separated |
| 25 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Rest | 472 | 0.127 / 0.177 | -0.050 [-0.065, -0.035] | 144 / 325 | <0.001 | <0.001 | behind |
| 26 | B | `rewm` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.380 / 0.369 | +0.012 [+0.002, +0.022] | 105 / 73 | 0.015 | 0.704 | not separated |
| 27 | B | `rewm` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.430 / 0.391 | +0.039 [+0.002, +0.083] | 14 / 6 | 0.105 | 1.000 | not separated |
| 28 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.383 / 0.309 | +0.075 [+0.052, +0.097] | 237 / 107 | <0.001 | <0.001 | training helps |
| 29 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.392 / 0.304 | +0.089 [+0.032, +0.155] | 26 / 21 | 0.024 | 0.942 | not separated |
| 30 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.205 / 0.143 | +0.061 [+0.043, +0.080] | 294 / 169 | <0.001 | <0.001 | training helps |
| 31 | B | `migreg` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.386 / 0.369 | +0.017 [+0.006, +0.030] | 110 / 68 | 0.002 | 0.101 | not separated |
| 32 | B | `migreg` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.442 / 0.391 | +0.051 [+0.005, +0.106] | 15 / 5 | 0.048 | 1.000 | not separated |
| 33 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.394 / 0.309 | +0.085 [+0.063, +0.109] | 237 / 106 | <0.001 | <0.001 | training helps |
| 34 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.398 / 0.304 | +0.094 [+0.039, +0.160] | 27 / 20 | 0.013 | 0.637 | not separated |
| 35 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.211 / 0.143 | +0.067 [+0.047, +0.088] | 296 / 168 | <0.001 | <0.001 | training helps |
| 36 | B | `apjepa` | its zero-epoch control | M-Eva | 180 | 0.370 / 0.367 | +0.003 [-0.004, +0.010] | 111 / 67 | 0.002 | 0.110 | not separated |
| 37 | B | `apjepa` | its zero-epoch control | M-Tuning | 20 | 0.382 / 0.368 | +0.015 [-0.013, +0.047] | 12 / 8 | 0.388 | 1.000 | not separated |
| 38 | B | `apjepa` | its zero-epoch control | U-Eva | 350 | 0.413 / 0.383 | +0.029 [+0.019, +0.041] | 222 / 115 | <0.001 | <0.001 | training helps |
| 39 | B | `apjepa` | its zero-epoch control | U-Tuning | 48 | 0.413 / 0.377 | +0.036 [+0.008, +0.075] | 30 / 15 | 0.018 | 0.788 | not separated |
| 40 | B | `apjepa` | its zero-epoch control | U-Rest | 472 | 0.340 / 0.320 | +0.021 [+0.014, +0.028] | 315 / 130 | <0.001 | <0.001 | training helps |
| 41 | B | `phasejepa` | its zero-epoch control | M-Eva | 180 | 0.376 / 0.377 | -0.002 [-0.017, +0.012] | 87 / 93 | 0.769 | 1.000 | not separated |
| 42 | B | `phasejepa` | its zero-epoch control | M-Tuning | 20 | 0.444 / 0.410 | +0.034 [-0.001, +0.074] | 12 / 8 | 0.330 | 1.000 | not separated |
| 43 | B | `phasejepa` | its zero-epoch control | U-Eva | 350 | 0.360 / 0.361 | -0.001 [-0.024, +0.022] | 179 / 163 | 0.285 | 1.000 | not separated |
| 44 | B | `phasejepa` | its zero-epoch control | U-Tuning | 48 | 0.314 / 0.310 | +0.004 [-0.060, +0.068] | 23 / 25 | 0.629 | 1.000 | not separated |
| 45 | B | `phasejepa` | its zero-epoch control | U-Rest | 472 | 0.127 / 0.118 | +0.009 [-0.003, +0.022] | 218 / 251 | 0.965 | 1.000 | not separated |
| 46 | B | `phasejepa [paper]` | its zero-epoch control | M-Eva | 180 | 0.380 / 0.371 | +0.009 [+0.001, +0.017] | 102 / 76 | 0.009 | 0.433 | not separated |
| 47 | B | `phasejepa [paper]` | its zero-epoch control | M-Tuning | 20 | 0.431 / 0.397 | +0.035 [-0.000, +0.080] | 12 / 8 | 0.261 | 1.000 | not separated |
| 48 | B | `phasejepa [paper]` | its zero-epoch control | U-Eva | 350 | 0.372 / 0.357 | +0.015 [-0.005, +0.035] | 185 / 156 | 0.002 | 0.111 | not separated |
| 49 | B | `phasejepa [paper]` | its zero-epoch control | U-Tuning | 48 | 0.314 / 0.322 | -0.008 [-0.076, +0.056] | 21 / 27 | 0.622 | 1.000 | not separated |
| 50 | B | `phasejepa [paper]` | its zero-epoch control | U-Rest | 472 | 0.127 / 0.133 | -0.006 [-0.020, +0.007] | 207 / 262 | 0.245 | 1.000 | not separated |
| 51 | C | `rewm` | `lewm`, trained | M-Eva | 180 | 0.380 / 0.386 | -0.006 [-0.010, -0.003] | 62 / 113 | <0.001 | 0.001 | behind |
| 52 | C | `rewm` | `lewm`, trained | M-Tuning | 20 | 0.430 / 0.441 | -0.011 [-0.025, -0.000] | 7 / 13 | 0.076 | 1.000 | not separated |
| 53 | C | `rewm` | `lewm`, trained | U-Eva | 350 | 0.383 / 0.394 | -0.011 [-0.017, -0.006] | 129 / 202 | <0.001 | <0.001 | behind |
| 54 | C | `rewm` | `lewm`, trained | U-Tuning | 48 | 0.392 / 0.398 | -0.006 [-0.013, +0.000] | 15 / 27 | 0.065 | 1.000 | not separated |
| 55 | C | `rewm` | `lewm`, trained | U-Rest | 472 | 0.205 / 0.213 | -0.008 [-0.012, -0.005] | 150 / 277 | <0.001 | <0.001 | behind |
| 56 | C | `migreg` | `lewm`, trained | M-Eva | 180 | 0.386 / 0.386 | -0.000 [-0.003, +0.002] | 96 / 81 | 0.389 | 1.000 | not separated |
| 57 | C | `migreg` | `lewm`, trained | M-Tuning | 20 | 0.442 / 0.441 | +0.001 [-0.005, +0.007] | 14 / 6 | 0.498 | 1.000 | not separated |
| 58 | C | `migreg` | `lewm`, trained | U-Eva | 350 | 0.394 / 0.394 | -0.000 [-0.003, +0.003] | 162 / 172 | 0.675 | 1.000 | not separated |
| 59 | C | `migreg` | `lewm`, trained | U-Tuning | 48 | 0.398 / 0.398 | -0.000 [-0.007, +0.007] | 23 / 24 | 0.434 | 1.000 | not separated |
| 60 | C | `migreg` | `lewm`, trained | U-Rest | 472 | 0.211 / 0.213 | -0.002 [-0.007, +0.002] | 203 / 242 | 0.574 | 1.000 | not separated |
| 61 | C | `apjepa` | `lewm`, trained | M-Eva | 180 | 0.370 / 0.386 | -0.016 [-0.028, -0.005] | 59 / 121 | <0.001 | 0.001 | behind |
| 62 | C | `apjepa` | `lewm`, trained | M-Tuning | 20 | 0.382 / 0.441 | -0.059 [-0.090, -0.031] | 6 / 14 | 0.005 | 0.248 | not separated |
| 63 | C | `apjepa` | `lewm`, trained | U-Eva | 350 | 0.413 / 0.394 | +0.018 [-0.006, +0.043] | 160 / 188 | 0.531 | 1.000 | not separated |
| 64 | C | `apjepa` | `lewm`, trained | U-Tuning | 48 | 0.413 / 0.398 | +0.014 [-0.032, +0.066] | 24 / 22 | 0.619 | 1.000 | not separated |
| 65 | C | `apjepa` | `lewm`, trained | U-Rest | 472 | 0.340 / 0.213 | +0.128 [+0.100, +0.157] | 295 / 171 | <0.001 | <0.001 | ahead |
| 66 | C | `phasejepa` | `lewm`, trained | M-Eva | 180 | 0.376 / 0.386 | -0.011 [-0.028, +0.006] | 72 / 108 | 0.022 | 0.903 | not separated |
| 67 | C | `phasejepa` | `lewm`, trained | M-Tuning | 20 | 0.444 / 0.441 | +0.003 [-0.044, +0.057] | 5 / 15 | 0.245 | 1.000 | not separated |
| 68 | C | `phasejepa` | `lewm`, trained | U-Eva | 350 | 0.360 / 0.394 | -0.034 [-0.052, -0.016] | 134 / 211 | <0.001 | <0.001 | behind |
| 69 | C | `phasejepa` | `lewm`, trained | U-Tuning | 48 | 0.314 / 0.398 | -0.085 [-0.143, -0.036] | 15 / 32 | 0.001 | 0.073 | not separated |
| 70 | C | `phasejepa` | `lewm`, trained | U-Rest | 472 | 0.127 / 0.213 | -0.085 [-0.106, -0.066] | 104 / 360 | <0.001 | <0.001 | behind |
| 71 | C | `phasejepa [paper]` | `lewm`, trained | M-Eva | 180 | 0.380 / 0.386 | -0.006 [-0.017, +0.005] | 84 / 96 | 0.140 | 1.000 | not separated |
| 72 | C | `phasejepa [paper]` | `lewm`, trained | M-Tuning | 20 | 0.431 / 0.441 | -0.010 [-0.052, +0.043] | 6 / 14 | 0.083 | 1.000 | not separated |
| 73 | C | `phasejepa [paper]` | `lewm`, trained | U-Eva | 350 | 0.372 / 0.394 | -0.023 [-0.040, -0.005] | 152 / 193 | 0.004 | 0.196 | not separated |
| 74 | C | `phasejepa [paper]` | `lewm`, trained | U-Tuning | 48 | 0.314 / 0.398 | -0.085 [-0.140, -0.039] | 17 / 29 | 0.002 | 0.105 | not separated |
| 75 | C | `phasejepa [paper]` | `lewm`, trained | U-Rest | 472 | 0.127 / 0.213 | -0.085 [-0.105, -0.066] | 112 / 353 | <0.001 | <0.001 | behind |
| 76 | C' | `migreg` | `subjepa`, trained | M-Eva | 180 | 0.386 / 0.380 | +0.006 [+0.002, +0.011] | 95 / 83 | 0.021 | 0.894 | not separated |
| 77 | C' | `migreg` | `subjepa`, trained | M-Tuning | 20 | 0.442 / 0.426 | +0.016 [+0.001, +0.034] | 13 / 7 | 0.097 | 1.000 | not separated |
| 78 | C' | `migreg` | `subjepa`, trained | U-Eva | 350 | 0.394 / 0.397 | -0.003 [-0.008, +0.003] | 172 / 166 | 0.570 | 1.000 | not separated |
| 79 | C' | `migreg` | `subjepa`, trained | U-Tuning | 48 | 0.398 / 0.401 | -0.003 [-0.021, +0.012] | 25 / 22 | 0.727 | 1.000 | not separated |
| 80 | C' | `migreg` | `subjepa`, trained | U-Rest | 472 | 0.211 / 0.203 | +0.008 [+0.002, +0.015] | 292 / 152 | <0.001 | <0.001 | ahead |
| 81 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M-Eva | 180 | 0.380 / 0.376 | +0.005 [-0.007, +0.018] | 99 / 77 | 0.187 | 1.000 | not separated |
| 82 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M-Tuning | 20 | 0.431 / 0.444 | -0.013 [-0.045, +0.017] | 10 / 10 | 0.956 | 1.000 | not separated |
| 83 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Eva | 350 | 0.372 / 0.360 | +0.011 [+0.002, +0.022] | 148 / 189 | 0.027 | 1.000 | not separated |
| 84 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Tuning | 48 | 0.314 / 0.314 | -0.000 [-0.012, +0.012] | 20 / 26 | 0.596 | 1.000 | not separated |
| 85 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Rest | 472 | 0.127 / 0.127 | +0.000 [-0.002, +0.003] | 204 / 260 | 0.230 | 1.000 | not separated |

#### Seed 42: the 34 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 34; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 85, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 34) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | M (200) | 200 | 0.385 / 0.352 | +0.033 [+0.023, +0.044] | 145 / 55 | <0.001 | <0.001 | ahead | [+0.009, +0.059] | yes |
| 2 | A | `rewm` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [+0.007, +0.033] | 494 / 366 | <0.001 | <0.001 | ahead | [-0.029, +0.070] | no |
| 3 | A | `migreg` | the default version `lejepa`, trained | M (200) | 200 | 0.392 / 0.352 | +0.040 [+0.028, +0.052] | 146 / 54 | <0.001 | <0.001 | ahead | [+0.009, +0.072] | yes |
| 4 | A | `migreg` | the default version `lejepa`, trained | U (870) | 870 | 0.295 / 0.267 | +0.028 [+0.015, +0.041] | 514 / 347 | <0.001 | <0.001 | ahead | [-0.024, +0.083] | no |
| 5 | A | `apjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.371 / 0.352 | +0.019 [+0.010, +0.029] | 127 / 73 | <0.001 | <0.001 | ahead | [+0.005, +0.037] | yes |
| 6 | A | `apjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.373 / 0.267 | +0.107 [+0.086, +0.128] | 525 / 336 | <0.001 | <0.001 | ahead | [-0.025, +0.203] | no |
| 7 | A | `phasejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.382 / 0.352 | +0.031 [+0.011, +0.050] | 109 / 91 | 0.005 | 0.058 | not separated | [-0.019, +0.081] | no |
| 8 | A | `phasejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.231 / 0.267 | -0.036 [-0.049, -0.022] | 371 / 493 | <0.001 | <0.001 | behind | [-0.088, +0.026] | no |
| 9 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | 200 | 0.385 / 0.352 | +0.033 [+0.019, +0.048] | 118 / 82 | <0.001 | <0.001 | ahead | [-0.003, +0.074] | no |
| 10 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | 870 | 0.236 / 0.267 | -0.031 [-0.043, -0.019] | 344 / 518 | <0.001 | <0.001 | behind | [-0.076, +0.029] | no |
| 11 | B | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.385 / 0.371 | +0.015 [+0.005, +0.025] | 119 / 79 | 0.005 | 0.058 | not separated | [-0.008, +0.045] | no |
| 12 | B | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.287 / 0.219 | +0.068 [+0.054, +0.082] | 557 / 297 | <0.001 | <0.001 | training helps | [+0.004, +0.185] | yes |
| 13 | B | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.392 / 0.371 | +0.021 [+0.009, +0.033] | 125 / 73 | <0.001 | 0.005 | training helps | [-0.006, +0.058] | no |
| 14 | B | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.295 / 0.219 | +0.076 [+0.062, +0.091] | 560 / 294 | <0.001 | <0.001 | training helps | [+0.003, +0.195] | yes |
| 15 | B | `apjepa` | its zero-epoch control | M (200) | 200 | 0.371 / 0.367 | +0.004 [-0.002, +0.011] | 123 / 75 | 0.002 | 0.023 | training helps | [-0.012, +0.023] | no |
| 16 | B | `apjepa` | its zero-epoch control | U (870) | 870 | 0.373 / 0.348 | +0.025 [+0.019, +0.031] | 567 / 260 | <0.001 | <0.001 | training helps | [+0.012, +0.044] | yes |
| 17 | B | `phasejepa` | its zero-epoch control | M (200) | 200 | 0.382 / 0.381 | +0.002 [-0.012, +0.015] | 99 / 101 | 0.535 | 1.000 | not separated | [-0.027, +0.032] | no |
| 18 | B | `phasejepa` | its zero-epoch control | U (870) | 870 | 0.231 / 0.226 | +0.005 [-0.007, +0.017] | 420 / 439 | 0.511 | 1.000 | not separated | [-0.052, +0.074] | no |
| 19 | B | `phasejepa [paper]` | its zero-epoch control | M (200) | 200 | 0.385 / 0.374 | +0.012 [+0.003, +0.020] | 114 / 84 | 0.004 | 0.058 | not separated | [-0.008, +0.035] | no |
| 20 | B | `phasejepa [paper]` | its zero-epoch control | U (870) | 870 | 0.236 / 0.234 | +0.002 [-0.009, +0.014] | 413 / 445 | 0.261 | 1.000 | not separated | [-0.045, +0.069] | no |
| 21 | C | `rewm` | `lewm`, trained | M (200) | 200 | 0.385 / 0.392 | -0.007 [-0.010, -0.004] | 69 / 126 | <0.001 | <0.001 | behind | [-0.013, -0.002] | yes |
| 22 | C | `rewm` | `lewm`, trained | U (870) | 870 | 0.287 / 0.296 | -0.009 [-0.012, -0.006] | 294 / 506 | <0.001 | <0.001 | behind | [-0.019, -0.001] | yes |
| 23 | C | `migreg` | `lewm`, trained | M (200) | 200 | 0.392 / 0.392 | -0.000 [-0.002, +0.002] | 110 / 87 | 0.301 | 1.000 | not separated | [-0.004, +0.003] | no |
| 24 | C | `migreg` | `lewm`, trained | U (870) | 870 | 0.295 / 0.296 | -0.001 [-0.004, +0.001] | 388 / 438 | 0.751 | 1.000 | not separated | [-0.007, +0.006] | no |
| 25 | C | `apjepa` | `lewm`, trained | M (200) | 200 | 0.371 / 0.392 | -0.021 [-0.031, -0.010] | 65 / 135 | <0.001 | <0.001 | behind | [-0.046, +0.003] | no |
| 26 | C | `apjepa` | `lewm`, trained | U (870) | 870 | 0.373 / 0.296 | +0.077 [+0.059, +0.096] | 479 / 381 | <0.001 | <0.001 | ahead | [-0.043, +0.183] | no |
| 27 | C | `phasejepa` | `lewm`, trained | M (200) | 200 | 0.382 / 0.392 | -0.009 [-0.026, +0.006] | 77 / 123 | 0.008 | 0.076 | not separated | [-0.040, +0.019] | no |
| 28 | C | `phasejepa` | `lewm`, trained | U (870) | 870 | 0.231 / 0.296 | -0.065 [-0.078, -0.051] | 253 / 603 | <0.001 | <0.001 | behind | [-0.103, -0.015] | yes |
| 29 | C | `phasejepa [paper]` | `lewm`, trained | M (200) | 200 | 0.385 / 0.392 | -0.007 [-0.017, +0.004] | 90 / 110 | 0.043 | 0.298 | not separated | [-0.028, +0.017] | no |
| 30 | C | `phasejepa [paper]` | `lewm`, trained | U (870) | 870 | 0.236 / 0.296 | -0.060 [-0.073, -0.047] | 281 / 575 | <0.001 | <0.001 | behind | [-0.100, -0.001] | yes |
| 31 | C' | `migreg` | `subjepa`, trained | M (200) | 200 | 0.392 / 0.385 | +0.007 [+0.003, +0.012] | 108 / 90 | 0.007 | 0.065 | not separated | [-0.001, +0.018] | no |
| 32 | C' | `migreg` | `subjepa`, trained | U (870) | 870 | 0.295 / 0.292 | +0.003 [-0.001, +0.008] | 489 / 340 | 0.002 | 0.025 | ahead | [-0.014, +0.014] | no |
| 33 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | 200 | 0.385 / 0.382 | +0.003 [-0.008, +0.016] | 109 / 87 | 0.227 | 1.000 | not separated | [-0.020, +0.027] | no |
| 34 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | 870 | 0.236 / 0.231 | +0.005 [+0.000, +0.009] | 372 / 475 | 0.010 | 0.077 | not separated | [-0.006, +0.023] | no |

#### The seeds 0 and 1: the 34 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) with (C'2), and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `rewm` | the default version `lejepa`, trained | M (200) | 200 | 0.384 / 0.352 | +0.031 [+0.021, +0.041] | 140 / 60 | <0.001 | <0.001 | ahead | [+0.007, +0.057] | yes |
| 2 | A2 | `rewm` | the default version `lejepa`, trained | U (870) | 870 | 0.297 / 0.266 | +0.031 [+0.021, +0.041] | 542 / 322 | <0.001 | <0.001 | ahead | [-0.007, +0.088] | no |
| 3 | A2 | `migreg` | the default version `lejepa`, trained | M (200) | 200 | 0.391 / 0.352 | +0.038 [+0.027, +0.050] | 144 / 56 | <0.001 | <0.001 | ahead | [+0.009, +0.070] | yes |
| 4 | A2 | `migreg` | the default version `lejepa`, trained | U (870) | 870 | 0.308 / 0.266 | +0.042 [+0.031, +0.052] | 556 / 309 | <0.001 | <0.001 | ahead | [-0.002, +0.099] | no |
| 5 | A2 | `apjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.371 / 0.352 | +0.019 [+0.010, +0.029] | 131 / 69 | <0.001 | <0.001 | ahead | [+0.005, +0.035] | yes |
| 6 | A2 | `apjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.375 / 0.266 | +0.109 [+0.089, +0.129] | 537 / 323 | <0.001 | <0.001 | ahead | [-0.018, +0.201] | no |
| 7 | A2 | `phasejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.383 / 0.352 | +0.030 [+0.011, +0.049] | 108 / 92 | 0.005 | 0.005 | ahead | [-0.020, +0.081] | no |
| 8 | A2 | `phasejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.233 / 0.266 | -0.033 [-0.046, -0.020] | 373 / 493 | <0.001 | <0.001 | behind | [-0.086, +0.029] | no |
| 9 | A2 | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | 200 | 0.386 / 0.352 | +0.033 [+0.019, +0.048] | 120 / 80 | <0.001 | <0.001 | ahead | [-0.004, +0.074] | no |
| 10 | A2 | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | 870 | 0.237 / 0.266 | -0.029 [-0.041, -0.017] | 352 / 513 | <0.001 | <0.001 | behind | [-0.077, +0.034] | no |
| 11 | B2 | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.384 / 0.361 | +0.022 [+0.013, +0.033] | 140 / 58 | <0.001 | <0.001 | training helps | [+0.003, +0.051] | yes |
| 12 | B2 | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.297 / 0.238 | +0.059 [+0.048, +0.071] | 583 / 278 | <0.001 | <0.001 | training helps | [+0.011, +0.143] | yes |
| 13 | B2 | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.391 / 0.361 | +0.029 [+0.018, +0.041] | 151 / 48 | <0.001 | <0.001 | training helps | [+0.006, +0.063] | yes |
| 14 | B2 | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.308 / 0.238 | +0.070 [+0.058, +0.082] | 596 / 265 | <0.001 | <0.001 | training helps | [+0.019, +0.150] | yes |
| 15 | B2 | `apjepa` | its zero-epoch control | M (200) | 200 | 0.371 / 0.365 | +0.006 [+0.000, +0.013] | 123 / 75 | 0.001 | 0.007 | training helps | [-0.008, +0.023] | no |
| 16 | B2 | `apjepa` | its zero-epoch control | U (870) | 870 | 0.375 / 0.364 | +0.011 [+0.006, +0.015] | 544 / 303 | <0.001 | <0.001 | training helps | [-0.006, +0.022] | no |
| 17 | B2 | `phasejepa` | its zero-epoch control | M (200) | 200 | 0.383 / 0.380 | +0.003 [-0.011, +0.015] | 94 / 105 | 0.525 | 0.981 | not separated | [-0.026, +0.033] | no |
| 18 | B2 | `phasejepa` | its zero-epoch control | U (870) | 870 | 0.233 / 0.233 | +0.000 [-0.012, +0.011] | 395 / 467 | 0.245 | 0.736 | not separated | [-0.054, +0.067] | no |
| 19 | B2 | `phasejepa [paper]` | its zero-epoch control | M (200) | 200 | 0.386 / 0.373 | +0.012 [+0.004, +0.021] | 112 / 86 | 0.004 | 0.015 | training helps | [-0.007, +0.035] | no |
| 20 | B2 | `phasejepa [paper]` | its zero-epoch control | U (870) | 870 | 0.237 / 0.239 | -0.002 [-0.014, +0.009] | 389 / 467 | 0.490 | 0.981 | not separated | [-0.052, +0.064] | no |
| 21 | C2 | `rewm` | `lewm`, trained | M (200) | 200 | 0.384 / 0.390 | -0.006 [-0.010, -0.003] | 86 / 112 | <0.001 | 0.003 | behind | [-0.012, -0.001] | yes |
| 22 | C2 | `rewm` | `lewm`, trained | U (870) | 870 | 0.297 / 0.307 | -0.010 [-0.013, -0.008] | 337 / 509 | <0.001 | <0.001 | behind | [-0.022, -0.001] | yes |
| 23 | C2 | `migreg` | `lewm`, trained | M (200) | 200 | 0.391 / 0.390 | +0.001 [-0.001, +0.003] | 103 / 96 | 0.932 | 0.932 | not separated | [-0.002, +0.004] | no |
| 24 | C2 | `migreg` | `lewm`, trained | U (870) | 870 | 0.308 / 0.307 | +0.000 [-0.001, +0.002] | 431 / 412 | 0.392 | 0.785 | not separated | [-0.003, +0.002] | no |
| 25 | C2 | `apjepa` | `lewm`, trained | M (200) | 200 | 0.371 / 0.390 | -0.019 [-0.029, -0.008] | 61 / 139 | <0.001 | <0.001 | behind | [-0.045, +0.006] | no |
| 26 | C2 | `apjepa` | `lewm`, trained | U (870) | 870 | 0.375 / 0.307 | +0.068 [+0.050, +0.086] | 471 / 389 | <0.001 | <0.001 | ahead | [-0.052, +0.175] | no |
| 27 | C2 | `phasejepa` | `lewm`, trained | M (200) | 200 | 0.383 / 0.390 | -0.007 [-0.022, +0.007] | 72 / 128 | 0.006 | 0.024 | behind | [-0.035, +0.021] | no |
| 28 | C2 | `phasejepa` | `lewm`, trained | U (870) | 870 | 0.233 / 0.307 | -0.074 [-0.085, -0.063] | 221 / 643 | <0.001 | <0.001 | behind | [-0.115, -0.028] | yes |
| 29 | C2 | `phasejepa [paper]` | `lewm`, trained | M (200) | 200 | 0.386 / 0.390 | -0.004 [-0.015, +0.006] | 86 / 114 | 0.054 | 0.163 | not separated | [-0.025, +0.018] | no |
| 30 | C2 | `phasejepa [paper]` | `lewm`, trained | U (870) | 870 | 0.237 / 0.307 | -0.070 [-0.081, -0.059] | 242 / 620 | <0.001 | <0.001 | behind | [-0.113, -0.022] | yes |
| 31 | C'2 | `migreg` | `subjepa`, trained | M (200) | 200 | 0.391 / 0.381 | +0.009 [+0.005, +0.014] | 125 / 74 | <0.001 | <0.001 | ahead | [+0.001, +0.019] | yes |
| 32 | C'2 | `migreg` | `subjepa`, trained | U (870) | 870 | 0.308 / 0.304 | +0.003 [+0.000, +0.007] | 472 / 380 | <0.001 | 0.001 | ahead | [-0.007, +0.010] | no |
| 33 | D2 | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | 200 | 0.386 / 0.383 | +0.003 [-0.008, +0.014] | 104 / 92 | 0.579 | 0.579 | not separated | [-0.020, +0.026] | no |
| 34 | D2 | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | 870 | 0.237 / 0.233 | +0.004 [+0.000, +0.008] | 366 / 489 | 0.004 | 0.009 | mixed | [-0.005, +0.020] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (28 of 34 repeated)

| comparison | version | against | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `rewm` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `migreg` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `migreg` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `apjepa` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `apjepa` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `phasejepa` | the default version `lejepa`, trained | M (200) | not separated | ahead | no |
| A | `phasejepa` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| B | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | not separated | training helps | no |
| B | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `apjepa` | its zero-epoch control | M (200) | training helps | training helps | yes |
| B | `apjepa` | its zero-epoch control | U (870) | training helps | training helps | yes |
| B | `phasejepa` | its zero-epoch control | M (200) | not separated | not separated | yes |
| B | `phasejepa` | its zero-epoch control | U (870) | not separated | not separated | yes |
| B | `phasejepa [paper]` | its zero-epoch control | M (200) | not separated | training helps | no |
| B | `phasejepa [paper]` | its zero-epoch control | U (870) | not separated | not separated | yes |
| C | `rewm` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `rewm` | `lewm`, trained | U (870) | behind | behind | yes |
| C | `migreg` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `migreg` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `apjepa` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `apjepa` | `lewm`, trained | U (870) | ahead | ahead | yes |
| C | `phasejepa` | `lewm`, trained | M (200) | not separated | behind | no |
| C | `phasejepa` | `lewm`, trained | U (870) | behind | behind | yes |
| C | `phasejepa [paper]` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `phasejepa [paper]` | `lewm`, trained | U (870) | behind | behind | yes |
| C' | `migreg` | `subjepa`, trained | M (200) | not separated | ahead | no |
| C' | `migreg` | `subjepa`, trained | U (870) | ahead | ahead | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | not separated | not separated | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | not separated | mixed | no |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| subjepa | trained | 0.385 | 0.381 | 0.382 | 0.383 | 0.292 | 0.320 | 0.289 | 0.300 |
| subjepa | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| rewm | trained | 0.385 | 0.383 | 0.385 | 0.384 | 0.287 | 0.308 | 0.287 | 0.294 |
| rewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| migreg | trained | 0.392 | 0.390 | 0.391 | 0.391 | 0.295 | 0.319 | 0.296 | 0.304 |
| migreg | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| apjepa | trained | 0.371 | 0.371 | 0.371 | 0.371 | 0.373 | 0.381 | 0.369 | 0.375 |
| apjepa | zero epochs | 0.367 | 0.364 | 0.366 | 0.365 | 0.348 | 0.367 | 0.362 | 0.359 |
| phasejepa | trained | 0.382 | 0.383 | 0.383 | 0.383 | 0.231 | 0.234 | 0.232 | 0.232 |
| phasejepa | zero epochs | 0.381 | 0.380 | 0.381 | 0.380 | 0.226 | 0.222 | 0.244 | 0.231 |
| phasejepa [paper] | trained | 0.385 | 0.385 | 0.386 | 0.386 | 0.236 | 0.237 | 0.237 | 0.237 |
| phasejepa [paper] | zero epochs | 0.374 | 0.372 | 0.374 | 0.373 | 0.234 | 0.229 | 0.250 | 0.237 |

Not tested: `phasejepa [paper]` has a mean VUS-PR of 0.385 on the 200 multivariate series with seed 42 and 0.386 over the three seeds. The paper of PhaseJEPA reports 0.167 there for its own score. The two are not comparable as numbers: the paper trains for 1,000 updates on stretches of 16 timestamps with its own encoder, and its way of putting the two terms of the score together is not known.

#### Not tested: place of each reading among the 43 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `rewm` | seed 42 | 0.385, 12 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.287, 17 of 44 (first: adajepa 0.357; `lejepa` 24., `lewm` 12.) |
| `migreg` | seed 42 | 0.392, 8 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.295, 15 of 44 (first: adajepa 0.357; `lejepa` 24., `lewm` 12.) |
| `apjepa` | seed 42 | 0.371, 14 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.373, 1 of 44 (first: apjepa 0.373; `lejepa` 24., `lewm` 13.) |
| `phasejepa` | seed 42 | 0.382, 14 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.231, 33 of 44 (first: adajepa 0.357; `lejepa` 23., `lewm` 12.) |
| `phasejepa [paper]` | seed 42 | 0.385, 12 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.236, 32 of 44 (first: adajepa 0.357; `lejepa` 23., `lewm` 12.) |
| `rewm` | mean of the seeds 42, 0 and 1 | 0.384, 12 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.294, 17 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 11.) |
| `migreg` | mean of the seeds 42, 0 and 1 | 0.391, 7 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 8.) | 0.304, 12 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 11.) |
| `apjepa` | mean of the seeds 42, 0 and 1 | 0.371, 14 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.375, 2 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 12.) |
| `phasejepa` | mean of the seeds 42, 0 and 1 | 0.383, 13 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.232, 33 of 44 (first: adajepa 0.375; `lejepa` 24., `lewm` 11.) |
| `phasejepa [paper]` | mean of the seeds 42, 0 and 1 | 0.386, 11 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.237, 33 of 44 (first: adajepa 0.375; `lejepa` 24., `lewm` 11.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `subjepa` | 1070 | 0.99 | 3.3 | 0.33 | 0.45 | 0.53 |
| `rewm` | 1070 | 1.58 | 5.3 | 0.28 | 0.45 | 0.84 |
| `migreg` | 1070 | 1.19 | 4.0 | 0.28 | 0.45 | 0.64 |
| `apjepa` | 1070 | 0.79 | 2.7 | 0.25 | 0.45 | 0.42 |
| `phasejepa` | 1070 | 0.92 | 3.1 | 0.38 | 0.84 | 0.49 |
| `phasejepa [paper]` | 1070 | 0.97 | 3.3 | 0.37 | 1.02 | 0.52 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | subjepa | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | highest |
|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.240 | 0.253 | 0.275 | 0.188 | 0.278 | 0.247 | phasejepa |
| Exathlon | 27 | 0.898 | 0.901 | 0.903 | 0.900 | 0.901 | 0.900 | 0.843 | 0.901 | subjepa |
| SMAP | 27 | 0.286 | 0.376 | 0.370 | 0.365 | 0.376 | 0.336 | 0.430 | 0.432 | phasejepa [paper] |
| GHL | 25 | 0.015 | 0.014 | 0.014 | 0.015 | 0.015 | 0.012 | 0.009 | 0.030 | phasejepa [paper] |
| SMD | 22 | 0.434 | 0.436 | 0.428 | 0.437 | 0.431 | 0.445 | 0.397 | 0.410 | apjepa |
| MSL | 16 | 0.399 | 0.438 | 0.441 | 0.437 | 0.437 | 0.432 | 0.449 | 0.411 | phasejepa |
| MITDB | 13 | 0.074 | 0.121 | 0.108 | 0.110 | 0.117 | 0.079 | 0.068 | 0.090 | lewm |
| TAO | 13 | 0.841 | 0.870 | 0.871 | 0.871 | 0.870 | 0.891 | 0.807 | 0.831 | apjepa |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.132 | 0.131 | 0.131 | 0.120 | 0.128 | 0.128 | lewm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.158 | 0.159 | 0.144 | 0.166 | 0.204 | 0.109 | phasejepa |
| LTDB | 5 | 0.295 | 0.409 | 0.405 | 0.381 | 0.422 | 0.321 | 0.399 | 0.373 | migreg |
| SWaT | 2 | 0.357 | 0.338 | 0.358 | 0.332 | 0.352 | 0.330 | 0.379 | 0.401 | phasejepa [paper] |
| CreditCard | 1 | 0.123 | 0.092 | 0.093 | 0.093 | 0.092 | 0.102 | 0.089 | 0.114 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.330 | 0.210 | 0.237 | 0.224 | 0.175 | 0.178 | subjepa |
| Genesis | 1 | 0.030 | 0.211 | 0.027 | 0.096 | 0.201 | 0.029 | 0.020 | 0.017 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.039 | 0.035 | 0.042 | 0.488 | 0.459 | 0.110 | apjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.351 | 0.319 | 0.335 | 0.371 | 0.255 | 0.346 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.385 | 0.385 | 0.392 | 0.371 | 0.382 | 0.385 | lewm |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | subjepa | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | highest |
|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.193 | 0.209 | 0.199 | 0.461 | 0.119 | 0.125 | apjepa |
| UCR | 228 | 0.036 | 0.089 | 0.073 | 0.067 | 0.091 | 0.035 | 0.045 | 0.044 | migreg |
| WSD | 111 | 0.265 | 0.383 | 0.416 | 0.374 | 0.394 | 0.549 | 0.231 | 0.211 | apjepa |
| SMD | 38 | 0.506 | 0.689 | 0.662 | 0.691 | 0.675 | 0.683 | 0.686 | 0.685 | rewm |
| Exathlon | 32 | 0.923 | 0.787 | 0.844 | 0.765 | 0.779 | 0.835 | 0.571 | 0.666 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.556 | 0.550 | 0.566 | 0.477 | 0.742 | 0.794 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.289 | 0.293 | 0.288 | 0.277 | 0.341 | 0.316 | phasejepa |
| Stock | 20 | 0.719 | 0.694 | 0.693 | 0.695 | 0.695 | 0.741 | 0.666 | 0.700 | apjepa |
| SVDB | 20 | 0.128 | 0.299 | 0.256 | 0.293 | 0.311 | 0.152 | 0.276 | 0.270 | migreg |
| SMAP | 19 | 0.448 | 0.488 | 0.495 | 0.479 | 0.488 | 0.441 | 0.438 | 0.445 | subjepa |
| IOPS | 17 | 0.375 | 0.328 | 0.379 | 0.327 | 0.347 | 0.424 | 0.296 | 0.308 | apjepa |
| TODS | 15 | 0.487 | 0.488 | 0.486 | 0.484 | 0.487 | 0.601 | 0.470 | 0.466 | apjepa |
| NEK | 9 | 0.947 | 0.932 | 0.932 | 0.931 | 0.932 | 0.936 | 0.804 | 0.867 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.400 | 0.415 | 0.409 | 0.384 | 0.372 | 0.359 | rewm |
| MGAB | 9 | 0.008 | 0.182 | 0.164 | 0.121 | 0.163 | 0.005 | 0.005 | 0.005 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.412 | 0.395 | 0.420 | 0.314 | 0.465 | 0.441 | phasejepa |
| MITDB | 8 | 0.101 | 0.168 | 0.168 | 0.159 | 0.171 | 0.099 | 0.120 | 0.120 | migreg |
| SED | 3 | 0.048 | 0.067 | 0.056 | 0.060 | 0.060 | 0.048 | 0.042 | 0.042 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.888 | 0.889 | 0.889 | 0.915 | 0.858 | 0.902 | apjepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.339 | 0.350 | 0.336 | 0.250 | 0.350 | 0.345 | rewm |
| SWaT | 1 | 0.428 | 0.413 | 0.521 | 0.386 | 0.412 | 0.457 | 0.508 | 0.500 | subjepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.447 | 0.424 | 0.422 | 0.502 | 0.432 | 0.420 | apjepa |
| Power | 1 | 0.074 | 0.077 | 0.082 | 0.078 | 0.082 | 0.089 | 0.094 | 0.147 | phasejepa [paper] |
| all | 870 | 0.267 | 0.296 | 0.292 | 0.287 | 0.295 | 0.373 | 0.231 | 0.236 | apjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| subjepa | 0.946 / 0.799 | 0.942 / 0.943 | 0.951 / 0.888 | 0.762 / 0.810 | 0.852 / 0.873 | 0.835 / 0.868 | 0.640 / 0.661 | 0.643 / 0.642 | 0.658 / 0.662 |
| rewm | 0.928 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.762 / 0.810 | 0.877 / 0.873 | 0.856 / 0.868 | 0.605 / 0.661 | 0.642 / 0.642 | 0.651 / 0.662 |
| migreg | 0.937 / 0.799 | 0.941 / 0.943 | 0.950 / 0.888 | 0.743 / 0.810 | 0.854 / 0.873 | 0.838 / 0.868 | 0.625 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| apjepa | 0.922 / 0.890 | 0.943 / 0.943 | 0.936 / 0.923 | 0.867 / 0.789 | 0.865 / 0.873 | 0.869 / 0.864 | 0.589 / 0.607 | 0.643 / 0.642 | 0.629 / 0.639 |
| phasejepa | 0.845 / 0.804 | 0.947 / 0.945 | 0.918 / 0.887 | 0.845 / 0.841 | 0.819 / 0.828 | 0.814 / 0.826 | 0.621 / 0.686 | 0.649 / 0.648 | 0.669 / 0.678 |
| phasejepa [paper] | 0.816 / 0.806 | 0.947 / 0.945 | 0.898 / 0.886 | 0.880 / 0.847 | 0.819 / 0.828 | 0.817 / 0.826 | 0.676 / 0.679 | 0.649 / 0.648 | 0.682 / 0.673 |

#### Small benchmarks: the readings of the 51 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 51)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `rewm` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `migreg` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `apjepa` | A | the default version `lejepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa` | A | the default version `lejepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa [paper]` | A | the default version `lejepa`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `rewm` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `migreg` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `apjepa` | B | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `phasejepa` | B | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `phasejepa [paper]` | B | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `rewm` | C | `lewm`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `migreg` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `apjepa` | C | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `phasejepa` | C | `lewm`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `phasejepa [paper]` | C | `lewm`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `migreg` | C' | `subjepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa [paper]` | D | the default score of `phasejepa`, trained | not separated | not separated | not separated | 3 not separated |

#### Small benchmarks: the 51 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 51) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | synthetic | 15 | 0.928 / 0.941 | -0.014 [-0.030, +0.001] | 3 / 12 | 0.048 | 1.000 | not separated |
| 2 | A | `rewm` | the default version `lejepa`, trained | SKAB | 16 | 0.762 / 0.825 | -0.063 [-0.099, -0.028] | 3 / 13 | 0.008 | 0.229 | not separated |
| 3 | A | `rewm` | the default version `lejepa`, trained | NAB | 7 | 0.605 / 0.628 | -0.023 [-0.078, +0.033] | 3 / 4 | 0.578 | 1.000 | not separated |
| 4 | A | `migreg` | the default version `lejepa`, trained | synthetic | 15 | 0.937 / 0.941 | -0.004 [-0.018, +0.008] | 6 / 9 | 0.720 | 1.000 | not separated |
| 5 | A | `migreg` | the default version `lejepa`, trained | SKAB | 16 | 0.743 / 0.825 | -0.082 [-0.121, -0.042] | 3 / 13 | 0.002 | 0.073 | not separated |
| 6 | A | `migreg` | the default version `lejepa`, trained | NAB | 7 | 0.625 / 0.628 | -0.003 [-0.075, +0.064] | 4 / 3 | 0.938 | 1.000 | not separated |
| 7 | A | `apjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.922 / 0.941 | -0.019 [-0.033, -0.008] | 2 / 13 | 0.001 | 0.042 | behind |
| 8 | A | `apjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.867 / 0.825 | +0.042 [-0.004, +0.079] | 14 / 2 | 0.006 | 0.201 | not separated |
| 9 | A | `apjepa` | the default version `lejepa`, trained | NAB | 7 | 0.589 / 0.628 | -0.039 [-0.103, +0.029] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | A | `phasejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.845 / 0.941 | -0.096 [-0.141, -0.056] | 0 / 15 | <0.001 | 0.003 | behind |
| 11 | A | `phasejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.845 / 0.825 | +0.020 [+0.005, +0.034] | 13 / 3 | 0.018 | 0.529 | not separated |
| 12 | A | `phasejepa` | the default version `lejepa`, trained | NAB | 7 | 0.621 / 0.628 | -0.007 [-0.105, +0.088] | 4 / 3 | 0.938 | 1.000 | not separated |
| 13 | A | `phasejepa [paper]` | the default version `lejepa`, trained | synthetic | 15 | 0.816 / 0.941 | -0.126 [-0.180, -0.074] | 0 / 15 | <0.001 | 0.003 | behind |
| 14 | A | `phasejepa [paper]` | the default version `lejepa`, trained | SKAB | 16 | 0.880 / 0.825 | +0.056 [+0.049, +0.063] | 16 / 0 | <0.001 | 0.002 | ahead |
| 15 | A | `phasejepa [paper]` | the default version `lejepa`, trained | NAB | 7 | 0.676 / 0.628 | +0.048 [-0.032, +0.143] | 4 / 3 | 0.578 | 1.000 | not separated |
| 16 | B | `rewm` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.928 / 0.799 | +0.129 [+0.079, +0.181] | 15 / 0 | <0.001 | 0.003 | training helps |
| 17 | B | `rewm` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.762 / 0.810 | -0.048 [-0.106, +0.012] | 6 / 10 | 0.159 | 1.000 | not separated |
| 18 | B | `rewm` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.605 / 0.661 | -0.055 [-0.143, +0.035] | 3 / 4 | 0.375 | 1.000 | not separated |
| 19 | B | `migreg` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.937 / 0.799 | +0.138 [+0.085, +0.194] | 15 / 0 | <0.001 | 0.003 | training helps |
| 20 | B | `migreg` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.743 / 0.810 | -0.067 [-0.129, -0.002] | 5 / 11 | 0.074 | 1.000 | not separated |
| 21 | B | `migreg` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.625 / 0.661 | -0.035 [-0.122, +0.055] | 3 / 4 | 0.578 | 1.000 | not separated |
| 22 | B | `apjepa` | its zero-epoch control | synthetic | 15 | 0.922 / 0.890 | +0.032 [+0.017, +0.048] | 13 / 2 | <0.001 | 0.012 | training helps |
| 23 | B | `apjepa` | its zero-epoch control | SKAB | 16 | 0.867 / 0.789 | +0.079 [+0.036, +0.118] | 15 / 1 | 0.002 | 0.059 | not separated |
| 24 | B | `apjepa` | its zero-epoch control | NAB | 7 | 0.589 / 0.607 | -0.018 [-0.039, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 25 | B | `phasejepa` | its zero-epoch control | synthetic | 15 | 0.845 / 0.804 | +0.041 [+0.008, +0.074] | 11 / 4 | 0.048 | 1.000 | not separated |
| 26 | B | `phasejepa` | its zero-epoch control | SKAB | 16 | 0.845 / 0.841 | +0.003 [-0.012, +0.017] | 11 / 5 | 0.298 | 1.000 | not separated |
| 27 | B | `phasejepa` | its zero-epoch control | NAB | 7 | 0.621 / 0.686 | -0.065 [-0.183, +0.042] | 2 / 5 | 0.297 | 1.000 | not separated |
| 28 | B | `phasejepa [paper]` | its zero-epoch control | synthetic | 15 | 0.816 / 0.806 | +0.010 [-0.026, +0.044] | 9 / 6 | 0.599 | 1.000 | not separated |
| 29 | B | `phasejepa [paper]` | its zero-epoch control | SKAB | 16 | 0.880 / 0.847 | +0.033 [+0.023, +0.042] | 15 / 1 | <0.001 | 0.004 | training helps |
| 30 | B | `phasejepa [paper]` | its zero-epoch control | NAB | 7 | 0.676 / 0.679 | -0.003 [-0.035, +0.035] | 2 / 5 | 0.938 | 1.000 | not separated |
| 31 | C | `rewm` | `lewm`, trained | synthetic | 15 | 0.928 / 0.933 | -0.006 [-0.011, -0.001] | 4 / 11 | 0.035 | 0.954 | not separated |
| 32 | C | `rewm` | `lewm`, trained | SKAB | 16 | 0.762 / 0.726 | +0.036 [+0.024, +0.048] | 16 / 0 | <0.001 | 0.002 | ahead |
| 33 | C | `rewm` | `lewm`, trained | NAB | 7 | 0.605 / 0.622 | -0.017 [-0.040, +0.004] | 3 / 4 | 0.375 | 1.000 | not separated |
| 34 | C | `migreg` | `lewm`, trained | synthetic | 15 | 0.937 / 0.933 | +0.004 [+0.002, +0.006] | 15 / 0 | <0.001 | 0.003 | ahead |
| 35 | C | `migreg` | `lewm`, trained | SKAB | 16 | 0.743 / 0.726 | +0.017 [+0.011, +0.024] | 14 / 2 | <0.001 | 0.006 | ahead |
| 36 | C | `migreg` | `lewm`, trained | NAB | 7 | 0.625 / 0.622 | +0.003 [-0.005, +0.012] | 4 / 3 | 0.812 | 1.000 | not separated |
| 37 | C | `apjepa` | `lewm`, trained | synthetic | 15 | 0.922 / 0.933 | -0.011 [-0.031, +0.006] | 5 / 10 | 0.421 | 1.000 | not separated |
| 38 | C | `apjepa` | `lewm`, trained | SKAB | 16 | 0.867 / 0.726 | +0.141 [+0.068, +0.207] | 14 / 2 | 0.003 | 0.089 | not separated |
| 39 | C | `apjepa` | `lewm`, trained | NAB | 7 | 0.589 / 0.622 | -0.033 [-0.121, +0.022] | 4 / 3 | 1.000 | 1.000 | not separated |
| 40 | C | `phasejepa` | `lewm`, trained | synthetic | 15 | 0.845 / 0.933 | -0.088 [-0.136, -0.046] | 0 / 15 | <0.001 | 0.003 | behind |
| 41 | C | `phasejepa` | `lewm`, trained | SKAB | 16 | 0.845 / 0.726 | +0.119 [+0.068, +0.170] | 14 / 2 | <0.001 | 0.012 | ahead |
| 42 | C | `phasejepa` | `lewm`, trained | NAB | 7 | 0.621 / 0.622 | -0.001 [-0.088, +0.084] | 3 / 4 | 0.938 | 1.000 | not separated |
| 43 | C | `phasejepa [paper]` | `lewm`, trained | synthetic | 15 | 0.816 / 0.933 | -0.118 [-0.175, -0.064] | 0 / 15 | <0.001 | 0.003 | behind |
| 44 | C | `phasejepa [paper]` | `lewm`, trained | SKAB | 16 | 0.880 / 0.726 | +0.154 [+0.107, +0.201] | 16 / 0 | <0.001 | 0.002 | ahead |
| 45 | C | `phasejepa [paper]` | `lewm`, trained | NAB | 7 | 0.676 / 0.622 | +0.054 [-0.030, +0.134] | 5 / 2 | 0.375 | 1.000 | not separated |
| 46 | C' | `migreg` | `subjepa`, trained | synthetic | 15 | 0.937 / 0.946 | -0.009 [-0.012, -0.005] | 2 / 13 | <0.001 | 0.016 | behind |
| 47 | C' | `migreg` | `subjepa`, trained | SKAB | 16 | 0.743 / 0.762 | -0.019 [-0.056, +0.021] | 5 / 11 | 0.348 | 1.000 | not separated |
| 48 | C' | `migreg` | `subjepa`, trained | NAB | 7 | 0.625 / 0.640 | -0.014 [-0.032, -0.000] | 2 / 5 | 0.219 | 1.000 | not separated |
| 49 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | synthetic | 15 | 0.816 / 0.845 | -0.029 [-0.048, -0.012] | 5 / 10 | 0.022 | 0.603 | not separated |
| 50 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | SKAB | 16 | 0.880 / 0.845 | +0.036 [+0.017, +0.056] | 12 / 4 | 0.006 | 0.201 | not separated |
| 51 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | NAB | 7 | 0.676 / 0.621 | +0.055 [-0.024, +0.150] | 5 / 2 | 0.297 | 1.000 | not separated |
