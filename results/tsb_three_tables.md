Coverage: the three versions, trained and with zero epochs (each has its own network), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 9.4 hours in all; largest GPU memory of a run 0.4 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are from Sections 7.9 to 7.11, the three reference rows from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| midjepa | `pred` | 0.390 / 0.384 | 0.396 / 0.402 | 0.375 / 0.327 | 0.392 / 0.309 | 0.299 / 0.239 | 0.391 / 0.386 | 0.335 / 0.278 |
| midjepa | `embed` | 0.366 / 0.366 | 0.389 / 0.388 | 0.462 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| midjepa | `combined` | 0.396 / 0.393 | 0.403 / 0.400 | 0.483 / 0.486 | 0.457 / 0.439 | 0.433 / 0.430 | 0.397 / 0.394 | 0.454 / 0.453 |
| dpc | `pred` | 0.208 / 0.148 | 0.309 / 0.183 | 0.291 / 0.207 | 0.283 / 0.166 | 0.316 / 0.097 | 0.218 / 0.151 | 0.304 / 0.145 |
| dpc | `embed` | 0.213 / 0.249 | 0.283 / 0.328 | 0.434 / 0.432 | 0.413 / 0.409 | 0.504 / 0.500 | 0.220 / 0.257 | 0.471 / 0.468 |
| dpc | `combined` | 0.224 / 0.241 | 0.302 / 0.320 | 0.439 / 0.434 | 0.419 / 0.409 | 0.507 / 0.499 | 0.232 / 0.249 | 0.475 / 0.468 |
| scorejepa | `pred` | 0.360 / 0.344 | 0.386 / 0.363 | 0.388 / 0.323 | 0.402 / 0.312 | 0.241 / 0.179 | 0.363 / 0.346 | 0.309 / 0.244 |
| scorejepa | `embed` | 0.361 / 0.366 | 0.386 / 0.388 | 0.460 / 0.472 | 0.430 / 0.437 | 0.437 / 0.442 | 0.364 / 0.368 | 0.446 / 0.454 |
| scorejepa | `combined` | 0.366 / 0.366 | 0.390 / 0.387 | 0.463 / 0.467 | 0.439 / 0.435 | 0.431 / 0.436 | 0.368 / 0.368 | 0.444 / 0.448 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### The readings of the 45 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 45)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `midjepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `dpc` | the default version `lejepa`, trained | behind | not separated | behind | not separated | ahead | 2 behind, 2 not separated, 1 ahead |
| `scorejepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `midjepa` | its zero-epoch control | not separated | not separated | training helps | training helps | training helps | 3 training helps, 2 not separated |
| `dpc` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `scorejepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `midjepa` | `lewm`, trained | not separated | not separated | behind | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `dpc` | `lewm`, trained | behind | not separated | behind | behind | ahead | 3 behind, 1 not separated, 1 ahead |
| `scorejepa` | `lewm`, trained | behind | behind | not separated | not separated | ahead | 2 behind, 2 not separated, 1 ahead |

#### The 45 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 45) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `midjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.390 / 0.351 | +0.039 [+0.016, +0.065] | 102 / 77 | 0.034 | 0.483 | not separated |
| 2 | A | `midjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.396 / 0.363 | +0.033 [-0.033, +0.120] | 12 / 8 | 0.430 | 1.000 | not separated |
| 3 | A | `midjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.375 / 0.378 | -0.003 [-0.037, +0.032] | 178 / 170 | 0.430 | 1.000 | not separated |
| 4 | A | `midjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.392 / 0.337 | +0.056 [-0.032, +0.141] | 31 / 16 | 0.028 | 0.427 | not separated |
| 5 | A | `midjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.299 / 0.177 | +0.122 [+0.093, +0.152] | 303 / 165 | <0.001 | <0.001 | ahead |
| 6 | A | `dpc` | the default version `lejepa`, trained | M-Eva | 180 | 0.208 / 0.351 | -0.143 [-0.190, -0.097] | 72 / 108 | <0.001 | <0.001 | behind |
| 7 | A | `dpc` | the default version `lejepa`, trained | M-Tuning | 20 | 0.309 / 0.363 | -0.054 [-0.177, +0.059] | 10 / 10 | 0.674 | 1.000 | not separated |
| 8 | A | `dpc` | the default version `lejepa`, trained | U-Eva | 350 | 0.291 / 0.378 | -0.087 [-0.126, -0.048] | 171 / 176 | 0.001 | 0.029 | behind |
| 9 | A | `dpc` | the default version `lejepa`, trained | U-Tuning | 48 | 0.283 / 0.337 | -0.053 [-0.136, +0.024] | 24 / 24 | 0.357 | 1.000 | not separated |
| 10 | A | `dpc` | the default version `lejepa`, trained | U-Rest | 472 | 0.316 / 0.177 | +0.139 [+0.111, +0.168] | 327 / 142 | <0.001 | <0.001 | ahead |
| 11 | A | `scorejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.360 / 0.351 | +0.009 [+0.002, +0.017] | 102 / 76 | 0.056 | 0.726 | not separated |
| 12 | A | `scorejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.386 / 0.363 | +0.023 [+0.004, +0.045] | 18 / 2 | 0.004 | 0.071 | not separated |
| 13 | A | `scorejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.388 / 0.378 | +0.010 [-0.006, +0.027] | 181 / 165 | 0.379 | 1.000 | not separated |
| 14 | A | `scorejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.065 [+0.015, +0.124] | 25 / 21 | 0.199 | 1.000 | not separated |
| 15 | A | `scorejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.241 / 0.177 | +0.064 [+0.043, +0.085] | 271 / 195 | <0.001 | <0.001 | ahead |
| 16 | B | `midjepa` | its zero-epoch control | M-Eva | 180 | 0.390 / 0.384 | +0.006 [-0.004, +0.018] | 89 / 84 | 0.332 | 1.000 | not separated |
| 17 | B | `midjepa` | its zero-epoch control | M-Tuning | 20 | 0.396 / 0.402 | -0.006 [-0.028, +0.017] | 10 / 9 | 0.968 | 1.000 | not separated |
| 18 | B | `midjepa` | its zero-epoch control | U-Eva | 350 | 0.375 / 0.327 | +0.048 [+0.032, +0.066] | 228 / 107 | <0.001 | <0.001 | training helps |
| 19 | B | `midjepa` | its zero-epoch control | U-Tuning | 48 | 0.392 / 0.309 | +0.083 [+0.037, +0.136] | 32 / 14 | <0.001 | 0.024 | training helps |
| 20 | B | `midjepa` | its zero-epoch control | U-Rest | 472 | 0.299 / 0.239 | +0.060 [+0.046, +0.076] | 314 / 124 | <0.001 | <0.001 | training helps |
| 21 | B | `dpc` | its zero-epoch control | M-Eva | 180 | 0.208 / 0.148 | +0.060 [+0.027, +0.093] | 133 / 47 | <0.001 | <0.001 | training helps |
| 22 | B | `dpc` | its zero-epoch control | M-Tuning | 20 | 0.309 / 0.183 | +0.127 [+0.015, +0.243] | 17 / 3 | 0.006 | 0.115 | not separated |
| 23 | B | `dpc` | its zero-epoch control | U-Eva | 350 | 0.291 / 0.207 | +0.084 [+0.049, +0.120] | 235 / 115 | <0.001 | <0.001 | training helps |
| 24 | B | `dpc` | its zero-epoch control | U-Tuning | 48 | 0.283 / 0.166 | +0.117 [+0.045, +0.196] | 34 / 14 | 0.002 | 0.045 | training helps |
| 25 | B | `dpc` | its zero-epoch control | U-Rest | 472 | 0.316 / 0.097 | +0.219 [+0.191, +0.249] | 389 / 83 | <0.001 | <0.001 | training helps |
| 26 | B | `scorejepa` | its zero-epoch control | M-Eva | 180 | 0.360 / 0.344 | +0.016 [+0.009, +0.023] | 125 / 49 | <0.001 | <0.001 | training helps |
| 27 | B | `scorejepa` | its zero-epoch control | M-Tuning | 20 | 0.386 / 0.363 | +0.023 [+0.002, +0.047] | 15 / 5 | 0.015 | 0.245 | not separated |
| 28 | B | `scorejepa` | its zero-epoch control | U-Eva | 350 | 0.388 / 0.323 | +0.065 [+0.048, +0.084] | 236 / 107 | <0.001 | <0.001 | training helps |
| 29 | B | `scorejepa` | its zero-epoch control | U-Tuning | 48 | 0.402 / 0.312 | +0.090 [+0.035, +0.156] | 35 / 11 | <0.001 | 0.004 | training helps |
| 30 | B | `scorejepa` | its zero-epoch control | U-Rest | 472 | 0.241 / 0.179 | +0.062 [+0.045, +0.080] | 272 / 180 | <0.001 | <0.001 | training helps |
| 31 | C | `midjepa` | `lewm`, trained | M-Eva | 180 | 0.390 / 0.386 | +0.004 [-0.018, +0.027] | 87 / 93 | 0.296 | 1.000 | not separated |
| 32 | C | `midjepa` | `lewm`, trained | M-Tuning | 20 | 0.396 / 0.441 | -0.045 [-0.113, +0.028] | 9 / 11 | 0.231 | 1.000 | not separated |
| 33 | C | `midjepa` | `lewm`, trained | U-Eva | 350 | 0.375 / 0.394 | -0.019 [-0.046, +0.008] | 147 / 201 | 0.001 | 0.029 | behind |
| 34 | C | `midjepa` | `lewm`, trained | U-Tuning | 48 | 0.392 / 0.398 | -0.006 [-0.080, +0.059] | 25 / 23 | 0.851 | 1.000 | not separated |
| 35 | C | `midjepa` | `lewm`, trained | U-Rest | 472 | 0.299 / 0.213 | +0.087 [+0.061, +0.114] | 247 / 218 | <0.001 | 0.003 | ahead |
| 36 | C | `dpc` | `lewm`, trained | M-Eva | 180 | 0.208 / 0.386 | -0.179 [-0.224, -0.135] | 53 / 127 | <0.001 | <0.001 | behind |
| 37 | C | `dpc` | `lewm`, trained | M-Tuning | 20 | 0.309 / 0.441 | -0.132 [-0.242, -0.039] | 5 / 15 | 0.008 | 0.141 | not separated |
| 38 | C | `dpc` | `lewm`, trained | U-Eva | 350 | 0.291 / 0.394 | -0.103 [-0.136, -0.071] | 128 / 218 | <0.001 | <0.001 | behind |
| 39 | C | `dpc` | `lewm`, trained | U-Tuning | 48 | 0.283 / 0.398 | -0.115 [-0.180, -0.059] | 14 / 34 | <0.001 | 0.005 | behind |
| 40 | C | `dpc` | `lewm`, trained | U-Rest | 472 | 0.316 / 0.213 | +0.104 [+0.077, +0.132] | 292 / 175 | <0.001 | <0.001 | ahead |
| 41 | C | `scorejepa` | `lewm`, trained | M-Eva | 180 | 0.360 / 0.386 | -0.026 [-0.037, -0.016] | 50 / 130 | <0.001 | <0.001 | behind |
| 42 | C | `scorejepa` | `lewm`, trained | M-Tuning | 20 | 0.386 / 0.441 | -0.056 [-0.088, -0.026] | 5 / 15 | 0.002 | 0.049 | behind |
| 43 | C | `scorejepa` | `lewm`, trained | U-Eva | 350 | 0.388 / 0.394 | -0.006 [-0.020, +0.008] | 148 / 198 | 0.004 | 0.071 | not separated |
| 44 | C | `scorejepa` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.003 [-0.030, +0.036] | 26 / 20 | 0.789 | 1.000 | not separated |
| 45 | C | `scorejepa` | `lewm`, trained | U-Rest | 472 | 0.241 / 0.213 | +0.028 [+0.013, +0.045] | 271 / 193 | <0.001 | 0.001 | ahead |

#### Not tested: place of each version among the 37 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|
| `midjepa` | 0.390, 4 of 37 | 0.396, 10 of 37 | 0.375, 16 of 37 | 0.392, 8 of 37 | 0.299, 3 of 37 | 0.391, 6 of 37 | 0.335, 3 of 37 |
| `dpc` | 0.208, 36 of 37 | 0.309, 35 of 37 | 0.291, 35 of 37 | 0.283, 35 of 37 | 0.316, 2 of 37 | 0.218, 36 of 37 | 0.304, 8 of 37 |
| `scorejepa` | 0.360, 13 of 37 | 0.386, 13 of 37 | 0.388, 10 of 37 | 0.402, 2 of 37 | 0.241, 7 of 37 | 0.363, 13 of 37 | 0.309, 6 of 37 |
| first of the 37 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 | straight 0.429 | lenepa 0.348 |
| the default version `lejepa` | 0.351, 17 of 37 | 0.363, 22 of 37 | 0.378, 15 of 37 | 0.337, 18 of 37 | 0.177, 19 of 37 | 0.352, 17 of 37 | 0.267, 18 of 37 |
| `lewm` | 0.386, 6 of 37 | 0.441, 5 of 37 | 0.394, 7 of 37 | 0.398, 5 of 37 | 0.213, 11 of 37 | 0.392, 5 of 37 | 0.296, 10 of 37 |

#### Not tested: time to fit and to score the trained runs on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `midjepa` | 1070 | 2.06 | 6.9 | 0.72 | 0.45 | 1.10 |
| `dpc` | 1070 | 1.84 | 6.2 | 0.38 | 0.45 | 0.98 |
| `scorejepa` | 1070 | 1.37 | 4.6 | 0.68 | 0.45 | 0.73 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | midjepa | dpc | scorejepa | highest |
|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.187 | 0.233 | 0.185 | lewm |
| Exathlon | 27 | 0.898 | 0.901 | 0.823 | 0.286 | 0.901 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.554 | 0.156 | 0.298 | midjepa |
| GHL | 25 | 0.015 | 0.014 | 0.011 | 0.016 | 0.014 | dpc |
| SMD | 22 | 0.434 | 0.436 | 0.441 | 0.158 | 0.456 | scorejepa |
| MSL | 16 | 0.399 | 0.438 | 0.422 | 0.224 | 0.404 | lewm |
| MITDB | 13 | 0.074 | 0.121 | 0.123 | 0.103 | 0.116 | midjepa |
| TAO | 13 | 0.841 | 0.870 | 0.894 | 0.844 | 0.868 | midjepa |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.094 | 0.163 | 0.131 | dpc |
| CATSv2 | 6 | 0.161 | 0.171 | 0.205 | 0.066 | 0.116 | midjepa |
| LTDB | 5 | 0.295 | 0.409 | 0.320 | 0.329 | 0.317 | lewm |
| SWaT | 2 | 0.357 | 0.338 | 0.261 | 0.357 | 0.352 | lejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.091 | 0.028 | 0.107 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.228 | 0.236 | 0.176 | dpc |
| Genesis | 1 | 0.030 | 0.211 | 0.042 | 0.093 | 0.019 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.530 | 0.176 | 0.032 | midjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.245 | 0.066 | 0.418 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.391 | 0.218 | 0.363 | lewm |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | midjepa | dpc | scorejepa | highest |
|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.384 | 0.421 | 0.260 | dpc |
| UCR | 228 | 0.036 | 0.089 | 0.044 | 0.063 | 0.038 | lewm |
| WSD | 111 | 0.265 | 0.383 | 0.462 | 0.414 | 0.477 | scorejepa |
| SMD | 38 | 0.506 | 0.689 | 0.763 | 0.558 | 0.679 | midjepa |
| Exathlon | 32 | 0.923 | 0.787 | 0.764 | 0.287 | 0.860 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.077 | 0.169 | 0.657 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.359 | 0.210 | 0.269 | midjepa |
| Stock | 20 | 0.719 | 0.694 | 0.713 | 0.697 | 0.744 | scorejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.203 | 0.272 | 0.187 | lewm |
| SMAP | 19 | 0.448 | 0.488 | 0.671 | 0.332 | 0.413 | midjepa |
| IOPS | 17 | 0.375 | 0.328 | 0.308 | 0.238 | 0.395 | scorejepa |
| TODS | 15 | 0.487 | 0.488 | 0.478 | 0.510 | 0.463 | dpc |
| NEK | 9 | 0.947 | 0.932 | 0.872 | 0.773 | 0.928 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.596 | 0.223 | 0.343 | midjepa |
| MGAB | 9 | 0.008 | 0.182 | 0.007 | 0.018 | 0.017 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.358 | 0.311 | 0.333 | lewm |
| MITDB | 8 | 0.101 | 0.168 | 0.141 | 0.112 | 0.132 | lewm |
| SED | 3 | 0.048 | 0.067 | 0.046 | 0.054 | 0.048 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.901 | 0.928 | 0.917 | dpc |
| CATSv2 | 1 | 0.259 | 0.339 | 0.286 | 0.307 | 0.296 | lewm |
| SWaT | 1 | 0.428 | 0.413 | 0.320 | 0.233 | 0.342 | lejepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.432 | 0.351 | 0.450 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.079 | 0.086 | 0.089 | scorejepa |
| all | 870 | 0.267 | 0.296 | 0.335 | 0.304 | 0.309 | midjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| midjepa | 0.768 / 0.738 | 0.940 / 0.943 | 0.896 / 0.925 | 0.520 / 0.490 | 0.861 / 0.873 | 0.848 / 0.861 | 0.600 / 0.667 | 0.642 / 0.642 | 0.666 / 0.683 |
| dpc | 0.912 / 0.500 | 0.955 / 0.952 | 0.948 / 0.924 | 0.280 / 0.503 | 0.484 / 0.650 | 0.394 / 0.642 | 0.552 / 0.545 | 0.623 / 0.584 | 0.609 / 0.623 |
| scorejepa | 0.839 / 0.761 | 0.942 / 0.943 | 0.897 / 0.863 | 0.764 / 0.809 | 0.879 / 0.873 | 0.850 / 0.867 | 0.618 / 0.593 | 0.643 / 0.642 | 0.644 / 0.621 |

#### Small benchmarks: the readings of the 27 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 27)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `midjepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `dpc` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `scorejepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `midjepa` | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `dpc` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `scorejepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `midjepa` | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `dpc` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `scorejepa` | `lewm`, trained | behind | not separated | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 27 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 27) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `midjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.768 / 0.941 | -0.173 [-0.243, -0.106] | 0 / 15 | <0.001 | 0.001 | behind |
| 2 | A | `midjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.520 / 0.825 | -0.305 [-0.348, -0.260] | 0 / 16 | <0.001 | <0.001 | behind |
| 3 | A | `midjepa` | the default version `lejepa`, trained | NAB | 7 | 0.600 / 0.628 | -0.028 [-0.178, +0.101] | 3 / 4 | 0.938 | 1.000 | not separated |
| 4 | A | `dpc` | the default version `lejepa`, trained | synthetic | 15 | 0.912 / 0.941 | -0.030 [-0.060, -0.004] | 4 / 11 | 0.064 | 0.828 | not separated |
| 5 | A | `dpc` | the default version `lejepa`, trained | SKAB | 16 | 0.280 / 0.825 | -0.545 [-0.645, -0.437] | 0 / 16 | <0.001 | <0.001 | behind |
| 6 | A | `dpc` | the default version `lejepa`, trained | NAB | 7 | 0.552 / 0.628 | -0.076 [-0.152, -0.010] | 2 / 5 | 0.109 | 1.000 | not separated |
| 7 | A | `scorejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.839 / 0.941 | -0.103 [-0.166, -0.048] | 0 / 15 | <0.001 | 0.001 | behind |
| 8 | A | `scorejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.764 / 0.825 | -0.061 [-0.085, -0.037] | 2 / 14 | <0.001 | 0.006 | behind |
| 9 | A | `scorejepa` | the default version `lejepa`, trained | NAB | 7 | 0.618 / 0.628 | -0.010 [-0.060, +0.046] | 3 / 4 | 0.812 | 1.000 | not separated |
| 10 | B | `midjepa` | its zero-epoch control | synthetic | 15 | 0.768 / 0.738 | +0.030 [-0.012, +0.079] | 10 / 5 | 0.359 | 1.000 | not separated |
| 11 | B | `midjepa` | its zero-epoch control | SKAB | 16 | 0.520 / 0.490 | +0.031 [+0.016, +0.044] | 13 / 3 | 0.003 | 0.045 | training helps |
| 12 | B | `midjepa` | its zero-epoch control | NAB | 7 | 0.600 / 0.667 | -0.066 [-0.159, +0.039] | 1 / 6 | 0.219 | 1.000 | not separated |
| 13 | B | `dpc` | its zero-epoch control | synthetic | 15 | 0.912 / 0.500 | +0.412 [+0.355, +0.473] | 15 / 0 | <0.001 | 0.001 | training helps |
| 14 | B | `dpc` | its zero-epoch control | SKAB | 16 | 0.280 / 0.503 | -0.223 [-0.344, -0.091] | 3 / 13 | 0.008 | 0.107 | not separated |
| 15 | B | `dpc` | its zero-epoch control | NAB | 7 | 0.552 / 0.545 | +0.007 [-0.160, +0.192] | 4 / 3 | 0.938 | 1.000 | not separated |
| 16 | B | `scorejepa` | its zero-epoch control | synthetic | 15 | 0.839 / 0.761 | +0.078 [+0.030, +0.133] | 12 / 3 | 0.002 | 0.036 | training helps |
| 17 | B | `scorejepa` | its zero-epoch control | SKAB | 16 | 0.764 / 0.809 | -0.045 [-0.064, -0.022] | 1 / 15 | 0.005 | 0.077 | not separated |
| 18 | B | `scorejepa` | its zero-epoch control | NAB | 7 | 0.618 / 0.593 | +0.025 [-0.009, +0.052] | 6 / 1 | 0.219 | 1.000 | not separated |
| 19 | C | `midjepa` | `lewm`, trained | synthetic | 15 | 0.768 / 0.933 | -0.165 [-0.237, -0.096] | 0 / 15 | <0.001 | 0.001 | behind |
| 20 | C | `midjepa` | `lewm`, trained | SKAB | 16 | 0.520 / 0.726 | -0.206 [-0.283, -0.133] | 2 / 14 | <0.001 | 0.004 | behind |
| 21 | C | `midjepa` | `lewm`, trained | NAB | 7 | 0.600 / 0.622 | -0.022 [-0.175, +0.124] | 4 / 3 | 0.812 | 1.000 | not separated |
| 22 | C | `dpc` | `lewm`, trained | synthetic | 15 | 0.912 / 0.933 | -0.021 [-0.044, -0.003] | 3 / 12 | 0.064 | 0.828 | not separated |
| 23 | C | `dpc` | `lewm`, trained | SKAB | 16 | 0.280 / 0.726 | -0.446 [-0.539, -0.352] | 0 / 16 | <0.001 | <0.001 | behind |
| 24 | C | `dpc` | `lewm`, trained | NAB | 7 | 0.552 / 0.622 | -0.070 [-0.161, +0.010] | 2 / 5 | 0.297 | 1.000 | not separated |
| 25 | C | `scorejepa` | `lewm`, trained | synthetic | 15 | 0.839 / 0.933 | -0.095 [-0.165, -0.034] | 2 / 13 | 0.003 | 0.045 | behind |
| 26 | C | `scorejepa` | `lewm`, trained | SKAB | 16 | 0.764 / 0.726 | +0.038 [-0.020, +0.096] | 10 / 6 | 0.252 | 1.000 | not separated |
| 27 | C | `scorejepa` | `lewm`, trained | NAB | 7 | 0.618 / 0.622 | -0.004 [-0.068, +0.040] | 5 / 2 | 0.469 | 1.000 | not separated |
