Coverage: the version trained, trained with the score `action`, and with zero epochs and the score `action`, with the seeds 42, 0 and 1 on 5 lists (1070 series), 45 runs; every run has every series; series with an error: 0; fitting and scoring took 11.3 hours in all; largest GPU memory of a run 1.7 GB.

#### Series whose `pred` score is not finite at some timestamps (11 series; the evaluation sets such a value to the median of the finite scores of the series)

| reading | series | runs with such values | values that are not finite, per run |
|---|---|---|---|
| `intact-4od-jepa [action]` | 129_OPPORTUNITY_id_1_HumanActivity_tr_1801_1st_1901.csv | 6 of 6 | 4596 |
| `intact-4od-jepa [action]` | 130_OPPORTUNITY_id_2_HumanActivity_tr_1045_1st_1145.csv | 6 of 6 | 867 |
| `intact-4od-jepa [action]` | 132_OPPORTUNITY_id_4_HumanActivity_tr_895_1st_995.csv | 6 of 6 | 2337 |
| `intact-4od-jepa [action]` | 134_OPPORTUNITY_id_6_HumanActivity_tr_1477_1st_1577.csv | 6 of 6 | 4550 |
| `intact-4od-jepa [action]` | 135_OPPORTUNITY_id_7_HumanActivity_tr_2085_1st_2185.csv | 6 of 6 | 3822 |
| `intact-4od-jepa [action]` | 136_OPPORTUNITY_id_8_HumanActivity_tr_1495_1st_1595.csv | 6 of 6 | 5056 |
| `intact-4od-jepa [action]` | 178_Exathlon_id_5_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 188_Exathlon_id_15_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 190_Exathlon_id_17_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 198_Exathlon_id_25_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 199_Exathlon_id_26_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The two readings of the version are one network after the same training, fitted in two runs: over all series and the three seeds their `embed` measures differ by at most 0.0000

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| intact-4od-jepa | `pred` | 0.388 / 0.369 | 0.435 / 0.391 | 0.407 / 0.309 | 0.406 / 0.304 | 0.236 / 0.143 | 0.393 / 0.371 | 0.314 / 0.219 |
| intact-4od-jepa | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.467 / 0.472 | 0.436 / 0.437 | 0.440 / 0.442 | 0.368 / 0.368 | 0.451 / 0.454 |
| intact-4od-jepa | `combined` | 0.384 / 0.373 | 0.410 / 0.396 | 0.485 / 0.473 | 0.453 / 0.439 | 0.446 / 0.436 | 0.387 / 0.376 | 0.462 / 0.451 |
| intact-4od-jepa [action] | `pred` | 0.306 / 0.338 | 0.367 / 0.353 | 0.367 / 0.348 | 0.378 / 0.331 | 0.404 / 0.336 | 0.312 / 0.340 | 0.388 / 0.341 |
| intact-4od-jepa [action] | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.467 / 0.472 | 0.436 / 0.437 | 0.440 / 0.442 | 0.368 / 0.368 | 0.451 / 0.454 |
| intact-4od-jepa [action] | `combined` | 0.365 / 0.370 | 0.401 / 0.381 | 0.485 / 0.476 | 0.469 / 0.440 | 0.449 / 0.443 | 0.368 / 0.371 | 0.465 / 0.456 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 35 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 35)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `intact-4od-jepa` | A | the default version `lejepa`, trained | ahead | not separated | ahead | ahead | ahead | 4 ahead, 1 not separated |
| `intact-4od-jepa [action]` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `intact-4od-jepa` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `intact-4od-jepa [action]` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `intact-4od-jepa` | C | `lewm`, trained | not separated | not separated | ahead | not separated | ahead | 3 not separated, 2 ahead |
| `intact-4od-jepa [action]` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `intact-4od-jepa [action]` | D | the default score of the version, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |

#### Seed 42: the 35 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 35) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.038 [+0.025, +0.051] | 122 / 58 | <0.001 | <0.001 | ahead |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.435 / 0.363 | +0.072 [+0.026, +0.122] | 14 / 6 | 0.014 | 0.245 | not separated |
| 3 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.407 / 0.378 | +0.029 [+0.010, +0.048] | 218 / 127 | <0.001 | <0.001 | ahead |
| 4 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.406 / 0.337 | +0.069 [+0.028, +0.116] | 35 / 11 | <0.001 | 0.007 | ahead |
| 5 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.236 / 0.177 | +0.059 [+0.041, +0.079] | 300 / 169 | <0.001 | <0.001 | ahead |
| 6 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M-Eva | 180 | 0.306 / 0.351 | -0.045 [-0.079, -0.012] | 92 / 88 | 0.635 | 1.000 | not separated |
| 7 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.367 / 0.363 | +0.004 [-0.085, +0.079] | 12 / 8 | 0.368 | 1.000 | not separated |
| 8 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Eva | 350 | 0.367 / 0.378 | -0.011 [-0.054, +0.031] | 190 / 158 | 0.415 | 1.000 | not separated |
| 9 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.378 / 0.337 | +0.042 [-0.059, +0.138] | 31 / 16 | 0.061 | 0.916 | not separated |
| 10 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Rest | 472 | 0.404 / 0.177 | +0.227 [+0.197, +0.258] | 372 / 94 | <0.001 | <0.001 | ahead |
| 11 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.020 [+0.007, +0.033] | 115 / 61 | <0.001 | <0.001 | training helps |
| 12 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.435 / 0.391 | +0.044 [+0.002, +0.095] | 12 / 8 | 0.312 | 1.000 | not separated |
| 13 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.407 / 0.309 | +0.098 [+0.077, +0.121] | 254 / 90 | <0.001 | <0.001 | training helps |
| 14 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.406 / 0.304 | +0.102 [+0.048, +0.165] | 30 / 16 | <0.001 | 0.006 | training helps |
| 15 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.236 / 0.143 | +0.093 [+0.073, +0.113] | 344 / 114 | <0.001 | <0.001 | training helps |
| 16 | B | `intact-4od-jepa [action]` | its zero-epoch control | M-Eva | 180 | 0.306 / 0.338 | -0.032 [-0.059, -0.007] | 101 / 78 | 0.696 | 1.000 | not separated |
| 17 | B | `intact-4od-jepa [action]` | its zero-epoch control | M-Tuning | 20 | 0.367 / 0.353 | +0.014 [-0.073, +0.092] | 13 / 7 | 0.312 | 1.000 | not separated |
| 18 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Eva | 350 | 0.367 / 0.348 | +0.019 [-0.007, +0.044] | 232 / 118 | <0.001 | <0.001 | training helps |
| 19 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Tuning | 48 | 0.378 / 0.331 | +0.047 [-0.015, +0.108] | 29 / 17 | 0.016 | 0.280 | not separated |
| 20 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Rest | 472 | 0.404 / 0.336 | +0.068 [+0.052, +0.085] | 359 / 110 | <0.001 | <0.001 | training helps |
| 21 | C | `intact-4od-jepa` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.002 [-0.004, +0.007] | 76 / 102 | 0.664 | 1.000 | not separated |
| 22 | C | `intact-4od-jepa` | `lewm`, trained | M-Tuning | 20 | 0.435 / 0.441 | -0.006 [-0.016, +0.003] | 5 / 15 | 0.123 | 1.000 | not separated |
| 23 | C | `intact-4od-jepa` | `lewm`, trained | U-Eva | 350 | 0.407 / 0.394 | +0.013 [+0.006, +0.021] | 202 / 139 | <0.001 | 0.001 | ahead |
| 24 | C | `intact-4od-jepa` | `lewm`, trained | U-Tuning | 48 | 0.406 / 0.398 | +0.008 [-0.010, +0.027] | 25 / 21 | 0.658 | 1.000 | not separated |
| 25 | C | `intact-4od-jepa` | `lewm`, trained | U-Rest | 472 | 0.236 / 0.213 | +0.024 [+0.016, +0.032] | 334 / 120 | <0.001 | <0.001 | ahead |
| 26 | C | `intact-4od-jepa [action]` | `lewm`, trained | M-Eva | 180 | 0.306 / 0.386 | -0.080 [-0.112, -0.050] | 60 / 120 | <0.001 | <0.001 | behind |
| 27 | C | `intact-4od-jepa [action]` | `lewm`, trained | M-Tuning | 20 | 0.367 / 0.441 | -0.074 [-0.149, -0.017] | 8 / 12 | 0.076 | 1.000 | not separated |
| 28 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Eva | 350 | 0.367 / 0.394 | -0.027 [-0.064, +0.009] | 158 / 190 | 0.189 | 1.000 | not separated |
| 29 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Tuning | 48 | 0.378 / 0.398 | -0.020 [-0.103, +0.054] | 28 / 20 | 0.389 | 1.000 | not separated |
| 30 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Rest | 472 | 0.404 / 0.213 | +0.192 [+0.163, +0.221] | 332 / 135 | <0.001 | <0.001 | ahead |
| 31 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M-Eva | 180 | 0.306 / 0.388 | -0.082 [-0.114, -0.052] | 70 / 110 | <0.001 | 0.001 | behind |
| 32 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M-Tuning | 20 | 0.367 / 0.435 | -0.068 [-0.143, -0.010] | 9 / 11 | 0.154 | 1.000 | not separated |
| 33 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Eva | 350 | 0.367 / 0.407 | -0.040 [-0.077, -0.004] | 159 / 189 | 0.049 | 0.785 | not separated |
| 34 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Tuning | 48 | 0.378 / 0.406 | -0.028 [-0.112, +0.047] | 24 / 23 | 0.604 | 1.000 | not separated |
| 35 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Rest | 472 | 0.404 / 0.236 | +0.168 [+0.141, +0.196] | 329 / 138 | <0.001 | <0.001 | ahead |

#### Seed 42: the 14 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 14; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 35, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 14) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.054] | 136 / 64 | <0.001 | <0.001 | ahead | [+0.007, +0.076] | yes |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U (870) | 870 | 0.314 / 0.267 | +0.048 [+0.034, +0.061] | 553 / 307 | <0.001 | <0.001 | ahead | [+0.004, +0.092] | yes |
| 3 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M (200) | 200 | 0.312 / 0.352 | -0.040 [-0.071, -0.010] | 104 / 96 | 0.839 | 1.000 | not separated | [-0.182, +0.054] | no |
| 4 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U (870) | 870 | 0.388 / 0.267 | +0.121 [+0.096, +0.147] | 593 / 268 | <0.001 | <0.001 | ahead | [-0.106, +0.237] | no |
| 5 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.010, +0.035] | 127 / 69 | <0.001 | <0.001 | training helps | [-0.006, +0.062] | no |
| 6 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.314 / 0.219 | +0.096 [+0.081, +0.110] | 628 / 220 | <0.001 | <0.001 | training helps | [+0.033, +0.210] | yes |
| 7 | B | `intact-4od-jepa [action]` | its zero-epoch control | M (200) | 200 | 0.312 / 0.340 | -0.028 [-0.053, -0.004] | 114 / 85 | 0.489 | 1.000 | not separated | [-0.129, +0.056] | no |
| 8 | B | `intact-4od-jepa [action]` | its zero-epoch control | U (870) | 870 | 0.388 / 0.341 | +0.047 [+0.033, +0.061] | 620 / 245 | <0.001 | <0.001 | training helps | [-0.043, +0.088] | no |
| 9 | C | `intact-4od-jepa` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.004, +0.006] | 81 / 117 | 0.373 | 1.000 | not separated | [-0.008, +0.009] | no |
| 10 | C | `intact-4od-jepa` | `lewm`, trained | U (870) | 870 | 0.314 / 0.296 | +0.018 [+0.013, +0.024] | 561 / 280 | <0.001 | <0.001 | ahead | [+0.002, +0.033] | yes |
| 11 | C | `intact-4od-jepa [action]` | `lewm`, trained | M (200) | 200 | 0.312 / 0.392 | -0.080 [-0.109, -0.052] | 68 / 132 | <0.001 | <0.001 | behind | [-0.205, -0.002] | yes |
| 12 | C | `intact-4od-jepa [action]` | `lewm`, trained | U (870) | 870 | 0.388 / 0.296 | +0.092 [+0.069, +0.115] | 518 / 345 | <0.001 | <0.001 | ahead | [-0.111, +0.222] | no |
| 13 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M (200) | 200 | 0.312 / 0.393 | -0.081 [-0.109, -0.053] | 79 / 121 | <0.001 | <0.001 | behind | [-0.205, -0.005] | yes |
| 14 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U (870) | 870 | 0.388 / 0.314 | +0.073 [+0.051, +0.096] | 512 / 350 | <0.001 | <0.001 | ahead | [-0.123, +0.193] | no |

#### The seeds 0 and 1: the 14 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `intact-4od-jepa` | the default version `lejepa`, trained | M (200) | 200 | 0.390 / 0.352 | +0.038 [+0.026, +0.049] | 139 / 61 | <0.001 | <0.001 | ahead | [+0.006, +0.071] | yes |
| 2 | A2 | `intact-4od-jepa` | the default version `lejepa`, trained | U (870) | 870 | 0.323 / 0.266 | +0.057 [+0.046, +0.067] | 612 / 251 | <0.001 | <0.001 | ahead | [+0.018, +0.108] | yes |
| 3 | A2 | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M (200) | 200 | 0.310 / 0.352 | -0.042 [-0.075, -0.011] | 106 / 94 | 0.835 | 0.835 | not separated | [-0.184, +0.055] | no |
| 4 | A2 | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U (870) | 870 | 0.384 / 0.266 | +0.118 [+0.093, +0.144] | 603 / 259 | <0.001 | <0.001 | ahead | [-0.112, +0.232] | no |
| 5 | B2 | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.390 / 0.361 | +0.029 [+0.018, +0.041] | 140 / 59 | <0.001 | <0.001 | training helps | [+0.004, +0.066] | yes |
| 6 | B2 | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.323 / 0.238 | +0.085 [+0.074, +0.097] | 667 / 193 | <0.001 | <0.001 | training helps | [+0.036, +0.162] | yes |
| 7 | B2 | `intact-4od-jepa [action]` | its zero-epoch control | M (200) | 200 | 0.310 / 0.339 | -0.029 [-0.056, -0.004] | 118 / 81 | 0.312 | 0.312 | not separated | [-0.137, +0.055] | no |
| 8 | B2 | `intact-4od-jepa [action]` | its zero-epoch control | U (870) | 870 | 0.384 / 0.331 | +0.053 [+0.039, +0.066] | 629 / 236 | <0.001 | <0.001 | training helps | [-0.038, +0.095] | no |
| 9 | C2 | `intact-4od-jepa` | `lewm`, trained | M (200) | 200 | 0.390 / 0.390 | +0.000 [-0.004, +0.005] | 90 / 109 | 0.499 | 0.499 | not separated | [-0.008, +0.008] | no |
| 10 | C2 | `intact-4od-jepa` | `lewm`, trained | U (870) | 870 | 0.323 / 0.307 | +0.016 [+0.012, +0.020] | 567 / 283 | <0.001 | <0.001 | ahead | [-0.000, +0.027] | no |
| 11 | C2 | `intact-4od-jepa [action]` | `lewm`, trained | M (200) | 200 | 0.310 / 0.390 | -0.080 [-0.110, -0.051] | 77 / 123 | <0.001 | <0.001 | behind | [-0.211, +0.002] | no |
| 12 | C2 | `intact-4od-jepa [action]` | `lewm`, trained | U (870) | 870 | 0.384 / 0.307 | +0.077 [+0.054, +0.100] | 528 / 335 | <0.001 | <0.001 | ahead | [-0.150, +0.208] | no |
| 13 | D2 | `intact-4od-jepa [action]` | the default score of the version, trained | M (200) | 200 | 0.310 / 0.390 | -0.080 [-0.109, -0.051] | 83 / 117 | <0.001 | <0.001 | behind | [-0.210, -0.000] | yes |
| 14 | D2 | `intact-4od-jepa [action]` | the default score of the version, trained | U (870) | 870 | 0.384 / 0.323 | +0.061 [+0.039, +0.084] | 517 / 345 | <0.001 | <0.001 | ahead | [-0.153, +0.183] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (14 of 14 repeated)

| comparison | version | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|
| A | `intact-4od-jepa` | M (200) | ahead | ahead | yes |
| A | `intact-4od-jepa` | U (870) | ahead | ahead | yes |
| A | `intact-4od-jepa [action]` | M (200) | not separated | not separated | yes |
| A | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |
| B | `intact-4od-jepa` | M (200) | training helps | training helps | yes |
| B | `intact-4od-jepa` | U (870) | training helps | training helps | yes |
| B | `intact-4od-jepa [action]` | M (200) | not separated | not separated | yes |
| B | `intact-4od-jepa [action]` | U (870) | training helps | training helps | yes |
| C | `intact-4od-jepa` | M (200) | not separated | not separated | yes |
| C | `intact-4od-jepa` | U (870) | ahead | ahead | yes |
| C | `intact-4od-jepa [action]` | M (200) | behind | behind | yes |
| C | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |
| D | `intact-4od-jepa [action]` | M (200) | behind | behind | yes |
| D | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |

#### Not in the plan: mean VUS-PR of `pred` on the 11 multivariate series where the score `action` is not finite at some timestamps, and on the other multivariate series

| seeds | run | [action], the 11 series | default score, the 11 series | [action], the other 189 | default score, the other 189 | `lewm`, the other 189 |
|---|---|---|---|---|---|---|
| seed 42 | trained | 0.121 | 0.239 | 0.323 | 0.402 | 0.401 |
| seed 42 | zero epochs | 0.158 | 0.239 | 0.350 | 0.378 | 0.378 |
| the seeds 0 and 1 | trained | 0.125 | 0.240 | 0.321 | 0.399 | 0.399 |
| the seeds 0 and 1 | zero epochs | 0.158 | 0.239 | 0.349 | 0.368 | 0.368 |

#### Exploratory, after the results were read: the multivariate runs with the score `action` repeated after that score was made finite (a patch at which the operator overflows now gets a large finite score). Mean VUS-PR of `pred`; 12 series differ in some run, of which 11 are among the 11; series with a score that is not finite in the repeated runs: 0

| seed | run | as planned, the 11 series | finite, the 11 series | as planned, all 200 | finite, all 200 | series whose measure differs |
|---|---|---|---|---|---|---|
| 42 | trained | 0.121 | 0.083 | 0.312 | 0.310 | 12 |
| 42 | zero epochs | 0.158 | 0.085 | 0.340 | 0.336 | 11 |
| 0 | trained | 0.119 | 0.083 | 0.309 | 0.307 | 12 |
| 0 | zero epochs | 0.158 | 0.085 | 0.338 | 0.334 | 11 |
| 1 | trained | 0.130 | 0.084 | 0.311 | 0.309 | 12 |
| 1 | zero epochs | 0.157 | 0.085 | 0.339 | 0.335 | 11 |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| intact-4od-jepa | trained | 0.393 | 0.388 | 0.392 | 0.391 | 0.314 | 0.331 | 0.314 | 0.320 |
| intact-4od-jepa | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| intact-4od-jepa [action] | trained | 0.312 | 0.309 | 0.311 | 0.311 | 0.388 | 0.383 | 0.384 | 0.385 |
| intact-4od-jepa [action] | zero epochs | 0.340 | 0.338 | 0.339 | 0.339 | 0.341 | 0.348 | 0.314 | 0.334 |

#### Not tested: place of each reading among the 41 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `intact-4od-jepa` | seed 42 | 0.393, 4 of 42 (first: straight 0.429; `lejepa` 19., `lewm` 6.) | 0.314, 6 of 42 (first: lenepa 0.348; `lejepa` 22., `lewm` 11.) |
| `intact-4od-jepa [action]` | seed 42 | 0.312, 24 of 42 (first: straight 0.429; `lejepa` 18., `lewm` 5.) | 0.388, 1 of 42 (first: intact-4od-jepa [action] 0.388; `lejepa` 22., `lewm` 11.) |
| `intact-4od-jepa` | mean of the seeds 42, 0 and 1 | 0.391, 5 of 42 (first: straight 0.426; `lejepa` 19., `lewm` 6.) | 0.320, 7 of 42 (first: lindjepa 0.348; `lejepa` 23., `lewm` 10.) |
| `intact-4od-jepa [action]` | mean of the seeds 42, 0 and 1 | 0.311, 25 of 42 (first: straight 0.426; `lejepa` 18., `lewm` 5.) | 0.385, 1 of 42 (first: intact-4od-jepa [action] 0.385; `lejepa` 23., `lewm` 10.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `intact-4od-jepa` | 1070 | 1.48 | 5.0 | 0.28 | 0.46 | 0.79 |
| `intact-4od-jepa [action]` | 1070 | 1.47 | 5.0 | 0.29 | 1.65 | 0.79 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | intact-4od-jepa | intact-4od-jepa [action] | highest |
|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.287 | 0.280 | intact-4od-jepa |
| Exathlon | 27 | 0.898 | 0.901 | 0.896 | 0.441 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.380 | 0.345 | intact-4od-jepa |
| GHL | 25 | 0.015 | 0.014 | 0.012 | 0.017 | intact-4od-jepa [action] |
| SMD | 22 | 0.434 | 0.436 | 0.443 | 0.417 | intact-4od-jepa |
| MSL | 16 | 0.399 | 0.438 | 0.438 | 0.377 | intact-4od-jepa |
| MITDB | 13 | 0.074 | 0.121 | 0.115 | 0.052 | lewm |
| TAO | 13 | 0.841 | 0.870 | 0.861 | 0.879 | intact-4od-jepa [action] |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.131 | 0.072 | lewm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.108 | 0.146 | lewm |
| LTDB | 5 | 0.295 | 0.409 | 0.437 | 0.383 | intact-4od-jepa |
| SWaT | 2 | 0.357 | 0.338 | 0.377 | 0.205 | intact-4od-jepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.096 | 0.072 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.222 | 0.230 | intact-4od-jepa [action] |
| Genesis | 1 | 0.030 | 0.211 | 0.158 | 0.019 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.042 | 0.379 | intact-4od-jepa [action] |
| Daphnet | 1 | 0.438 | 0.334 | 0.337 | 0.298 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.393 | 0.312 | intact-4od-jepa |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | intact-4od-jepa | intact-4od-jepa [action] | highest |
|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.240 | 0.540 | intact-4od-jepa [action] |
| UCR | 228 | 0.036 | 0.089 | 0.094 | 0.127 | intact-4od-jepa [action] |
| WSD | 111 | 0.265 | 0.383 | 0.411 | 0.519 | intact-4od-jepa [action] |
| SMD | 38 | 0.506 | 0.689 | 0.654 | 0.533 | lewm |
| Exathlon | 32 | 0.923 | 0.787 | 0.857 | 0.400 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.625 | 0.070 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.297 | 0.269 | intact-4od-jepa |
| Stock | 20 | 0.719 | 0.694 | 0.691 | 0.689 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.303 | 0.252 | intact-4od-jepa |
| SMAP | 19 | 0.448 | 0.488 | 0.492 | 0.488 | intact-4od-jepa |
| IOPS | 17 | 0.375 | 0.328 | 0.386 | 0.362 | intact-4od-jepa |
| TODS | 15 | 0.487 | 0.488 | 0.510 | 0.806 | intact-4od-jepa [action] |
| NEK | 9 | 0.947 | 0.932 | 0.935 | 0.816 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.413 | 0.375 | intact-4od-jepa |
| MGAB | 9 | 0.008 | 0.182 | 0.117 | 0.339 | intact-4od-jepa [action] |
| LTDB | 9 | 0.316 | 0.413 | 0.394 | 0.422 | intact-4od-jepa [action] |
| MITDB | 8 | 0.101 | 0.168 | 0.165 | 0.074 | lewm |
| SED | 3 | 0.048 | 0.067 | 0.057 | 0.167 | intact-4od-jepa [action] |
| TAO | 3 | 0.911 | 0.889 | 0.886 | 0.886 | lejepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.336 | 0.327 | lewm |
| SWaT | 1 | 0.428 | 0.413 | 0.467 | 0.217 | intact-4od-jepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.424 | 0.243 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.083 | 0.075 | intact-4od-jepa |
| all | 870 | 0.267 | 0.296 | 0.314 | 0.388 | intact-4od-jepa [action] |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| intact-4od-jepa | 0.931 / 0.799 | 0.941 / 0.943 | 0.948 / 0.888 | 0.670 / 0.810 | 0.890 / 0.873 | 0.855 / 0.868 | 0.617 / 0.661 | 0.640 / 0.642 | 0.653 / 0.662 |
| intact-4od-jepa [action] | 0.843 / 0.861 | 0.941 / 0.943 | 0.931 / 0.921 | 0.528 / 0.491 | 0.890 / 0.873 | 0.884 / 0.867 | 0.602 / 0.525 | 0.640 / 0.642 | 0.651 / 0.613 |

#### Small benchmarks: the readings of the 21 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 21)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `intact-4od-jepa` | A | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `intact-4od-jepa [action]` | A | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `intact-4od-jepa` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `intact-4od-jepa [action]` | B | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `intact-4od-jepa` | C | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `intact-4od-jepa [action]` | C | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `intact-4od-jepa [action]` | D | the default score of the version, trained | behind | not separated | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 21 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 21) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | synthetic | 15 | 0.931 / 0.941 | -0.011 [-0.026, +0.004] | 5 / 10 | 0.121 | 1.000 | not separated |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | SKAB | 16 | 0.670 / 0.825 | -0.155 [-0.221, -0.091] | 3 / 13 | <0.001 | 0.012 | behind |
| 3 | A | `intact-4od-jepa` | the default version `lejepa`, trained | NAB | 7 | 0.617 / 0.628 | -0.011 [-0.077, +0.059] | 3 / 4 | 0.812 | 1.000 | not separated |
| 4 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | synthetic | 15 | 0.843 / 0.941 | -0.098 [-0.141, -0.054] | 1 / 14 | 0.001 | 0.017 | behind |
| 5 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | SKAB | 16 | 0.528 / 0.825 | -0.297 [-0.357, -0.235] | 0 / 16 | <0.001 | <0.001 | behind |
| 6 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | NAB | 7 | 0.602 / 0.628 | -0.026 [-0.086, +0.033] | 2 / 5 | 0.688 | 1.000 | not separated |
| 7 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.931 / 0.799 | +0.132 [+0.078, +0.189] | 15 / 0 | <0.001 | 0.001 | training helps |
| 8 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.670 / 0.810 | -0.140 [-0.229, -0.051] | 4 / 12 | 0.011 | 0.143 | not separated |
| 9 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.617 / 0.661 | -0.043 [-0.140, +0.061] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | B | `intact-4od-jepa [action]` | its zero-epoch control | synthetic | 15 | 0.843 / 0.861 | -0.017 [-0.072, +0.037] | 8 / 7 | 0.639 | 1.000 | not separated |
| 11 | B | `intact-4od-jepa [action]` | its zero-epoch control | SKAB | 16 | 0.528 / 0.491 | +0.037 [+0.009, +0.064] | 12 / 4 | 0.021 | 0.257 | not separated |
| 12 | B | `intact-4od-jepa [action]` | its zero-epoch control | NAB | 7 | 0.602 / 0.525 | +0.078 [-0.007, +0.170] | 5 / 2 | 0.156 | 1.000 | not separated |
| 13 | C | `intact-4od-jepa` | `lewm`, trained | synthetic | 15 | 0.931 / 0.933 | -0.003 [-0.007, +0.001] | 5 / 10 | 0.151 | 1.000 | not separated |
| 14 | C | `intact-4od-jepa` | `lewm`, trained | SKAB | 16 | 0.670 / 0.726 | -0.056 [-0.081, -0.034] | 0 / 16 | <0.001 | <0.001 | behind |
| 15 | C | `intact-4od-jepa` | `lewm`, trained | NAB | 7 | 0.617 / 0.622 | -0.005 [-0.022, +0.008] | 5 / 2 | 0.812 | 1.000 | not separated |
| 16 | C | `intact-4od-jepa [action]` | `lewm`, trained | synthetic | 15 | 0.843 / 0.933 | -0.090 [-0.127, -0.053] | 1 / 14 | <0.001 | 0.002 | behind |
| 17 | C | `intact-4od-jepa [action]` | `lewm`, trained | SKAB | 16 | 0.528 / 0.726 | -0.198 [-0.287, -0.115] | 3 / 13 | 0.001 | 0.018 | behind |
| 18 | C | `intact-4od-jepa [action]` | `lewm`, trained | NAB | 7 | 0.602 / 0.622 | -0.020 [-0.073, +0.036] | 3 / 4 | 0.578 | 1.000 | not separated |
| 19 | D | `intact-4od-jepa [action]` | the default score of the version, trained | synthetic | 15 | 0.843 / 0.931 | -0.087 [-0.124, -0.050] | 1 / 14 | <0.001 | 0.002 | behind |
| 20 | D | `intact-4od-jepa [action]` | the default score of the version, trained | SKAB | 16 | 0.528 / 0.670 | -0.142 [-0.243, -0.045] | 6 / 10 | 0.021 | 0.257 | not separated |
| 21 | D | `intact-4od-jepa [action]` | the default score of the version, trained | NAB | 7 | 0.602 / 0.617 | -0.015 [-0.060, +0.035] | 3 / 4 | 0.812 | 1.000 | not separated |
