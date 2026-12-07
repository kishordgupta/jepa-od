Coverage: the seven versions, trained and with zero epochs (`logcosh` shares the zero-epoch control of `lewm`), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 19.3 hours in all; largest GPU memory of a run 0.6 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled (`logcosh` shares the zero-epoch control of `lewm`); the rows of `lejepa` and `lewm` are from Sections 7.9 to 7.11

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| logcosh | `pred` | 0.383 / 0.369 | 0.426 / 0.391 | 0.387 / 0.309 | 0.400 / 0.304 | 0.203 / 0.143 | 0.388 / 0.371 | 0.288 / 0.219 |
| logcosh | `embed` | 0.367 / 0.366 | 0.384 / 0.388 | 0.461 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.368 / 0.368 | 0.447 / 0.454 |
| logcosh | `combined` | 0.383 / 0.373 | 0.405 / 0.396 | 0.479 / 0.473 | 0.452 / 0.439 | 0.440 / 0.436 | 0.385 / 0.376 | 0.456 / 0.451 |
| lindjepa | `pred` | 0.395 / 0.366 | 0.453 / 0.385 | 0.390 / 0.357 | 0.362 / 0.331 | 0.297 / 0.279 | 0.401 / 0.368 | 0.338 / 0.313 |
| lindjepa | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.465 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.449 / 0.454 |
| lindjepa | `combined` | 0.391 / 0.374 | 0.420 / 0.391 | 0.486 / 0.475 | 0.456 / 0.440 | 0.444 / 0.442 | 0.394 / 0.376 | 0.462 / 0.455 |
| svreg | `pred` | 0.379 / 0.352 | 0.437 / 0.380 | 0.372 / 0.345 | 0.340 / 0.339 | 0.298 / 0.306 | 0.385 / 0.355 | 0.330 / 0.323 |
| svreg | `embed` | 0.363 / 0.366 | 0.387 / 0.388 | 0.459 / 0.472 | 0.433 / 0.437 | 0.437 / 0.442 | 0.365 / 0.368 | 0.446 / 0.454 |
| svreg | `combined` | 0.385 / 0.374 | 0.415 / 0.391 | 0.479 / 0.477 | 0.447 / 0.444 | 0.442 / 0.443 | 0.388 / 0.376 | 0.457 / 0.457 |
| sadl | `pred` | 0.386 / 0.348 | 0.448 / 0.384 | 0.408 / 0.230 | 0.367 / 0.201 | 0.219 / 0.114 | 0.393 / 0.352 | 0.303 / 0.166 |
| sadl | `embed` | 0.365 / 0.366 | 0.400 / 0.393 | 0.459 / 0.464 | 0.437 / 0.436 | 0.394 / 0.391 | 0.369 / 0.369 | 0.423 / 0.423 |
| sadl | `combined` | 0.387 / 0.373 | 0.431 / 0.398 | 0.486 / 0.463 | 0.457 / 0.437 | 0.413 / 0.391 | 0.391 / 0.375 | 0.445 / 0.423 |
| hitsjepa | `pred` | 0.285 / 0.123 | 0.325 / 0.155 | 0.360 / 0.226 | 0.329 / 0.172 | 0.143 / 0.053 | 0.289 / 0.126 | 0.240 / 0.129 |
| hitsjepa | `embed` | 0.290 / 0.287 | 0.283 / 0.319 | 0.343 / 0.288 | 0.320 / 0.282 | 0.418 / 0.396 | 0.290 / 0.290 | 0.382 / 0.346 |
| hitsjepa | `combined` | 0.304 / 0.287 | 0.296 / 0.314 | 0.388 / 0.302 | 0.384 / 0.286 | 0.454 / 0.411 | 0.304 / 0.290 | 0.424 / 0.360 |
| rejepa | `pred` | 0.283 / 0.144 | 0.312 / 0.182 | 0.269 / 0.226 | 0.217 / 0.141 | 0.089 / 0.063 | 0.286 / 0.148 | 0.168 / 0.133 |
| rejepa | `embed` | 0.288 / 0.287 | 0.322 / 0.319 | 0.300 / 0.288 | 0.298 / 0.282 | 0.400 / 0.396 | 0.291 / 0.290 | 0.355 / 0.346 |
| rejepa | `combined` | 0.295 / 0.284 | 0.319 / 0.319 | 0.322 / 0.309 | 0.320 / 0.312 | 0.416 / 0.425 | 0.297 / 0.287 | 0.373 / 0.372 |
| madjepa | `pred` | 0.362 / 0.348 | 0.396 / 0.352 | 0.401 / 0.348 | 0.373 / 0.305 | 0.210 / 0.152 | 0.365 / 0.349 | 0.296 / 0.239 |
| madjepa | `embed` | 0.286 / 0.287 | 0.325 / 0.319 | 0.295 / 0.288 | 0.288 / 0.282 | 0.398 / 0.396 | 0.290 / 0.290 | 0.351 / 0.346 |
| madjepa | `combined` | 0.356 / 0.350 | 0.391 / 0.371 | 0.441 / 0.431 | 0.441 / 0.422 | 0.340 / 0.329 | 0.360 / 0.352 | 0.386 / 0.375 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |

#### The readings of the 90 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 90)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `logcosh` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | not separated | 4 not separated, 1 ahead |
| `lindjepa` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `svreg` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `sadl` | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `hitsjepa` | the default version `lejepa`, trained | behind | not separated | not separated | not separated | not separated | 4 not separated, 1 behind |
| `rejepa` | the default version `lejepa`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `madjepa` | the default version `lejepa`, trained | ahead | not separated | ahead | not separated | ahead | 3 ahead, 2 not separated |
| `logcosh` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `lindjepa` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `svreg` | its zero-epoch control | training helps | not separated | training helps | not separated | not separated | 3 not separated, 2 training helps |
| `sadl` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `hitsjepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `rejepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `madjepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `logcosh` | `lewm`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `lindjepa` | `lewm`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `svreg` | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `sadl` | `lewm`, trained | not separated | not separated | ahead | not separated | ahead | 3 not separated, 2 ahead |

#### The 90 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 90) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `logcosh` | the default version `lejepa`, trained | M-Eva | 180 | 0.383 / 0.351 | +0.033 [+0.021, +0.045] | 140 / 40 | <0.001 | <0.001 | ahead |
| 2 | A | `logcosh` | the default version `lejepa`, trained | M-Tuning | 20 | 0.426 / 0.363 | +0.063 [+0.027, +0.103] | 17 / 3 | 0.001 | 0.057 | not separated |
| 3 | A | `logcosh` | the default version `lejepa`, trained | U-Eva | 350 | 0.387 / 0.378 | +0.009 [-0.012, +0.030] | 193 / 152 | 0.015 | 0.374 | not separated |
| 4 | A | `logcosh` | the default version `lejepa`, trained | U-Tuning | 48 | 0.400 / 0.337 | +0.063 [+0.020, +0.111] | 31 / 16 | 0.006 | 0.215 | not separated |
| 5 | A | `logcosh` | the default version `lejepa`, trained | U-Rest | 472 | 0.203 / 0.177 | +0.026 [+0.009, +0.044] | 268 / 200 | 0.005 | 0.178 | not separated |
| 6 | A | `lindjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.395 / 0.351 | +0.044 [+0.029, +0.061] | 120 / 60 | <0.001 | <0.001 | ahead |
| 7 | A | `lindjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.453 / 0.363 | +0.090 [+0.041, +0.143] | 14 / 6 | 0.004 | 0.152 | not separated |
| 8 | A | `lindjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.390 / 0.378 | +0.012 [-0.019, +0.043] | 209 / 139 | 0.003 | 0.123 | not separated |
| 9 | A | `lindjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.362 / 0.337 | +0.025 [-0.051, +0.097] | 32 / 15 | 0.083 | 1.000 | not separated |
| 10 | A | `lindjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.297 / 0.177 | +0.120 [+0.092, +0.149] | 321 / 149 | <0.001 | <0.001 | ahead |
| 11 | A | `svreg` | the default version `lejepa`, trained | M-Eva | 180 | 0.379 / 0.351 | +0.029 [+0.010, +0.049] | 110 / 70 | <0.001 | 0.042 | ahead |
| 12 | A | `svreg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.437 / 0.363 | +0.074 [+0.030, +0.123] | 14 / 6 | 0.007 | 0.226 | not separated |
| 13 | A | `svreg` | the default version `lejepa`, trained | U-Eva | 350 | 0.372 / 0.378 | -0.006 [-0.039, +0.027] | 199 / 149 | 0.074 | 1.000 | not separated |
| 14 | A | `svreg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.340 / 0.337 | +0.004 [-0.079, +0.081] | 29 / 18 | 0.224 | 1.000 | not separated |
| 15 | A | `svreg` | the default version `lejepa`, trained | U-Rest | 472 | 0.298 / 0.177 | +0.121 [+0.092, +0.151] | 313 / 157 | <0.001 | <0.001 | ahead |
| 16 | A | `sadl` | the default version `lejepa`, trained | M-Eva | 180 | 0.386 / 0.351 | +0.036 [+0.021, +0.051] | 121 / 59 | <0.001 | <0.001 | ahead |
| 17 | A | `sadl` | the default version `lejepa`, trained | M-Tuning | 20 | 0.448 / 0.363 | +0.085 [+0.037, +0.140] | 16 / 4 | 0.001 | 0.050 | ahead |
| 18 | A | `sadl` | the default version `lejepa`, trained | U-Eva | 350 | 0.408 / 0.378 | +0.029 [+0.006, +0.053] | 218 / 129 | <0.001 | <0.001 | ahead |
| 19 | A | `sadl` | the default version `lejepa`, trained | U-Tuning | 48 | 0.367 / 0.337 | +0.031 [-0.026, +0.091] | 30 / 16 | 0.164 | 1.000 | not separated |
| 20 | A | `sadl` | the default version `lejepa`, trained | U-Rest | 472 | 0.219 / 0.177 | +0.042 [+0.021, +0.063] | 290 / 179 | <0.001 | <0.001 | ahead |
| 21 | A | `hitsjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.285 / 0.351 | -0.065 [-0.093, -0.040] | 57 / 123 | <0.001 | <0.001 | behind |
| 22 | A | `hitsjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.325 / 0.363 | -0.038 [-0.107, +0.023] | 6 / 14 | 0.216 | 1.000 | not separated |
| 23 | A | `hitsjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.360 / 0.378 | -0.018 [-0.045, +0.007] | 180 / 169 | 0.931 | 1.000 | not separated |
| 24 | A | `hitsjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.329 / 0.337 | -0.007 [-0.108, +0.089] | 23 / 25 | 0.673 | 1.000 | not separated |
| 25 | A | `hitsjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.143 / 0.177 | -0.034 [-0.055, -0.015] | 226 / 243 | 0.017 | 0.419 | not separated |
| 26 | A | `rejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.283 / 0.351 | -0.068 [-0.094, -0.042] | 65 / 115 | <0.001 | <0.001 | behind |
| 27 | A | `rejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.312 / 0.363 | -0.051 [-0.110, -0.001] | 3 / 17 | 0.014 | 0.354 | not separated |
| 28 | A | `rejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.269 / 0.378 | -0.110 [-0.135, -0.084] | 131 / 218 | <0.001 | <0.001 | behind |
| 29 | A | `rejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.217 / 0.337 | -0.119 [-0.203, -0.044] | 14 / 34 | 0.007 | 0.215 | not separated |
| 30 | A | `rejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.089 / 0.177 | -0.089 [-0.109, -0.070] | 157 / 313 | <0.001 | <0.001 | behind |
| 31 | A | `madjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.362 / 0.351 | +0.011 [+0.004, +0.018] | 120 / 56 | <0.001 | <0.001 | ahead |
| 32 | A | `madjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.396 / 0.363 | +0.033 [+0.005, +0.077] | 12 / 8 | 0.097 | 1.000 | not separated |
| 33 | A | `madjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.401 / 0.378 | +0.023 [+0.014, +0.032] | 226 / 115 | <0.001 | <0.001 | ahead |
| 34 | A | `madjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.373 / 0.337 | +0.036 [+0.009, +0.074] | 31 / 15 | 0.004 | 0.138 | not separated |
| 35 | A | `madjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.210 / 0.177 | +0.033 [+0.021, +0.045] | 290 / 169 | <0.001 | <0.001 | ahead |
| 36 | B | `logcosh` | its zero-epoch control | M-Eva | 180 | 0.383 / 0.369 | +0.015 [+0.004, +0.026] | 123 / 55 | <0.001 | 0.008 | training helps |
| 37 | B | `logcosh` | its zero-epoch control | M-Tuning | 20 | 0.426 / 0.391 | +0.035 [-0.002, +0.079] | 15 / 5 | 0.053 | 1.000 | not separated |
| 38 | B | `logcosh` | its zero-epoch control | U-Eva | 350 | 0.387 / 0.309 | +0.078 [+0.057, +0.101] | 236 / 107 | <0.001 | <0.001 | training helps |
| 39 | B | `logcosh` | its zero-epoch control | U-Tuning | 48 | 0.400 / 0.304 | +0.096 [+0.040, +0.161] | 27 / 21 | 0.010 | 0.278 | not separated |
| 40 | B | `logcosh` | its zero-epoch control | U-Rest | 472 | 0.203 / 0.143 | +0.060 [+0.041, +0.079] | 291 / 174 | <0.001 | <0.001 | training helps |
| 41 | B | `lindjepa` | its zero-epoch control | M-Eva | 180 | 0.395 / 0.366 | +0.029 [+0.014, +0.044] | 119 / 61 | <0.001 | <0.001 | training helps |
| 42 | B | `lindjepa` | its zero-epoch control | M-Tuning | 20 | 0.453 / 0.385 | +0.068 [+0.016, +0.132] | 13 / 7 | 0.048 | 1.000 | not separated |
| 43 | B | `lindjepa` | its zero-epoch control | U-Eva | 350 | 0.390 / 0.357 | +0.033 [+0.020, +0.047] | 218 / 126 | <0.001 | <0.001 | training helps |
| 44 | B | `lindjepa` | its zero-epoch control | U-Tuning | 48 | 0.362 / 0.331 | +0.031 [+0.005, +0.056] | 32 / 16 | 0.003 | 0.103 | not separated |
| 45 | B | `lindjepa` | its zero-epoch control | U-Rest | 472 | 0.297 / 0.279 | +0.018 [+0.010, +0.028] | 301 / 168 | <0.001 | <0.001 | training helps |
| 46 | B | `svreg` | its zero-epoch control | M-Eva | 180 | 0.379 / 0.352 | +0.027 [+0.011, +0.045] | 120 / 57 | <0.001 | <0.001 | training helps |
| 47 | B | `svreg` | its zero-epoch control | M-Tuning | 20 | 0.437 / 0.380 | +0.057 [+0.015, +0.113] | 16 / 4 | 0.012 | 0.326 | not separated |
| 48 | B | `svreg` | its zero-epoch control | U-Eva | 350 | 0.372 / 0.345 | +0.027 [+0.016, +0.039] | 215 / 128 | <0.001 | <0.001 | training helps |
| 49 | B | `svreg` | its zero-epoch control | U-Tuning | 48 | 0.340 / 0.339 | +0.001 [-0.019, +0.022] | 26 / 22 | 0.964 | 1.000 | not separated |
| 50 | B | `svreg` | its zero-epoch control | U-Rest | 472 | 0.298 / 0.306 | -0.007 [-0.017, +0.002] | 252 / 210 | 0.542 | 1.000 | not separated |
| 51 | B | `sadl` | its zero-epoch control | M-Eva | 180 | 0.386 / 0.348 | +0.039 [+0.023, +0.055] | 121 / 58 | <0.001 | <0.001 | training helps |
| 52 | B | `sadl` | its zero-epoch control | M-Tuning | 20 | 0.448 / 0.384 | +0.063 [+0.004, +0.140] | 12 / 8 | 0.202 | 1.000 | not separated |
| 53 | B | `sadl` | its zero-epoch control | U-Eva | 350 | 0.408 / 0.230 | +0.177 [+0.152, +0.203] | 284 / 62 | <0.001 | <0.001 | training helps |
| 54 | B | `sadl` | its zero-epoch control | U-Tuning | 48 | 0.367 / 0.201 | +0.167 [+0.102, +0.237] | 39 / 8 | <0.001 | <0.001 | training helps |
| 55 | B | `sadl` | its zero-epoch control | U-Rest | 472 | 0.219 / 0.114 | +0.105 [+0.087, +0.123] | 340 / 128 | <0.001 | <0.001 | training helps |
| 56 | B | `hitsjepa` | its zero-epoch control | M-Eva | 180 | 0.285 / 0.123 | +0.162 [+0.127, +0.200] | 148 / 32 | <0.001 | <0.001 | training helps |
| 57 | B | `hitsjepa` | its zero-epoch control | M-Tuning | 20 | 0.325 / 0.155 | +0.170 [+0.079, +0.281] | 16 / 4 | 0.001 | 0.044 | training helps |
| 58 | B | `hitsjepa` | its zero-epoch control | U-Eva | 350 | 0.360 / 0.226 | +0.134 [+0.109, +0.159] | 275 / 75 | <0.001 | <0.001 | training helps |
| 59 | B | `hitsjepa` | its zero-epoch control | U-Tuning | 48 | 0.329 / 0.172 | +0.157 [+0.081, +0.238] | 35 / 13 | <0.001 | <0.001 | training helps |
| 60 | B | `hitsjepa` | its zero-epoch control | U-Rest | 472 | 0.143 / 0.053 | +0.090 [+0.075, +0.106] | 359 / 113 | <0.001 | <0.001 | training helps |
| 61 | B | `rejepa` | its zero-epoch control | M-Eva | 180 | 0.283 / 0.144 | +0.139 [+0.107, +0.174] | 152 / 28 | <0.001 | <0.001 | training helps |
| 62 | B | `rejepa` | its zero-epoch control | M-Tuning | 20 | 0.312 / 0.182 | +0.130 [+0.038, +0.239] | 18 / 2 | 0.001 | 0.044 | training helps |
| 63 | B | `rejepa` | its zero-epoch control | U-Eva | 350 | 0.269 / 0.226 | +0.043 [+0.018, +0.068] | 231 / 119 | <0.001 | <0.001 | training helps |
| 64 | B | `rejepa` | its zero-epoch control | U-Tuning | 48 | 0.217 / 0.141 | +0.076 [+0.023, +0.136] | 36 / 12 | <0.001 | 0.040 | training helps |
| 65 | B | `rejepa` | its zero-epoch control | U-Rest | 472 | 0.089 / 0.063 | +0.025 [+0.015, +0.036] | 269 / 203 | <0.001 | 0.014 | training helps |
| 66 | B | `madjepa` | its zero-epoch control | M-Eva | 180 | 0.362 / 0.348 | +0.013 [+0.006, +0.023] | 122 / 51 | <0.001 | <0.001 | training helps |
| 67 | B | `madjepa` | its zero-epoch control | M-Tuning | 20 | 0.396 / 0.352 | +0.044 [+0.003, +0.107] | 12 / 8 | 0.245 | 1.000 | not separated |
| 68 | B | `madjepa` | its zero-epoch control | U-Eva | 350 | 0.401 / 0.348 | +0.053 [+0.039, +0.069] | 263 / 76 | <0.001 | <0.001 | training helps |
| 69 | B | `madjepa` | its zero-epoch control | U-Tuning | 48 | 0.373 / 0.305 | +0.068 [+0.027, +0.121] | 34 / 10 | <0.001 | 0.001 | training helps |
| 70 | B | `madjepa` | its zero-epoch control | U-Rest | 472 | 0.210 / 0.152 | +0.057 [+0.045, +0.070] | 345 / 107 | <0.001 | <0.001 | training helps |
| 71 | C | `logcosh` | `lewm`, trained | M-Eva | 180 | 0.383 / 0.386 | -0.003 [-0.009, +0.005] | 66 / 112 | <0.001 | 0.006 | behind |
| 72 | C | `logcosh` | `lewm`, trained | M-Tuning | 20 | 0.426 / 0.441 | -0.015 [-0.028, -0.004] | 6 / 14 | 0.008 | 0.249 | not separated |
| 73 | C | `logcosh` | `lewm`, trained | U-Eva | 350 | 0.387 / 0.394 | -0.007 [-0.010, -0.004] | 84 / 240 | <0.001 | <0.001 | behind |
| 74 | C | `logcosh` | `lewm`, trained | U-Tuning | 48 | 0.400 / 0.398 | +0.001 [-0.006, +0.014] | 17 / 27 | 0.009 | 0.251 | not separated |
| 75 | C | `logcosh` | `lewm`, trained | U-Rest | 472 | 0.203 / 0.213 | -0.010 [-0.014, -0.006] | 100 / 330 | <0.001 | <0.001 | behind |
| 76 | C | `lindjepa` | `lewm`, trained | M-Eva | 180 | 0.395 / 0.386 | +0.009 [-0.002, +0.020] | 89 / 91 | 0.472 | 1.000 | not separated |
| 77 | C | `lindjepa` | `lewm`, trained | M-Tuning | 20 | 0.453 / 0.441 | +0.012 [-0.001, +0.026] | 12 / 8 | 0.143 | 1.000 | not separated |
| 78 | C | `lindjepa` | `lewm`, trained | U-Eva | 350 | 0.390 / 0.394 | -0.004 [-0.025, +0.017] | 175 / 170 | 0.974 | 1.000 | not separated |
| 79 | C | `lindjepa` | `lewm`, trained | U-Tuning | 48 | 0.362 / 0.398 | -0.037 [-0.090, +0.005] | 21 / 25 | 0.403 | 1.000 | not separated |
| 80 | C | `lindjepa` | `lewm`, trained | U-Rest | 472 | 0.297 / 0.213 | +0.085 [+0.061, +0.109] | 288 / 178 | <0.001 | <0.001 | ahead |
| 81 | C | `svreg` | `lewm`, trained | M-Eva | 180 | 0.379 / 0.386 | -0.007 [-0.024, +0.011] | 58 / 122 | <0.001 | <0.001 | behind |
| 82 | C | `svreg` | `lewm`, trained | M-Tuning | 20 | 0.437 / 0.441 | -0.004 [-0.027, +0.019] | 7 / 13 | 0.622 | 1.000 | not separated |
| 83 | C | `svreg` | `lewm`, trained | U-Eva | 350 | 0.372 / 0.394 | -0.022 [-0.048, +0.003] | 151 / 196 | 0.007 | 0.226 | not separated |
| 84 | C | `svreg` | `lewm`, trained | U-Tuning | 48 | 0.340 / 0.398 | -0.058 [-0.121, -0.009] | 19 / 28 | 0.052 | 1.000 | not separated |
| 85 | C | `svreg` | `lewm`, trained | U-Rest | 472 | 0.298 / 0.213 | +0.086 [+0.061, +0.112] | 254 / 214 | <0.001 | 0.007 | ahead |
| 86 | C | `sadl` | `lewm`, trained | M-Eva | 180 | 0.386 / 0.386 | +0.000 [-0.008, +0.008] | 81 / 99 | 0.485 | 1.000 | not separated |
| 87 | C | `sadl` | `lewm`, trained | M-Tuning | 20 | 0.448 / 0.441 | +0.006 [-0.009, +0.024] | 10 / 10 | 0.985 | 1.000 | not separated |
| 88 | C | `sadl` | `lewm`, trained | U-Eva | 350 | 0.408 / 0.394 | +0.013 [-0.002, +0.028] | 217 / 130 | <0.001 | 0.024 | ahead |
| 89 | C | `sadl` | `lewm`, trained | U-Tuning | 48 | 0.367 / 0.398 | -0.031 [-0.070, +0.007] | 21 / 26 | 0.465 | 1.000 | not separated |
| 90 | C | `sadl` | `lewm`, trained | U-Rest | 472 | 0.219 / 0.213 | +0.007 [-0.007, +0.020] | 271 / 194 | <0.001 | 0.010 | ahead |

#### Not tested: place of each version among the 34 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| `logcosh` | 0.383, 7 of 34 | 0.426, 9 of 34 | 0.387, 11 of 34 | 0.400, 3 of 34 | 0.203, 10 of 34 |
| `lindjepa` | 0.395, 3 of 34 | 0.453, 2 of 34 | 0.390, 9 of 34 | 0.362, 10 of 34 | 0.297, 3 of 34 |
| `svreg` | 0.379, 9 of 34 | 0.437, 6 of 34 | 0.372, 15 of 34 | 0.340, 14 of 34 | 0.298, 2 of 34 |
| `sadl` | 0.386, 4 of 34 | 0.448, 3 of 34 | 0.408, 3 of 34 | 0.367, 8 of 34 | 0.219, 6 of 34 |
| `hitsjepa` | 0.285, 28 of 34 | 0.325, 31 of 34 | 0.360, 18 of 34 | 0.329, 19 of 34 | 0.143, 26 of 34 |
| `rejepa` | 0.283, 29 of 34 | 0.312, 32 of 34 | 0.269, 33 of 34 | 0.217, 33 of 34 | 0.089, 34 of 34 |
| `madjepa` | 0.362, 10 of 34 | 0.396, 10 of 34 | 0.401, 4 of 34 | 0.373, 7 of 34 | 0.210, 9 of 34 |
| first of the 34 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 |

#### Not tested: time to fit the trained runs on all five lists (shared GPUs, so a rough figure)

| version | series | fitting, hours | seconds per series | relative to lejepa |
|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.55 |
| `logcosh` | 1070 | 1.26 | 4.3 | 0.67 |
| `lindjepa` | 1070 | 1.54 | 5.2 | 0.82 |
| `svreg` | 1070 | 1.27 | 4.3 | 0.68 |
| `sadl` | 1070 | 2.11 | 7.1 | 1.13 |
| `hitsjepa` | 1070 | 1.76 | 5.9 | 0.94 |
| `rejepa` | 1070 | 2.59 | 8.7 | 1.39 |
| `madjepa` | 1070 | 1.29 | 4.4 | 0.69 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | logcosh | lindjepa | svreg | sadl | hitsjepa | rejepa | madjepa | highest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.246 | 0.285 | 0.229 | 0.311 | 0.183 | 0.171 | 0.229 | sadl |
| Exathlon | 27 | 0.898 | 0.901 | 0.901 | 0.895 | 0.877 | 0.881 | 0.745 | 0.719 | 0.900 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.386 | 0.378 | 0.398 | 0.380 | 0.152 | 0.178 | 0.305 | svreg |
| GHL | 25 | 0.015 | 0.014 | 0.015 | 0.023 | 0.014 | 0.016 | 0.022 | 0.015 | 0.015 | lindjepa |
| SMD | 22 | 0.434 | 0.436 | 0.439 | 0.480 | 0.444 | 0.415 | 0.260 | 0.264 | 0.434 | lindjepa |
| MSL | 16 | 0.399 | 0.438 | 0.438 | 0.435 | 0.432 | 0.425 | 0.234 | 0.284 | 0.398 | logcosh |
| MITDB | 13 | 0.074 | 0.121 | 0.109 | 0.132 | 0.130 | 0.142 | 0.089 | 0.060 | 0.086 | sadl |
| TAO | 13 | 0.841 | 0.870 | 0.871 | 0.845 | 0.845 | 0.825 | 0.834 | 0.829 | 0.847 | logcosh |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.136 | 0.120 | 0.115 | 0.124 | 0.198 | 0.188 | 0.128 | hitsjepa |
| CATSv2 | 6 | 0.161 | 0.171 | 0.156 | 0.227 | 0.273 | 0.156 | 0.143 | 0.088 | 0.111 | svreg |
| LTDB | 5 | 0.295 | 0.409 | 0.375 | 0.433 | 0.348 | 0.454 | 0.321 | 0.327 | 0.334 | sadl |
| SWaT | 2 | 0.357 | 0.338 | 0.351 | 0.332 | 0.320 | 0.370 | 0.410 | 0.444 | 0.380 | rejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.093 | 0.076 | 0.077 | 0.084 | 0.134 | 0.035 | 0.124 | hitsjepa |
| PSM | 1 | 0.197 | 0.207 | 0.249 | 0.342 | 0.225 | 0.248 | 0.172 | 0.248 | 0.235 | lindjepa |
| Genesis | 1 | 0.030 | 0.211 | 0.039 | 0.122 | 0.038 | 0.305 | 0.021 | 0.020 | 0.047 | sadl |
| GECCO | 1 | 0.039 | 0.035 | 0.037 | 0.232 | 0.226 | 0.041 | 0.380 | 0.330 | 0.037 | hitsjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.336 | 0.294 | 0.333 | 0.336 | 0.373 | 0.227 | 0.390 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.388 | 0.401 | 0.385 | 0.393 | 0.289 | 0.286 | 0.365 | lindjepa |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | logcosh | lindjepa | svreg | sadl | hitsjepa | rejepa | madjepa | highest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.201 | 0.370 | 0.387 | 0.176 | 0.101 | 0.061 | 0.222 | svreg |
| UCR | 228 | 0.036 | 0.089 | 0.075 | 0.082 | 0.064 | 0.146 | 0.078 | 0.038 | 0.051 | sadl |
| WSD | 111 | 0.265 | 0.383 | 0.378 | 0.436 | 0.430 | 0.408 | 0.334 | 0.188 | 0.376 | lindjepa |
| SMD | 38 | 0.506 | 0.689 | 0.687 | 0.708 | 0.696 | 0.676 | 0.637 | 0.338 | 0.606 | lindjepa |
| Exathlon | 32 | 0.923 | 0.787 | 0.789 | 0.793 | 0.842 | 0.828 | 0.941 | 0.814 | 0.939 | hitsjepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.558 | 0.214 | 0.083 | 0.552 | 0.453 | 0.280 | 0.796 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.287 | 0.288 | 0.278 | 0.269 | 0.241 | 0.209 | 0.287 | lewm |
| Stock | 20 | 0.719 | 0.694 | 0.696 | 0.654 | 0.658 | 0.592 | 0.683 | 0.662 | 0.718 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.269 | 0.314 | 0.262 | 0.358 | 0.149 | 0.163 | 0.220 | sadl |
| SMAP | 19 | 0.448 | 0.488 | 0.486 | 0.482 | 0.480 | 0.504 | 0.421 | 0.339 | 0.462 | sadl |
| IOPS | 17 | 0.375 | 0.328 | 0.315 | 0.316 | 0.269 | 0.416 | 0.271 | 0.215 | 0.385 | sadl |
| TODS | 15 | 0.487 | 0.488 | 0.486 | 0.595 | 0.596 | 0.466 | 0.618 | 0.482 | 0.528 | hitsjepa |
| NEK | 9 | 0.947 | 0.932 | 0.933 | 0.862 | 0.802 | 0.806 | 0.610 | 0.457 | 0.944 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.407 | 0.434 | 0.403 | 0.332 | 0.228 | 0.229 | 0.403 | lindjepa |
| MGAB | 9 | 0.008 | 0.182 | 0.173 | 0.139 | 0.051 | 0.187 | 0.008 | 0.011 | 0.006 | sadl |
| LTDB | 9 | 0.316 | 0.413 | 0.399 | 0.421 | 0.389 | 0.461 | 0.338 | 0.352 | 0.347 | sadl |
| MITDB | 8 | 0.101 | 0.168 | 0.161 | 0.159 | 0.170 | 0.169 | 0.103 | 0.086 | 0.124 | svreg |
| SED | 3 | 0.048 | 0.067 | 0.065 | 0.068 | 0.071 | 0.082 | 0.054 | 0.053 | 0.044 | sadl |
| TAO | 3 | 0.911 | 0.889 | 0.889 | 0.831 | 0.839 | 0.768 | 0.921 | 0.903 | 0.916 | hitsjepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.342 | 0.345 | 0.345 | 0.304 | 0.235 | 0.177 | 0.269 | svreg |
| SWaT | 1 | 0.428 | 0.413 | 0.400 | 0.436 | 0.550 | 0.438 | 0.407 | 0.364 | 0.405 | svreg |
| Daphnet | 1 | 0.462 | 0.424 | 0.425 | 0.432 | 0.403 | 0.421 | 0.398 | 0.321 | 0.486 | madjepa |
| Power | 1 | 0.074 | 0.077 | 0.077 | 0.078 | 0.080 | 0.095 | 0.074 | 0.095 | 0.074 | sadl |
| all | 870 | 0.267 | 0.296 | 0.288 | 0.338 | 0.330 | 0.303 | 0.240 | 0.168 | 0.296 | lindjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| logcosh | 0.934 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.714 / 0.810 | 0.863 / 0.873 | 0.834 / 0.868 | 0.619 / 0.661 | 0.642 / 0.642 | 0.655 / 0.662 |
| lindjepa | 0.930 / 0.845 | 0.940 / 0.943 | 0.946 / 0.914 | 0.663 / 0.754 | 0.876 / 0.873 | 0.864 / 0.867 | 0.623 / 0.550 | 0.643 / 0.642 | 0.655 / 0.591 |
| svreg | 0.920 / 0.870 | 0.941 / 0.943 | 0.946 / 0.918 | 0.481 / 0.545 | 0.915 / 0.873 | 0.909 / 0.867 | 0.620 / 0.557 | 0.637 / 0.642 | 0.653 / 0.616 |
| sadl | 0.915 / 0.578 | 0.937 / 0.934 | 0.944 / 0.852 | 0.295 / 0.734 | 0.575 / 0.813 | 0.500 / 0.807 | 0.590 / 0.603 | 0.644 / 0.649 | 0.637 / 0.639 |
| hitsjepa | 0.859 / 0.507 | 0.881 / 0.891 | 0.880 / 0.876 | 0.618 / 0.398 | 0.352 / 0.749 | 0.510 / 0.703 | 0.607 / 0.552 | 0.635 / 0.552 | 0.635 / 0.539 |
| rejepa | 0.816 / 0.455 | 0.892 / 0.891 | 0.906 / 0.878 | 0.584 / 0.458 | 0.568 / 0.749 | 0.638 / 0.667 | 0.616 / 0.479 | 0.578 / 0.552 | 0.607 / 0.524 |
| madjepa | 0.930 / 0.802 | 0.896 / 0.891 | 0.920 / 0.942 | 0.840 / 0.839 | 0.610 / 0.749 | 0.840 / 0.839 | 0.650 / 0.653 | 0.571 / 0.552 | 0.624 / 0.630 |

#### Small benchmarks: the readings of the 54 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 54)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `logcosh` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `lindjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `svreg` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `sadl` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `hitsjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `rejepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `madjepa` | the default version `lejepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `logcosh` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `lindjepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `svreg` | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `sadl` | its zero-epoch control | training helps | training hurts | not separated | 1 training helps, 1 training hurts, 1 not separated |
| `hitsjepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `rejepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `madjepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `logcosh` | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `lindjepa` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `svreg` | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `sadl` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 54 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 54) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `logcosh` | the default version `lejepa`, trained | synthetic | 15 | 0.934 / 0.941 | -0.007 [-0.021, +0.006] | 5 / 10 | 0.303 | 1.000 | not separated |
| 2 | A | `logcosh` | the default version `lejepa`, trained | SKAB | 16 | 0.714 / 0.825 | -0.111 [-0.155, -0.067] | 3 / 13 | <0.001 | 0.028 | behind |
| 3 | A | `logcosh` | the default version `lejepa`, trained | NAB | 7 | 0.619 / 0.628 | -0.010 [-0.076, +0.057] | 2 / 5 | 0.578 | 1.000 | not separated |
| 4 | A | `lindjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.930 / 0.941 | -0.011 [-0.025, +0.000] | 3 / 12 | 0.107 | 1.000 | not separated |
| 5 | A | `lindjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.663 / 0.825 | -0.162 [-0.201, -0.122] | 0 / 16 | <0.001 | 0.002 | behind |
| 6 | A | `lindjepa` | the default version `lejepa`, trained | NAB | 7 | 0.623 / 0.628 | -0.005 [-0.068, +0.052] | 4 / 3 | 0.938 | 1.000 | not separated |
| 7 | A | `svreg` | the default version `lejepa`, trained | synthetic | 15 | 0.920 / 0.941 | -0.021 [-0.041, -0.004] | 3 / 12 | 0.030 | 0.784 | not separated |
| 8 | A | `svreg` | the default version `lejepa`, trained | SKAB | 16 | 0.481 / 0.825 | -0.344 [-0.437, -0.254] | 0 / 16 | <0.001 | 0.002 | behind |
| 9 | A | `svreg` | the default version `lejepa`, trained | NAB | 7 | 0.620 / 0.628 | -0.008 [-0.070, +0.054] | 3 / 4 | 1.000 | 1.000 | not separated |
| 10 | A | `sadl` | the default version `lejepa`, trained | synthetic | 15 | 0.915 / 0.941 | -0.027 [-0.045, -0.010] | 3 / 12 | 0.012 | 0.361 | not separated |
| 11 | A | `sadl` | the default version `lejepa`, trained | SKAB | 16 | 0.295 / 0.825 | -0.529 [-0.623, -0.430] | 0 / 16 | <0.001 | 0.002 | behind |
| 12 | A | `sadl` | the default version `lejepa`, trained | NAB | 7 | 0.590 / 0.628 | -0.039 [-0.116, +0.045] | 3 / 4 | 0.469 | 1.000 | not separated |
| 13 | A | `hitsjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.859 / 0.941 | -0.082 [-0.143, -0.032] | 3 / 12 | 0.007 | 0.215 | not separated |
| 14 | A | `hitsjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.618 / 0.825 | -0.207 [-0.231, -0.180] | 0 / 16 | <0.001 | 0.002 | behind |
| 15 | A | `hitsjepa` | the default version `lejepa`, trained | NAB | 7 | 0.607 / 0.628 | -0.021 [-0.082, +0.052] | 1 / 6 | 0.297 | 1.000 | not separated |
| 16 | A | `rejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.816 / 0.941 | -0.126 [-0.190, -0.063] | 5 / 10 | 0.008 | 0.259 | not separated |
| 17 | A | `rejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.584 / 0.825 | -0.240 [-0.290, -0.191] | 0 / 16 | <0.001 | 0.002 | behind |
| 18 | A | `rejepa` | the default version `lejepa`, trained | NAB | 7 | 0.616 / 0.628 | -0.012 [-0.047, +0.025] | 2 / 5 | 0.688 | 1.000 | not separated |
| 19 | A | `madjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.930 / 0.941 | -0.011 [-0.038, +0.009] | 9 / 6 | 0.934 | 1.000 | not separated |
| 20 | A | `madjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.840 / 0.825 | +0.015 [+0.011, +0.019] | 16 / 0 | <0.001 | 0.002 | ahead |
| 21 | A | `madjepa` | the default version `lejepa`, trained | NAB | 7 | 0.650 / 0.628 | +0.022 [-0.014, +0.078] | 3 / 4 | 1.000 | 1.000 | not separated |
| 22 | B | `logcosh` | its zero-epoch control | synthetic | 15 | 0.934 / 0.799 | +0.135 [+0.084, +0.189] | 15 / 0 | <0.001 | 0.003 | training helps |
| 23 | B | `logcosh` | its zero-epoch control | SKAB | 16 | 0.714 / 0.810 | -0.096 [-0.163, -0.027] | 4 / 12 | 0.025 | 0.699 | not separated |
| 24 | B | `logcosh` | its zero-epoch control | NAB | 7 | 0.619 / 0.661 | -0.042 [-0.129, +0.051] | 3 / 4 | 0.469 | 1.000 | not separated |
| 25 | B | `lindjepa` | its zero-epoch control | synthetic | 15 | 0.930 / 0.845 | +0.085 [+0.055, +0.118] | 15 / 0 | <0.001 | 0.003 | training helps |
| 26 | B | `lindjepa` | its zero-epoch control | SKAB | 16 | 0.663 / 0.754 | -0.091 [-0.152, -0.021] | 2 / 14 | 0.009 | 0.276 | not separated |
| 27 | B | `lindjepa` | its zero-epoch control | NAB | 7 | 0.623 / 0.550 | +0.073 [-0.003, +0.160] | 4 / 3 | 0.297 | 1.000 | not separated |
| 28 | B | `svreg` | its zero-epoch control | synthetic | 15 | 0.920 / 0.870 | +0.050 [+0.025, +0.076] | 11 / 4 | 0.004 | 0.141 | not separated |
| 29 | B | `svreg` | its zero-epoch control | SKAB | 16 | 0.481 / 0.545 | -0.064 [-0.163, +0.027] | 7 / 9 | 0.274 | 1.000 | not separated |
| 30 | B | `svreg` | its zero-epoch control | NAB | 7 | 0.620 / 0.557 | +0.063 [-0.029, +0.165] | 3 / 4 | 0.688 | 1.000 | not separated |
| 31 | B | `sadl` | its zero-epoch control | synthetic | 15 | 0.915 / 0.578 | +0.336 [+0.269, +0.401] | 15 / 0 | <0.001 | 0.003 | training helps |
| 32 | B | `sadl` | its zero-epoch control | SKAB | 16 | 0.295 / 0.734 | -0.438 [-0.539, -0.333] | 0 / 16 | <0.001 | 0.002 | training hurts |
| 33 | B | `sadl` | its zero-epoch control | NAB | 7 | 0.590 / 0.603 | -0.014 [-0.122, +0.089] | 4 / 3 | 0.688 | 1.000 | not separated |
| 34 | B | `hitsjepa` | its zero-epoch control | synthetic | 15 | 0.859 / 0.507 | +0.352 [+0.282, +0.424] | 15 / 0 | <0.001 | 0.003 | training helps |
| 35 | B | `hitsjepa` | its zero-epoch control | SKAB | 16 | 0.618 / 0.398 | +0.219 [+0.172, +0.272] | 16 / 0 | <0.001 | 0.002 | training helps |
| 36 | B | `hitsjepa` | its zero-epoch control | NAB | 7 | 0.607 / 0.552 | +0.055 [-0.054, +0.156] | 6 / 1 | 0.219 | 1.000 | not separated |
| 37 | B | `rejepa` | its zero-epoch control | synthetic | 15 | 0.816 / 0.455 | +0.361 [+0.225, +0.508] | 15 / 0 | <0.001 | 0.003 | training helps |
| 38 | B | `rejepa` | its zero-epoch control | SKAB | 16 | 0.584 / 0.458 | +0.127 [+0.072, +0.183] | 12 / 4 | 0.001 | 0.046 | training helps |
| 39 | B | `rejepa` | its zero-epoch control | NAB | 7 | 0.616 / 0.479 | +0.137 [+0.026, +0.257] | 6 / 1 | 0.078 | 1.000 | not separated |
| 40 | B | `madjepa` | its zero-epoch control | synthetic | 15 | 0.930 / 0.802 | +0.128 [+0.074, +0.183] | 14 / 1 | <0.001 | 0.031 | training helps |
| 41 | B | `madjepa` | its zero-epoch control | SKAB | 16 | 0.840 / 0.839 | +0.001 [-0.002, +0.003] | 11 / 5 | 0.404 | 1.000 | not separated |
| 42 | B | `madjepa` | its zero-epoch control | NAB | 7 | 0.650 / 0.653 | -0.003 [-0.122, +0.107] | 4 / 3 | 0.938 | 1.000 | not separated |
| 43 | C | `logcosh` | `lewm`, trained | synthetic | 15 | 0.934 / 0.933 | +0.001 [+0.000, +0.002] | 13 / 2 | 0.083 | 1.000 | not separated |
| 44 | C | `logcosh` | `lewm`, trained | SKAB | 16 | 0.714 / 0.726 | -0.012 [-0.023, -0.003] | 5 / 11 | 0.029 | 0.783 | not separated |
| 45 | C | `logcosh` | `lewm`, trained | NAB | 7 | 0.619 / 0.622 | -0.004 [-0.010, +0.002] | 3 / 4 | 0.469 | 1.000 | not separated |
| 46 | C | `lindjepa` | `lewm`, trained | synthetic | 15 | 0.930 / 0.933 | -0.003 [-0.007, -0.000] | 3 / 12 | 0.055 | 1.000 | not separated |
| 47 | C | `lindjepa` | `lewm`, trained | SKAB | 16 | 0.663 / 0.726 | -0.063 [-0.095, -0.037] | 0 / 16 | <0.001 | 0.002 | behind |
| 48 | C | `lindjepa` | `lewm`, trained | NAB | 7 | 0.623 / 0.622 | +0.001 [-0.012, +0.012] | 5 / 2 | 0.812 | 1.000 | not separated |
| 49 | C | `svreg` | `lewm`, trained | synthetic | 15 | 0.920 / 0.933 | -0.013 [-0.021, -0.007] | 2 / 13 | <0.001 | 0.016 | behind |
| 50 | C | `svreg` | `lewm`, trained | SKAB | 16 | 0.481 / 0.726 | -0.245 [-0.313, -0.180] | 0 / 16 | <0.001 | 0.002 | behind |
| 51 | C | `svreg` | `lewm`, trained | NAB | 7 | 0.620 / 0.622 | -0.002 [-0.025, +0.019] | 3 / 4 | 0.938 | 1.000 | not separated |
| 52 | C | `sadl` | `lewm`, trained | synthetic | 15 | 0.915 / 0.933 | -0.019 [-0.026, -0.010] | 1 / 14 | 0.002 | 0.068 | not separated |
| 53 | C | `sadl` | `lewm`, trained | SKAB | 16 | 0.295 / 0.726 | -0.431 [-0.537, -0.326] | 0 / 16 | <0.001 | 0.002 | behind |
| 54 | C | `sadl` | `lewm`, trained | NAB | 7 | 0.590 / 0.622 | -0.033 [-0.087, +0.017] | 3 / 4 | 0.375 | 1.000 | not separated |
