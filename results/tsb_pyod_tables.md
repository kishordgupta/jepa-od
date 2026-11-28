#### What ran. Scored: series with a score vector. Time limit: runs stopped at the limit of the plan. Non-finite: series whose score vector has NaN or infinite values; constant: series whose score is the same at every timestamp after those are replaced (it then ranks nothing). Seconds: fitting plus scoring one series, completed runs.

| detector | M: scored | M: time limit / other error | M: non-finite / constant score | M: seconds, median / max | M: memory, max (GB) | U: scored | U: time limit / other error | U: non-finite / constant score | U: seconds, median / max | U: memory, max (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `TimeSeriesOD` + `IForest` | 200 of 200 | 0 / 0 | 0 / 0 | 4 / 43 | 13 | 870 of 870 | 0 / 0 | 0 / 3 | 1 / 47 | 1 |
| `TimeSeriesOD` + `KNN` | 200 of 200 | 0 / 0 | 0 / 0 | 6 / 155 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 74 | 1 |
| `TimeSeriesOD` + `PCA` | 200 of 200 | 0 / 0 | 0 / 0 | 13 / 2522 | 27 | 870 of 870 | 0 / 0 | 0 / 3 | 1 / 46 | 2 |
| `TimeSeriesOD` + `AutoEncoder` | 200 of 200 | 0 / 0 | 0 / 0 | 22 / 99 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 7 / 109 | 1 |
| `TimeSeriesOD` + `LOF` | 200 of 200 | 0 / 0 | 0 / 0 | 7 / 151 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 72 | 2 |
| `TimeSeriesOD` + `HBOS` | 200 of 200 | 0 / 0 | 0 / 0 | 12 / 90 | 16 | 870 of 870 | 0 / 0 | 0 / 3 | 3 / 50 | 1 |
| `TimeSeriesOD` + `ECOD` | 200 of 200 | 0 / 0 | 0 / 0 | 26 / 402 | 67 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 63 | 4 |
| `TimeSeriesOD` + `COPOD` | 200 of 200 | 0 / 0 | 0 / 0 | 26 / 399 | 67 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 64 | 4 |
| `LSTMAD` | 200 of 200 | 0 / 0 | 0 / 0 | 119 / 1562 | 32 | 870 of 870 | 0 / 0 | 0 / 0 | 37 / 1561 | 36 |
| `AnomalyTransformer` | 200 of 200 | 0 / 0 | 0 / 0 | 84 / 842 | 25 | 870 of 870 | 0 / 0 | 0 / 0 | 24 / 900 | 3 |
| `MatrixProfile` | 161 of 200 | 39 / 0 | 105 / 75 | 509 / 14194 | 1 | 859 of 870 | 11 / 0 | 43 / 3 | 2 / 12672 | 1 |
| `SpectralResidual` | 200 of 200 | 0 / 0 | 0 / 0 | 0 / 8 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 0 / 1 | 1 |
| `KShape` | 198 of 200 | 2 / 0 | 0 / 0 | 519 / 9254 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 8 / 898 | 2 |
| `SAND` | 200 of 200 | 0 / 0 | 0 / 0 | 265 / 5989 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 7 / 270 | 2 |

#### The 28 tests of the plan: A = the default JEPA detector (`lejepa`, trained, `pred`), B = a PyOD detector at its class defaults; VUS-PR on the series B scored (two-sided Wilcoxon signed-rank over series, Holm over the 28; CI: bootstrap over series)

|  | set | PyOD detector (B) | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading |
|---|---|---|---|---|---|---|---|---|---|
| 1 | multivariate (200) | `TimeSeriesOD` + `IForest` | 200 | 0.352 / 0.353 | -0.001 [-0.033, +0.032] | 102 / 98 | 0.814 | 1.000 | not separated |
| 2 | multivariate (200) | `TimeSeriesOD` + `KNN` | 200 | 0.352 / 0.452 | -0.100 [-0.136, -0.065] | 57 / 143 | <0.001 | <0.001 | JEPA behind |
| 3 | multivariate (200) | `TimeSeriesOD` + `PCA` | 200 | 0.352 / 0.408 | -0.056 [-0.086, -0.027] | 87 / 113 | 0.003 | 0.031 | JEPA behind |
| 4 | multivariate (200) | `TimeSeriesOD` + `AutoEncoder` | 200 | 0.352 / 0.440 | -0.088 [-0.119, -0.059] | 84 / 116 | <0.001 | 0.001 | JEPA behind |
| 5 | multivariate (200) | `TimeSeriesOD` + `LOF` | 200 | 0.352 / 0.423 | -0.071 [-0.109, -0.033] | 79 / 121 | <0.001 | 0.007 | JEPA behind |
| 6 | multivariate (200) | `TimeSeriesOD` + `HBOS` | 200 | 0.352 / 0.361 | -0.009 [-0.046, +0.028] | 93 / 107 | 0.239 | 0.956 | not separated |
| 7 | multivariate (200) | `TimeSeriesOD` + `ECOD` | 200 | 0.352 / 0.406 | -0.054 [-0.088, -0.022] | 100 / 100 | 0.020 | 0.158 | not separated |
| 8 | multivariate (200) | `TimeSeriesOD` + `COPOD` | 200 | 0.352 / 0.413 | -0.061 [-0.095, -0.028] | 83 / 117 | 0.003 | 0.031 | JEPA behind |
| 9 | multivariate (200) | `LSTMAD` | 200 | 0.352 / 0.329 | +0.023 [+0.002, +0.044] | 99 / 101 | 0.084 | 0.507 | not separated |
| 10 | multivariate (200) | `AnomalyTransformer` | 200 | 0.352 / 0.254 | +0.098 [+0.073, +0.124] | 127 / 73 | <0.001 | <0.001 | JEPA ahead |
| 11 | multivariate (200) | `MatrixProfile` | 161 | 0.423 / 0.197 | +0.227 [+0.184, +0.269] | 131 / 30 | <0.001 | <0.001 | JEPA ahead |
| 12 | multivariate (200) | `SpectralResidual` | 200 | 0.352 / 0.237 | +0.115 [+0.085, +0.145] | 148 / 52 | <0.001 | <0.001 | JEPA ahead |
| 13 | multivariate (200) | `KShape` | 198 | 0.354 / 0.241 | +0.113 [+0.078, +0.148] | 134 / 64 | <0.001 | <0.001 | JEPA ahead |
| 14 | multivariate (200) | `SAND` | 200 | 0.352 / 0.226 | +0.126 [+0.091, +0.162] | 144 / 56 | <0.001 | <0.001 | JEPA ahead |
| 15 | univariate (870) | `TimeSeriesOD` + `IForest` | 870 | 0.267 / 0.217 | +0.050 [+0.033, +0.066] | 416 / 454 | 0.091 | 0.507 | not separated |
| 16 | univariate (870) | `TimeSeriesOD` + `KNN` | 870 | 0.267 / 0.404 | -0.138 [-0.160, -0.115] | 228 / 640 | <0.001 | <0.001 | JEPA behind |
| 17 | univariate (870) | `TimeSeriesOD` + `PCA` | 870 | 0.267 / 0.245 | +0.022 [+0.007, +0.037] | 414 / 454 | 0.600 | 1.000 | not separated |
| 18 | univariate (870) | `TimeSeriesOD` + `AutoEncoder` | 870 | 0.267 / 0.408 | -0.141 [-0.163, -0.119] | 235 / 635 | <0.001 | <0.001 | JEPA behind |
| 19 | univariate (870) | `TimeSeriesOD` + `LOF` | 870 | 0.267 / 0.372 | -0.106 [-0.130, -0.081] | 260 / 608 | <0.001 | <0.001 | JEPA behind |
| 20 | univariate (870) | `TimeSeriesOD` + `HBOS` | 870 | 0.267 / 0.199 | +0.067 [+0.051, +0.084] | 465 / 405 | <0.001 | <0.001 | JEPA ahead |
| 21 | univariate (870) | `TimeSeriesOD` + `ECOD` | 870 | 0.267 / 0.208 | +0.059 [+0.043, +0.075] | 488 / 382 | <0.001 | <0.001 | JEPA ahead |
| 22 | univariate (870) | `TimeSeriesOD` + `COPOD` | 870 | 0.267 / 0.222 | +0.045 [+0.029, +0.061] | 471 / 399 | <0.001 | 0.007 | JEPA ahead |
| 23 | univariate (870) | `LSTMAD` | 870 | 0.267 / 0.389 | -0.123 [-0.146, -0.099] | 312 / 555 | <0.001 | <0.001 | JEPA behind |
| 24 | univariate (870) | `AnomalyTransformer` | 870 | 0.267 / 0.168 | +0.099 [+0.081, +0.116] | 573 / 297 | <0.001 | <0.001 | JEPA ahead |
| 25 | univariate (870) | `MatrixProfile` | 859 | 0.269 / 0.240 | +0.030 [+0.004, +0.056] | 401 / 458 | 0.478 | 1.000 | not separated |
| 26 | univariate (870) | `SpectralResidual` | 870 | 0.267 / 0.366 | -0.099 [-0.126, -0.072] | 370 / 499 | <0.001 | <0.001 | JEPA behind |
| 27 | univariate (870) | `KShape` | 870 | 0.267 / 0.224 | +0.043 [+0.019, +0.067] | 436 / 434 | 0.024 | 0.168 | not separated |
| 28 | univariate (870) | `SAND` | 870 | 0.267 / 0.189 | +0.078 [+0.054, +0.102] | 466 / 404 | <0.001 | <0.001 | JEPA ahead |

#### Tally of the tests that are read (detectors that scored at least half of the series of a set)

| set | JEPA ahead | JEPA behind | not separated |
|---|---|---|---|
| multivariate | 5 | 5 | 4 |
| univariate | 5 | 5 | 4 |

#### Mean VUS-PR per list (in brackets: the number of series scored, when not all). The rows below the PyOD detectors are from Sections 7.9 and 7.10.

| detector | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| `TimeSeriesOD` + `IForest` | 0.346 | 0.412 | 0.353 | 0.249 | 0.113 |
| `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 |
| `TimeSeriesOD` + `PCA` | 0.404 | 0.444 | 0.402 | 0.339 | 0.119 |
| `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 |
| `TimeSeriesOD` + `LOF` | 0.414 | 0.505 | 0.474 | 0.434 | 0.291 |
| `TimeSeriesOD` + `HBOS` | 0.355 | 0.418 | 0.333 | 0.225 | 0.098 |
| `TimeSeriesOD` + `ECOD` | 0.404 | 0.431 | 0.357 | 0.260 | 0.093 |
| `TimeSeriesOD` + `COPOD` | 0.411 | 0.432 | 0.382 | 0.276 | 0.098 |
| `LSTMAD` | 0.324 | 0.380 | 0.399 | 0.358 | 0.385 |
| `AnomalyTransformer` | 0.253 | 0.268 | 0.227 | 0.207 | 0.120 |
| `MatrixProfile` | 0.192 (144) | 0.238 (17) | 0.288 (342) | 0.228 (47) | 0.205 (470) |
| `SpectralResidual` | 0.236 | 0.247 | 0.290 | 0.306 | 0.428 |
| `KShape` | 0.240 (179) | 0.254 (19) | 0.249 | 0.225 | 0.205 |
| `SAND` | 0.221 | 0.271 | 0.220 | 0.204 | 0.165 |
| JEPA default (`lejepa`, `pred`) | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 |
| JEPA `lewm`, `pred` | 0.386 | 0.441 | 0.394 | 0.398 | 0.213 |
| JEPA `vicreg`, `pred` | 0.360 | 0.390 | 0.417 | 0.410 | 0.242 |
| JEPA default, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 |
| no network: raw patches, `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 |
| JEPA default, constant training channels at unit scale (Section 7.9) | 0.340 |  |  |  |  |
| TSB-AD's PCA / Sub-PCA, re-run with its tuned settings | 0.307 | 0.323 | 0.417 | 0.326 | 0.146 |

#### All nine measures, multivariate series (200), sorted by VUS-PR: the PyOD detectors that scored every series, and five rows of Sections 7.9 to 7.12. Among those 12 PyOD detectors and itself, the default JEPA detector is number 9 of 13. Not listed, because they did not score every series: `MatrixProfile` (161), `KShape` (198).

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| `TimeSeriesOD` + `KNN` | 0.452 | 0.769 | 0.418 | 0.747 | 0.470 | 0.577 | 0.515 | 0.470 | 0.848 |
| `TimeSeriesOD` + `AutoEncoder` | 0.440 | 0.764 | 0.400 | 0.745 | 0.460 | 0.553 | 0.494 | 0.409 | 0.833 |
| `TimeSeriesOD` + `LOF` | 0.423 | 0.774 | 0.384 | 0.755 | 0.440 | 0.569 | 0.498 | 0.409 | 0.839 |
| `TimeSeriesOD` + `COPOD` | 0.413 | 0.762 | 0.381 | 0.741 | 0.436 | 0.596 | 0.497 | 0.420 | 0.825 |
| `TimeSeriesOD` + `PCA` | 0.408 | 0.725 | 0.376 | 0.703 | 0.430 | 0.537 | 0.475 | 0.424 | 0.825 |
| `TimeSeriesOD` + `ECOD` | 0.406 | 0.766 | 0.376 | 0.744 | 0.430 | 0.616 | 0.503 | 0.403 | 0.830 |
| JEPA `lewm`, `pred` | 0.392 | 0.761 | 0.362 | 0.734 | 0.414 | 0.632 | 0.554 | 0.359 | 0.838 |
| JEPA `vicreg`, `pred` | 0.363 | 0.748 | 0.338 | 0.721 | 0.388 | 0.619 | 0.534 | 0.350 | 0.831 |
| `TimeSeriesOD` + `HBOS` | 0.361 | 0.734 | 0.328 | 0.711 | 0.381 | 0.555 | 0.460 | 0.381 | 0.812 |
| JEPA default, `embed` | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| `TimeSeriesOD` + `IForest` | 0.353 | 0.715 | 0.323 | 0.687 | 0.373 | 0.550 | 0.453 | 0.376 | 0.805 |
| **JEPA default (`lejepa`, `pred`)** | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| no network: raw patches, `embed` | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| `LSTMAD` | 0.329 | 0.740 | 0.295 | 0.685 | 0.359 | 0.673 | 0.582 | 0.341 | 0.858 |
| `AnomalyTransformer` | 0.254 | 0.704 | 0.210 | 0.630 | 0.270 | 0.643 | 0.452 | 0.176 | 0.810 |
| `SpectralResidual` | 0.237 | 0.709 | 0.229 | 0.667 | 0.285 | 0.906 | 0.508 | 0.264 | 0.813 |
| `SAND` | 0.226 | 0.655 | 0.174 | 0.605 | 0.244 | 0.448 | 0.304 | 0.196 | 0.775 |

Highest per measure: VUS-PR `TimeSeriesOD` + `KNN`; VUS-ROC `TimeSeriesOD` + `LOF`; AUC-PR `TimeSeriesOD` + `KNN`; AUC-ROC `TimeSeriesOD` + `LOF`; Standard-F1 `TimeSeriesOD` + `KNN`; PA-F1 `SpectralResidual`; Event-based-F1 `LSTMAD`; R-based-F1 `TimeSeriesOD` + `KNN`; Affiliation-F `LSTMAD`.

#### All nine measures, univariate series (870), sorted by VUS-PR: the PyOD detectors that scored every series, and five rows of Sections 7.9 to 7.12. Among those 13 PyOD detectors and itself, the default JEPA detector is number 6 of 14. Not listed, because they did not score every series: `MatrixProfile` (859).

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| no network: raw patches, `embed` | 0.508 | 0.841 | 0.446 | 0.802 | 0.486 | 0.703 | 0.611 | 0.504 | 0.908 |
| JEPA default, `embed` | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| `TimeSeriesOD` + `AutoEncoder` | 0.408 | 0.839 | 0.278 | 0.818 | 0.343 | 0.435 | 0.386 | 0.328 | 0.876 |
| `TimeSeriesOD` + `KNN` | 0.404 | 0.846 | 0.315 | 0.828 | 0.374 | 0.456 | 0.415 | 0.356 | 0.882 |
| `LSTMAD` | 0.389 | 0.847 | 0.426 | 0.795 | 0.476 | 0.847 | 0.737 | 0.483 | 0.927 |
| `TimeSeriesOD` + `LOF` | 0.372 | 0.834 | 0.280 | 0.818 | 0.345 | 0.443 | 0.388 | 0.324 | 0.867 |
| `SpectralResidual` | 0.366 | 0.836 | 0.398 | 0.784 | 0.452 | 0.871 | 0.703 | 0.480 | 0.898 |
| JEPA `vicreg`, `pred` | 0.322 | 0.817 | 0.311 | 0.777 | 0.349 | 0.551 | 0.461 | 0.387 | 0.846 |
| JEPA `lewm`, `pred` | 0.296 | 0.818 | 0.272 | 0.772 | 0.320 | 0.557 | 0.464 | 0.347 | 0.844 |
| **JEPA default (`lejepa`, `pred`)** | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| `TimeSeriesOD` + `PCA` | 0.245 | 0.694 | 0.205 | 0.662 | 0.244 | 0.303 | 0.266 | 0.234 | 0.801 |
| `KShape` | 0.224 | 0.741 | 0.115 | 0.688 | 0.167 | 0.271 | 0.204 | 0.153 | 0.804 |
| `TimeSeriesOD` + `COPOD` | 0.222 | 0.679 | 0.182 | 0.648 | 0.216 | 0.287 | 0.249 | 0.221 | 0.782 |
| `TimeSeriesOD` + `IForest` | 0.217 | 0.715 | 0.174 | 0.687 | 0.212 | 0.283 | 0.239 | 0.205 | 0.791 |
| `TimeSeriesOD` + `ECOD` | 0.208 | 0.664 | 0.174 | 0.633 | 0.211 | 0.288 | 0.240 | 0.206 | 0.776 |
| `TimeSeriesOD` + `HBOS` | 0.199 | 0.676 | 0.159 | 0.644 | 0.196 | 0.256 | 0.215 | 0.185 | 0.776 |
| `SAND` | 0.189 | 0.691 | 0.097 | 0.631 | 0.146 | 0.257 | 0.182 | 0.139 | 0.785 |
| `AnomalyTransformer` | 0.168 | 0.739 | 0.141 | 0.639 | 0.198 | 0.561 | 0.377 | 0.191 | 0.806 |

Highest per measure: VUS-PR no network: raw patches, `embed`; VUS-ROC `LSTMAD`; AUC-PR no network: raw patches, `embed`; AUC-ROC `TimeSeriesOD` + `KNN`; Standard-F1 no network: raw patches, `embed`; PA-F1 `SpectralResidual`; Event-based-F1 `LSTMAD`; R-based-F1 no network: raw patches, `embed`; Affiliation-F `LSTMAD`.

#### Not a test: the PyOD class at its defaults next to the column of the same algorithm in TSB-AD's published table (TSB-AD's own implementation, with the settings it tuned on its tuning lists; evaluation lists only, the series the PyOD class scored)

| list | PyOD class, defaults | published column | series | PyOD / published | difference | PyOD better / worse | JEPA default on the same series |
|---|---|---|---|---|---|---|---|
| M-Eva | `TimeSeriesOD` + `IForest` | IForest | 180 | 0.346 / 0.203 | +0.144 | 120 / 60 | 0.351 |
| M-Eva | `TimeSeriesOD` + `KNN` | KNN | 180 | 0.445 / 0.184 | +0.262 | 149 / 31 | 0.351 |
| M-Eva | `TimeSeriesOD` + `PCA` | PCA | 180 | 0.404 / 0.310 | +0.095 | 120 / 60 | 0.351 |
| M-Eva | `TimeSeriesOD` + `AutoEncoder` | AutoEncoder | 180 | 0.430 / 0.295 | +0.135 | 105 / 75 | 0.351 |
| M-Eva | `TimeSeriesOD` + `LOF` | LOF | 180 | 0.414 / 0.139 | +0.275 | 149 / 31 | 0.351 |
| M-Eva | `TimeSeriesOD` + `HBOS` | HBOS | 180 | 0.355 / 0.190 | +0.165 | 125 / 55 | 0.351 |
| M-Eva | `TimeSeriesOD` + `COPOD` | COPOD | 180 | 0.411 / 0.203 | +0.208 | 131 / 49 | 0.351 |
| M-Eva | `LSTMAD` | LSTMAD | 180 | 0.324 / 0.307 | +0.017 | 109 / 71 | 0.351 |
| M-Eva | `AnomalyTransformer` | AnomalyTransformer | 180 | 0.253 / 0.118 | +0.134 | 125 / 55 | 0.351 |
| U-Eva | `TimeSeriesOD` + `IForest` | Sub-IForest | 350 | 0.353 / 0.223 | +0.130 | 238 / 112 | 0.378 |
| U-Eva | `TimeSeriesOD` + `KNN` | Sub-KNN | 350 | 0.541 / 0.350 | +0.191 | 249 / 101 | 0.378 |
| U-Eva | `TimeSeriesOD` + `PCA` | Sub-PCA | 350 | 0.402 / 0.423 | -0.021 | 198 / 152 | 0.378 |
| U-Eva | `TimeSeriesOD` + `AutoEncoder` | AutoEncoder | 350 | 0.512 / 0.261 | +0.251 | 291 / 59 | 0.378 |
| U-Eva | `TimeSeriesOD` + `LOF` | Sub-LOF | 350 | 0.474 / 0.253 | +0.221 | 246 / 104 | 0.378 |
| U-Eva | `TimeSeriesOD` + `HBOS` | Sub-HBOS | 350 | 0.333 / 0.228 | +0.104 | 224 / 126 | 0.378 |
| U-Eva | `LSTMAD` | LSTMAD | 350 | 0.399 / 0.325 | +0.074 | 232 / 109 | 0.378 |
| U-Eva | `AnomalyTransformer` | AnomalyTransformer | 350 | 0.227 / 0.120 | +0.108 | 265 / 85 | 0.378 |
| U-Eva | `MatrixProfile` | MatrixProfile | 342 | 0.288 / 0.350 | -0.061 | 169 / 173 | 0.385 |
| U-Eva | `SpectralResidual` | SR | 350 | 0.290 / 0.324 | -0.034 | 147 / 191 | 0.378 |
| U-Eva | `KShape` | KShapeAD | 350 | 0.249 / 0.401 | -0.152 | 149 / 201 | 0.378 |
| U-Eva | `SAND` | SAND | 350 | 0.220 / 0.344 | -0.124 | 156 / 194 | 0.378 |

#### Mean VUS-PR per source dataset, multivariate series (the lists pooled; a PyOD mean is over the series of the dataset the detector scored; of 14 PyOD detectors)

| dataset | series | JEPA default | best PyOD detector of the dataset | PyOD detectors above the JEPA default | IForest | KNN | PCA | AutoEncoder | LOF | HBOS | ECOD | COPOD | LSTMAD | AnomalyTransformer | MatrixProfile | SpectralResidual | KShape | SAND |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.586 (KNN) | 9 | 0.341 | 0.586 | 0.381 | 0.509 | 0.554 | 0.311 | 0.349 | 0.332 | 0.225 | 0.126 | 0.147 | 0.096 | 0.149 | 0.119 |
| Exathlon | 27 | 0.898 | 0.998 (HBOS) | 6 | 0.992 | 0.902 | 0.902 | 0.843 | 0.870 | 0.998 | 0.978 | 0.994 | 0.826 | 0.815 | 0.439 | 0.637 | 0.658 | 0.621 |
| SMAP | 27 | 0.286 | 0.510 (AutoEncoder) | 5 | 0.173 | 0.410 | 0.397 | 0.510 | 0.278 | 0.204 | 0.309 | 0.309 | 0.212 | 0.100 | 0.035 | 0.118 | 0.168 | 0.179 |
| GHL | 25 | 0.015 | 0.038 (COPOD) | 10 | 0.024 | 0.028 | 0.015 | 0.016 | 0.019 | 0.036 | 0.026 | 0.038 | 0.025 | 0.020 |  | 0.010 | 0.013 | 0.012 |
| SMD | 22 | 0.434 | 0.458 (PCA) | 3 | 0.267 | 0.457 | 0.458 | 0.405 | 0.437 | 0.181 | 0.221 | 0.235 | 0.400 | 0.170 | 0.048 | 0.263 | 0.158 | 0.130 |
| MSL | 16 | 0.399 | 0.559 (COPOD) | 4 | 0.231 | 0.390 | 0.390 | 0.429 | 0.421 | 0.378 | 0.536 | 0.559 | 0.325 | 0.204 | 0.072 | 0.101 | 0.225 | 0.140 |
| MITDB | 13 | 0.074 | 0.282 (LOF) | 10 | 0.127 | 0.241 | 0.140 | 0.224 | 0.282 | 0.158 | 0.158 | 0.144 | 0.104 | 0.080 | 0.073 | 0.038 | 0.038 | 0.043 |
| TAO | 13 | 0.841 | 0.999 (SpectralResidual) | 1 | 0.772 | 0.774 | 0.775 | 0.779 | 0.767 | 0.777 | 0.758 | 0.766 | 0.739 | 0.719 | 0.715 | 0.999 | 0.686 | 0.689 |
| OPPORTUNITY | 8 | 0.128 | 0.755 (COPOD) | 10 | 0.272 | 0.155 | 0.163 | 0.130 | 0.141 | 0.342 | 0.632 | 0.755 | 0.122 | 0.125 | 0.042 | 0.045 | 0.200 | 0.209 |
| CATSv2 | 6 | 0.161 | 0.148 (AutoEncoder) | 0 | 0.063 | 0.139 | 0.127 | 0.148 | 0.103 | 0.052 | 0.084 | 0.081 | 0.136 | 0.098 | 0.022 | 0.079 | 0.063 | 0.065 |
| LTDB | 5 | 0.295 | 0.617 (AutoEncoder) | 11 | 0.512 | 0.608 | 0.496 | 0.617 | 0.605 | 0.514 | 0.545 | 0.489 | 0.371 | 0.269 | 0.341 | 0.224 | 0.277 | 0.361 |
| SWaT | 2 | 0.357 | 0.454 (AnomalyTransformer) | 12 | 0.401 | 0.403 | 0.393 | 0.358 | 0.399 | 0.400 | 0.418 | 0.365 | 0.430 | 0.454 | 0.154 | 0.135 | 0.400 | 0.392 |
| CreditCard | 1 | 0.123 | 0.108 (SpectralResidual) | 0 | 0.048 | 0.056 | 0.057 | 0.057 | 0.057 | 0.042 | 0.055 | 0.056 | 0.074 | 0.022 |  | 0.108 | 0.020 | 0.020 |
| PSM | 1 | 0.197 | 0.262 (LOF) | 4 | 0.183 | 0.217 | 0.183 | 0.210 | 0.262 | 0.170 | 0.155 | 0.166 | 0.245 | 0.189 |  | 0.151 |  | 0.131 |
| Genesis | 1 | 0.030 | 0.084 (KNN) | 6 | 0.013 | 0.084 | 0.011 | 0.042 | 0.022 | 0.010 | 0.033 | 0.012 | 0.056 | 0.074 | 0.010 | 0.047 | 0.008 | 0.023 |
| GECCO | 1 | 0.039 | 0.219 (SpectralResidual) | 11 | 0.081 | 0.047 | 0.046 | 0.065 | 0.049 | 0.051 | 0.088 | 0.086 | 0.050 | 0.071 | 0.026 | 0.219 | 0.024 | 0.023 |
| Daphnet | 1 | 0.438 | 0.525 (PCA) | 2 | 0.466 | 0.390 | 0.525 | 0.365 | 0.059 | 0.404 | 0.250 | 0.281 | 0.356 | 0.175 | 0.038 | 0.249 | 0.036 | 0.085 |

#### Mean VUS-PR per source dataset, univariate series (the lists pooled; a PyOD mean is over the series of the dataset the detector scored; of 14 PyOD detectors)

| dataset | series | JEPA default | best PyOD detector of the dataset | PyOD detectors above the JEPA default | IForest | KNN | PCA | AutoEncoder | LOF | HBOS | ECOD | COPOD | LSTMAD | AnomalyTransformer | MatrixProfile | SpectralResidual | KShape | SAND |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.720 (SpectralResidual) | 6 | 0.113 | 0.158 | 0.112 | 0.298 | 0.162 | 0.102 | 0.095 | 0.094 | 0.621 | 0.184 | 0.245 | 0.720 | 0.285 | 0.232 |
| UCR | 228 | 0.036 | 0.414 (KNN) | 13 | 0.095 | 0.414 | 0.104 | 0.283 | 0.399 | 0.095 | 0.083 | 0.106 | 0.105 | 0.025 | 0.242 | 0.084 | 0.155 | 0.122 |
| WSD | 111 | 0.265 | 0.435 (AutoEncoder) | 3 | 0.067 | 0.380 | 0.109 | 0.435 | 0.368 | 0.035 | 0.052 | 0.042 | 0.257 | 0.088 | 0.020 | 0.210 | 0.046 | 0.029 |
| SMD | 38 | 0.506 | 0.791 (AutoEncoder) | 4 | 0.416 | 0.741 | 0.552 | 0.791 | 0.605 | 0.297 | 0.385 | 0.431 | 0.475 | 0.179 | 0.069 | 0.380 | 0.080 | 0.083 |
| Exathlon | 32 | 0.923 | 0.965 (COPOD) | 7 | 0.954 | 0.955 | 0.953 | 0.948 | 0.840 | 0.937 | 0.940 | 0.965 | 0.799 | 0.554 | 0.548 | 0.469 | 0.493 | 0.405 |
| OPPORTUNITY | 29 | 0.804 | 0.876 (COPOD) | 2 | 0.632 | 0.676 | 0.816 | 0.454 | 0.333 | 0.658 | 0.654 | 0.876 | 0.474 | 0.492 | 0.343 | 0.058 | 0.338 | 0.288 |
| NAB | 28 | 0.276 | 0.537 (KNN) | 8 | 0.394 | 0.537 | 0.484 | 0.496 | 0.472 | 0.363 | 0.355 | 0.370 | 0.196 | 0.192 | 0.246 | 0.170 | 0.244 | 0.234 |
| Stock | 20 | 0.719 | 0.973 (LSTMAD) | 2 | 0.597 | 0.599 | 0.598 | 0.599 | 0.597 | 0.558 | 0.563 | 0.561 | 0.973 | 0.636 | 0.503 | 0.971 | 0.494 | 0.506 |
| SVDB | 20 | 0.128 | 0.667 (LOF) | 9 | 0.326 | 0.641 | 0.348 | 0.559 | 0.667 | 0.293 | 0.320 | 0.280 | 0.201 | 0.104 | 0.124 | 0.074 | 0.114 | 0.080 |
| SMAP | 19 | 0.448 | 0.774 (AutoEncoder) | 6 | 0.283 | 0.666 | 0.458 | 0.774 | 0.558 | 0.281 | 0.522 | 0.529 | 0.270 | 0.176 | 0.338 | 0.340 | 0.354 | 0.345 |
| IOPS | 17 | 0.375 | 0.348 (AutoEncoder) | 0 | 0.133 | 0.306 | 0.176 | 0.348 | 0.334 | 0.111 | 0.141 | 0.117 | 0.281 | 0.118 | 0.099 | 0.210 | 0.105 | 0.075 |
| TODS | 15 | 0.487 | 0.764 (MatrixProfile) | 13 | 0.671 | 0.663 | 0.610 | 0.685 | 0.665 | 0.564 | 0.599 | 0.558 | 0.754 | 0.486 | 0.764 | 0.693 | 0.704 | 0.637 |
| NEK | 9 | 0.947 | 0.704 (PCA) | 0 | 0.692 | 0.692 | 0.704 | 0.619 | 0.603 | 0.659 | 0.587 | 0.635 | 0.606 | 0.329 | 0.314 | 0.313 | 0.343 | 0.279 |
| MSL | 9 | 0.388 | 0.557 (AutoEncoder) | 6 | 0.294 | 0.542 | 0.478 | 0.557 | 0.533 | 0.338 | 0.478 | 0.520 | 0.291 | 0.151 | 0.247 | 0.278 | 0.193 | 0.131 |
| MGAB | 9 | 0.008 | 0.425 (LOF) | 5 | 0.005 | 0.366 | 0.006 | 0.130 | 0.425 | 0.004 | 0.004 | 0.004 | 0.068 | 0.006 | 0.308 | 0.006 | 0.005 | 0.008 |
| LTDB | 9 | 0.316 | 0.614 (KNN) | 11 | 0.535 | 0.614 | 0.485 | 0.579 | 0.588 | 0.551 | 0.541 | 0.506 | 0.370 | 0.295 | 0.385 | 0.264 | 0.299 | 0.402 |
| MITDB | 8 | 0.101 | 0.269 (LOF) | 9 | 0.166 | 0.269 | 0.185 | 0.230 | 0.269 | 0.163 | 0.169 | 0.163 | 0.103 | 0.092 |  | 0.058 | 0.065 | 0.065 |
| SED | 3 | 0.048 | 0.932 (KShape) | 12 | 0.053 | 0.870 | 0.043 | 0.382 | 0.467 | 0.042 | 0.055 | 0.074 | 0.240 | 0.086 | 0.859 | 0.081 | 0.932 | 0.869 |
| TAO | 3 | 0.911 | 0.996 (SpectralResidual) | 3 | 0.776 | 0.776 | 0.775 | 0.776 | 0.740 | 0.745 | 0.715 | 0.717 | 0.995 | 0.914 | 0.700 | 0.996 | 0.692 | 0.707 |
| CATSv2 | 1 | 0.259 | 0.390 (KNN) | 7 | 0.100 | 0.390 | 0.262 | 0.297 | 0.386 | 0.108 | 0.103 | 0.110 | 0.312 | 0.100 | 0.306 | 0.235 | 0.248 | 0.263 |
| SWaT | 1 | 0.428 | 0.693 (LSTMAD) | 2 | 0.268 | 0.303 | 0.369 | 0.282 | 0.253 | 0.287 | 0.285 | 0.307 | 0.693 | 0.521 | 0.201 | 0.100 | 0.205 | 0.203 |
| Daphnet | 1 | 0.462 | 0.545 (KNN) | 4 | 0.532 | 0.545 | 0.479 | 0.544 | 0.280 | 0.270 | 0.416 | 0.373 | 0.403 | 0.105 | 0.036 | 0.247 | 0.044 | 0.123 |
| Power | 1 | 0.074 | 0.225 (KShape) | 14 | 0.114 | 0.078 | 0.083 | 0.088 | 0.121 | 0.076 | 0.129 | 0.078 | 0.092 | 0.140 | 0.148 | 0.091 | 0.225 | 0.142 |

#### Seconds to fit and score one series (completed runs only, so a detector that was stopped on long series looks faster than it is). The PyOD detectors ran on CPU threads (`AnomalyTransformer` on a shared H100), several at a time on a shared machine; the numbers are orders of magnitude, not a benchmark of speed.

| detector | M: median | M: mean | M: max | M: hours in all | U: median | U: mean | U: max | U: hours in all |
|---|---|---|---|---|---|---|---|---|
| JEPA default (one shared H100) | 9.8 | 15.5 | 58 | 0.9 | 2.5 | 7.2 | 79 | 1.7 |
| `TimeSeriesOD` + `IForest` | 4.2 | 7.7 | 43 | 0.4 | 0.8 | 2.4 | 47 | 0.6 |
| `TimeSeriesOD` + `KNN` | 6.3 | 20.0 | 155 | 1.1 | 0.6 | 2.7 | 74 | 0.6 |
| `TimeSeriesOD` + `PCA` | 13.4 | 73.0 | 2522 | 4.1 | 0.6 | 2.0 | 46 | 0.5 |
| `TimeSeriesOD` + `AutoEncoder` | 21.9 | 29.9 | 99 | 1.7 | 6.6 | 11.2 | 109 | 2.7 |
| `TimeSeriesOD` + `LOF` | 7.0 | 20.5 | 151 | 1.1 | 0.7 | 2.7 | 72 | 0.7 |
| `TimeSeriesOD` + `HBOS` | 11.7 | 15.7 | 90 | 0.9 | 3.4 | 5.1 | 50 | 1.2 |
| `TimeSeriesOD` + `ECOD` | 26.5 | 43.5 | 402 | 2.4 | 1.4 | 3.8 | 63 | 0.9 |
| `TimeSeriesOD` + `COPOD` | 26.2 | 43.5 | 399 | 2.4 | 1.4 | 3.8 | 64 | 0.9 |
| `LSTMAD` | 119.2 | 301.1 | 1562 | 16.7 | 36.7 | 123.4 | 1561 | 29.8 |
| `AnomalyTransformer` | 84.0 | 218.9 | 842 | 12.2 | 23.6 | 92.4 | 900 | 22.3 |
| `MatrixProfile` | 509.2 | 2358.4 | 14194 | 105.5 | 2.1 | 188.1 | 12672 | 44.9 |
| `SpectralResidual` | 0.2 | 0.6 | 8 | 0.0 | 0.0 | 0.0 | 1 | 0.0 |
| `KShape` | 519.3 | 865.8 | 9254 | 47.6 | 7.9 | 48.7 | 898 | 11.8 |
| `SAND` | 265.1 | 657.1 | 5989 | 36.5 | 6.7 | 21.4 | 270 | 5.2 |

#### Not in the plan: the same comparison on the timestamps after the training prefix only. 22 of the 200 multivariate series have labelled anomalies inside the training prefix and 0 have none after it; 177 of the 870 univariate series have labelled anomalies inside the training prefix and 6 have none after it (those are left out here). VUS-PR, A = the default JEPA detector; the scores are the stored ones, cut at the end of the prefix; p: two-sided Wilcoxon signed-rank, not corrected for the 28 comparisons.

| set | PyOD detector (B) | series | whole series: A / B | whole series: A − B | after the prefix: A / B | after the prefix: A − B | after the prefix: A / B better | p (not corrected) | same sign |
|---|---|---|---|---|---|---|---|---|---|
| multivariate | `TimeSeriesOD` + `IForest` | 200 | 0.352 / 0.353 | -0.001 | 0.364 / 0.365 | -0.001 | 95 / 105 | 0.435 | yes |
| multivariate | `TimeSeriesOD` + `KNN` | 200 | 0.352 / 0.452 | -0.100 | 0.364 / 0.464 | -0.100 | 55 / 145 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `PCA` | 200 | 0.352 / 0.408 | -0.056 | 0.364 / 0.419 | -0.055 | 82 / 118 | 0.001 | yes |
| multivariate | `TimeSeriesOD` + `AutoEncoder` | 200 | 0.352 / 0.440 | -0.088 | 0.364 / 0.445 | -0.082 | 83 / 117 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `LOF` | 200 | 0.352 / 0.423 | -0.071 | 0.364 / 0.434 | -0.070 | 78 / 122 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `HBOS` | 200 | 0.352 / 0.361 | -0.009 | 0.364 / 0.371 | -0.007 | 89 / 111 | 0.194 | yes |
| multivariate | `TimeSeriesOD` + `ECOD` | 200 | 0.352 / 0.406 | -0.054 | 0.364 / 0.427 | -0.064 | 74 / 126 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `COPOD` | 200 | 0.352 / 0.413 | -0.061 | 0.364 / 0.436 | -0.072 | 68 / 132 | <0.001 | yes |
| multivariate | `LSTMAD` | 200 | 0.352 / 0.329 | +0.023 | 0.364 / 0.336 | +0.028 | 101 / 99 | 0.049 | yes |
| multivariate | `AnomalyTransformer` | 200 | 0.352 / 0.254 | +0.098 | 0.364 / 0.262 | +0.101 | 127 / 73 | <0.001 | yes |
| multivariate | `MatrixProfile` | 161 | 0.423 / 0.197 | +0.227 | 0.437 / 0.203 | +0.234 | 130 / 31 | <0.001 | yes |
| multivariate | `SpectralResidual` | 200 | 0.352 / 0.237 | +0.115 | 0.364 / 0.259 | +0.104 | 138 / 62 | <0.001 | yes |
| multivariate | `KShape` | 198 | 0.354 / 0.241 | +0.113 | 0.366 / 0.259 | +0.107 | 132 / 66 | <0.001 | yes |
| multivariate | `SAND` | 200 | 0.352 / 0.226 | +0.126 | 0.364 / 0.246 | +0.118 | 138 / 62 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `IForest` | 864 | 0.267 / 0.217 | +0.050 | 0.282 / 0.229 | +0.053 | 418 / 446 | 0.044 | yes |
| univariate | `TimeSeriesOD` + `KNN` | 864 | 0.267 / 0.404 | -0.138 | 0.282 / 0.413 | -0.132 | 241 / 621 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `PCA` | 864 | 0.267 / 0.245 | +0.022 | 0.282 / 0.254 | +0.028 | 422 / 440 | 0.250 | yes |
| univariate | `TimeSeriesOD` + `AutoEncoder` | 864 | 0.267 / 0.408 | -0.141 | 0.282 / 0.420 | -0.138 | 238 / 626 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `LOF` | 864 | 0.267 / 0.372 | -0.106 | 0.282 / 0.381 | -0.100 | 272 / 590 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `HBOS` | 864 | 0.267 / 0.199 | +0.067 | 0.282 / 0.210 | +0.072 | 465 / 399 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `ECOD` | 864 | 0.267 / 0.208 | +0.059 | 0.282 / 0.221 | +0.060 | 434 / 429 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `COPOD` | 864 | 0.267 / 0.222 | +0.045 | 0.282 / 0.235 | +0.047 | 447 / 416 | 0.002 | yes |
| univariate | `LSTMAD` | 864 | 0.267 / 0.389 | -0.123 | 0.282 / 0.417 | -0.135 | 307 / 555 | <0.001 | yes |
| univariate | `AnomalyTransformer` | 864 | 0.267 / 0.168 | +0.099 | 0.282 / 0.188 | +0.094 | 560 / 304 | <0.001 | yes |
| univariate | `MatrixProfile` | 853 | 0.269 / 0.240 | +0.030 | 0.284 / 0.256 | +0.029 | 400 / 453 | 0.471 | yes |
| univariate | `SpectralResidual` | 864 | 0.267 / 0.366 | -0.099 | 0.282 / 0.402 | -0.120 | 359 / 504 | <0.001 | yes |
| univariate | `KShape` | 864 | 0.267 / 0.224 | +0.043 | 0.282 / 0.235 | +0.046 | 436 / 428 | 0.011 | yes |
| univariate | `SAND` | 864 | 0.267 / 0.189 | +0.078 | 0.282 / 0.202 | +0.080 | 457 / 407 | <0.001 | yes |

#### Not in the plan: the ten tests in which the default JEPA detector is behind, by group of source datasets. Mean of A − B (VUS-PR), in brackets the number of series and on how many A / B is better.

| set | PyOD detector (B) | all series | ECG recordings (SVDB, MITDB, LTDB) | UCR | YAHOO | all other datasets |
|---|---|---|---|---|---|---|
| multivariate | `TimeSeriesOD` + `KNN` | -0.100 (200) | -0.341 (49; 0 / 49) |  |  | -0.022 (151; 57 / 94) |
| multivariate | `TimeSeriesOD` + `PCA` | -0.056 (200) | -0.173 (49; 10 / 39) |  |  | -0.018 (151; 77 / 74) |
| multivariate | `TimeSeriesOD` + `AutoEncoder` | -0.088 (200) | -0.288 (49; 3 / 46) |  |  | -0.023 (151; 81 / 70) |
| multivariate | `TimeSeriesOD` + `LOF` | -0.071 (200) | -0.331 (49; 0 / 49) |  |  | +0.013 (151; 79 / 72) |
| multivariate | `TimeSeriesOD` + `COPOD` | -0.061 (200) | -0.142 (49; 8 / 41) |  |  | -0.035 (151; 75 / 76) |
| univariate | `TimeSeriesOD` + `KNN` | -0.138 (870) | -0.386 (37; 1 / 36) | -0.378 (228; 11 / 217) | +0.057 (259; 97 / 162) | -0.098 (346; 119 / 225) |
| univariate | `TimeSeriesOD` + `AutoEncoder` | -0.141 (870) | -0.325 (37; 4 / 33) | -0.246 (228; 32 / 196) | -0.082 (259; 80 / 179) | -0.096 (346; 119 / 227) |
| univariate | `TimeSeriesOD` + `LOF` | -0.106 (870) | -0.394 (37; 1 / 36) | -0.363 (228; 14 / 214) | +0.054 (259; 96 / 163) | -0.025 (346; 149 / 195) |
| univariate | `LSTMAD` | -0.123 (870) | -0.053 (37; 8 / 29) | -0.068 (228; 65 / 163) | -0.406 (259; 40 / 217) | +0.046 (346; 199 / 146) |
| univariate | `SpectralResidual` | -0.099 (870) | +0.051 (37; 33 / 4) | -0.048 (228; 89 / 139) | -0.505 (259; 26 / 232) | +0.155 (346; 222 / 124) |
