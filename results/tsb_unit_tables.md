#### Without a network, multivariate series (200): mean VUS-PR by kind of series. Unit: all sub-sequences of that many timestamps of the standardised series; Gaussian: Mahalanobis distance to the units of the training prefix; nearest neighbour: distance to the 5th nearest of them; mean or max over the units that cover a timestamp. ECG: SVDB, MITDB and LTDB. The row "50 timestamps, nearest neighbour, max" is PyOD's `TimeSeriesOD` + `KNN` computed again (mean absolute difference per series 0.0004, largest 0.029).

| score without a network | ECG (49) | other (151) | all (200) |
|---|---|---|---|
| 10 timestamps, Gaussian, mean | 0.154 | 0.438 | 0.368 |
| 10 timestamps, Gaussian, max | 0.165 | 0.446 | 0.377 |
| 10 timestamps, nearest neighbour, mean | 0.230 | 0.403 | 0.361 |
| 10 timestamps, nearest neighbour, max | 0.247 | 0.409 | 0.369 |
| 50 timestamps, Gaussian, mean | 0.324 | 0.478 | 0.440 |
| 50 timestamps, Gaussian, max | 0.377 | 0.476 | 0.452 |
| 50 timestamps, nearest neighbour, mean | 0.410 | 0.433 | 0.428 |
| 50 timestamps, nearest neighbour, max | 0.497 | 0.438 | 0.452 |
| 100 timestamps, Gaussian, mean | 0.444 | 0.472 | 0.465 |
| 100 timestamps, Gaussian, max | 0.486 | 0.448 | 0.458 |
| 100 timestamps, nearest neighbour, mean | 0.556 | 0.426 | 0.457 |
| 100 timestamps, nearest neighbour, max | 0.588 | 0.420 | 0.461 |
| JEPA default, `pred` (Section 7.9) | 0.156 | 0.416 | 0.352 |
| JEPA default, `embed` | 0.165 | 0.416 | 0.355 |
| control "raw patches" of Section 7.9 | 0.151 | 0.412 | 0.348 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) | 0.497 | 0.438 | 0.452 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.444 | 0.439 | 0.440 |

#### Without a network, univariate series (870): mean VUS-PR by kind of series. Unit: all sub-sequences of that many timestamps of the standardised series; Gaussian: Mahalanobis distance to the units of the training prefix; nearest neighbour: distance to the 5th nearest of them; mean or max over the units that cover a timestamp. ECG: SVDB, MITDB and LTDB. The row "50 timestamps, nearest neighbour, max" is PyOD's `TimeSeriesOD` + `KNN` computed again (mean absolute difference per series 0.0001, largest 0.030).

| score without a network | ECG (37) | UCR (228) | YAHOO (259) | other (346) | all (870) |
|---|---|---|---|---|---|
| 10 timestamps, Gaussian, mean | 0.129 | 0.125 | 0.806 | 0.575 | 0.507 |
| 10 timestamps, Gaussian, max | 0.133 | 0.163 | 0.678 | 0.593 | 0.486 |
| 10 timestamps, nearest neighbour, mean | 0.274 | 0.133 | 0.397 | 0.569 | 0.391 |
| 10 timestamps, nearest neighbour, max | 0.288 | 0.185 | 0.351 | 0.606 | 0.406 |
| 50 timestamps, Gaussian, mean | 0.187 | 0.246 | 0.594 | 0.605 | 0.490 |
| 50 timestamps, Gaussian, max | 0.224 | 0.286 | 0.365 | 0.558 | 0.415 |
| 50 timestamps, nearest neighbour, mean | 0.491 | 0.337 | 0.212 | 0.604 | 0.412 |
| 50 timestamps, nearest neighbour, max | 0.554 | 0.414 | 0.158 | 0.566 | 0.405 |
| 100 timestamps, Gaussian, mean | 0.295 | 0.300 | 0.502 | 0.580 | 0.471 |
| 100 timestamps, Gaussian, max | 0.354 | 0.315 | 0.242 | 0.497 | 0.367 |
| 100 timestamps, nearest neighbour, mean | 0.639 | 0.389 | 0.172 | 0.574 | 0.409 |
| 100 timestamps, nearest neighbour, max | 0.635 | 0.402 | 0.115 | 0.511 | 0.370 |
| JEPA default, `pred` (Section 7.9) | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| JEPA default, `embed` | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| control "raw patches" of Section 7.9 | 0.128 | 0.125 | 0.812 | 0.574 | 0.508 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) | 0.554 | 0.414 | 0.158 | 0.566 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.493 | 0.283 | 0.298 | 0.564 | 0.408 |

#### Without a network, multivariate series, by the period TSB-AD estimates for a series (the window of its VUS measures; 125 is also its value when it finds no period): mean VUS-PR for three unit lengths

| estimated period | series | 10, Gaussian, mean | 10, nearest neighbour, max | 50, Gaussian, mean | 50, nearest neighbour, max | 100, Gaussian, mean | 100, nearest neighbour, max | kinds |
|---|---|---|---|---|---|---|---|---|
| up to 15 | 37 | 0.504 | 0.546 | 0.558 | 0.587 | 0.569 | 0.553 | ECG 4, other 33 |
| 16 to 60 | 27 | 0.597 | 0.586 | 0.585 | 0.570 | 0.575 | 0.562 | ECG 1, other 26 |
| 61 to 130 | 115 | 0.261 | 0.253 | 0.349 | 0.363 | 0.374 | 0.377 | ECG 35, other 80 |
| over 130 | 21 | 0.420 | 0.413 | 0.544 | 0.552 | 0.640 | 0.629 | ECG 9, other 12 |

#### Without a network, univariate series, by the period TSB-AD estimates for a series (the window of its VUS measures; 125 is also its value when it finds no period): mean VUS-PR for three unit lengths

| estimated period | series | 10, Gaussian, mean | 10, nearest neighbour, max | 50, Gaussian, mean | 50, nearest neighbour, max | 100, Gaussian, mean | 100, nearest neighbour, max | kinds |
|---|---|---|---|---|---|---|---|---|
| up to 15 | 146 | 0.570 | 0.549 | 0.524 | 0.452 | 0.502 | 0.408 | UCR 5, YAHOO 16, other 125 |
| 16 to 60 | 312 | 0.563 | 0.363 | 0.429 | 0.297 | 0.355 | 0.232 | UCR 61, YAHOO 164, other 87 |
| 61 to 130 | 246 | 0.467 | 0.420 | 0.561 | 0.470 | 0.584 | 0.444 | ECG 28, UCR 69, YAHOO 39, other 110 |
| over 130 | 166 | 0.403 | 0.343 | 0.468 | 0.468 | 0.494 | 0.486 | ECG 9, UCR 93, YAHOO 40, other 24 |

#### Inside the detector, a sample of 109 multivariate series (every ECG series, 60 drawn of each other kind): mean VUS-PR. One token: the scores of the class, one patch at a time. Whole window: the embeddings of the tokens of a window, concatenated, against those of the windows of the training prefix. Last column: the kinds weighted by their number of series in the whole set, an estimate from the sample. The `pred` score of this run differs from the stored one of Section 7.9 by at most 0.0000.

| score | ECG (49) | other (60) | weighted to all 200 |
|---|---|---|---|
| default network, trained: `pred` (one token) | 0.156 | 0.409 | 0.347 |
| default network, trained: `embed` (one token, Gaussian) | 0.165 | 0.409 | 0.349 |
| default network, trained: one token, nearest neighbour, mean | 0.257 | 0.407 | 0.370 |
| default network, trained: whole window, Gaussian, mean | 0.508 | 0.479 | 0.486 |
| default network, trained: whole window, Gaussian, max | 0.537 | 0.460 | 0.479 |
| default network, trained: whole window, nearest neighbour, mean | 0.553 | 0.475 | 0.494 |
| default network, trained: whole window, nearest neighbour, max | 0.592 | 0.451 | 0.485 |
| default network, untrained: `pred` (one token) | 0.142 | 0.406 | 0.341 |
| default network, untrained: `embed` (one token, Gaussian) | 0.167 | 0.407 | 0.349 |
| default network, untrained: one token, nearest neighbour, mean | 0.209 | 0.405 | 0.357 |
| default network, untrained: whole window, Gaussian, mean | 0.471 | 0.480 | 0.478 |
| default network, untrained: whole window, Gaussian, max | 0.495 | 0.464 | 0.472 |
| default network, untrained: whole window, nearest neighbour, mean | 0.558 | 0.473 | 0.494 |
| default network, untrained: whole window, nearest neighbour, max | 0.600 | 0.448 | 0.485 |
| `window_size=100, patch_len=50`, trained: `pred` (one token) | 0.358 | 0.479 | 0.449 |
| `window_size=100, patch_len=50`, trained: `embed` (one token, Gaussian) | 0.398 | 0.481 | 0.460 |
| `window_size=100, patch_len=50`, trained: one token, nearest neighbour, mean | 0.372 | 0.476 | 0.450 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, mean | 0.524 | 0.480 | 0.491 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, max | 0.545 | 0.454 | 0.476 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, mean | 0.570 | 0.475 | 0.498 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, max | 0.600 | 0.444 | 0.482 |
| raw series, 100 timestamps, Gaussian, mean (same series) | 0.444 | 0.473 | 0.466 |
| raw series, 100 timestamps, nearest neighbour, mean (same series) | 0.556 | 0.424 | 0.456 |
| raw series, 100 timestamps, nearest neighbour, max (same series) | 0.588 | 0.429 | 0.468 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) (same series) | 0.497 | 0.430 | 0.447 |
| PyOD `TimeSeriesOD` + `AutoEncoder` (same series) | 0.444 | 0.462 | 0.458 |

#### Inside the detector, a sample of 217 univariate series (every ECG series, 60 drawn of each other kind): mean VUS-PR. One token: the scores of the class, one patch at a time. Whole window: the embeddings of the tokens of a window, concatenated, against those of the windows of the training prefix. Last column: the kinds weighted by their number of series in the whole set, an estimate from the sample. The `pred` score of this run differs from the stored one of Section 7.9 by at most 0.0000.

| score | ECG (37) | UCR (60) | YAHOO (60) | other (60) | weighted to all 870 |
|---|---|---|---|---|---|
| default network, trained: `pred` (one token) | 0.168 | 0.035 | 0.288 | 0.431 | 0.274 |
| default network, trained: `embed` (one token, Gaussian) | 0.150 | 0.101 | 0.651 | 0.544 | 0.443 |
| default network, trained: one token, nearest neighbour, mean | 0.366 | 0.263 | 0.401 | 0.498 | 0.402 |
| default network, trained: whole window, Gaussian, mean | 0.579 | 0.489 | 0.315 | 0.506 | 0.448 |
| default network, trained: whole window, Gaussian, max | 0.558 | 0.455 | 0.224 | 0.429 | 0.380 |
| default network, trained: whole window, nearest neighbour, mean | 0.629 | 0.505 | 0.198 | 0.473 | 0.406 |
| default network, trained: whole window, nearest neighbour, max | 0.613 | 0.470 | 0.140 | 0.412 | 0.355 |
| default network, untrained: `pred` (one token) | 0.158 | 0.025 | 0.272 | 0.352 | 0.234 |
| default network, untrained: `embed` (one token, Gaussian) | 0.151 | 0.101 | 0.651 | 0.548 | 0.445 |
| default network, untrained: one token, nearest neighbour, mean | 0.276 | 0.157 | 0.400 | 0.488 | 0.366 |
| default network, untrained: whole window, Gaussian, mean | 0.486 | 0.436 | 0.318 | 0.466 | 0.415 |
| default network, untrained: whole window, Gaussian, max | 0.478 | 0.427 | 0.218 | 0.411 | 0.361 |
| default network, untrained: whole window, nearest neighbour, mean | 0.640 | 0.505 | 0.196 | 0.488 | 0.412 |
| default network, untrained: whole window, nearest neighbour, max | 0.635 | 0.535 | 0.139 | 0.428 | 0.379 |
| `window_size=100, patch_len=50`, trained: `pred` (one token) | 0.366 | 0.109 | 0.173 | 0.434 | 0.268 |
| `window_size=100, patch_len=50`, trained: `embed` (one token, Gaussian) | 0.421 | 0.373 | 0.430 | 0.533 | 0.456 |
| `window_size=100, patch_len=50`, trained: one token, nearest neighbour, mean | 0.422 | 0.204 | 0.169 | 0.510 | 0.324 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, mean | 0.590 | 0.504 | 0.318 | 0.521 | 0.459 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, max | 0.573 | 0.481 | 0.207 | 0.443 | 0.388 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, mean | 0.639 | 0.535 | 0.212 | 0.497 | 0.428 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, max | 0.625 | 0.520 | 0.143 | 0.432 | 0.377 |
| raw series, 100 timestamps, Gaussian, mean (same series) | 0.295 | 0.322 | 0.536 | 0.511 | 0.460 |
| raw series, 100 timestamps, nearest neighbour, mean (same series) | 0.639 | 0.505 | 0.212 | 0.498 | 0.421 |
| raw series, 100 timestamps, nearest neighbour, max (same series) | 0.635 | 0.514 | 0.135 | 0.424 | 0.370 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) (same series) | 0.554 | 0.498 | 0.176 | 0.499 | 0.405 |
| PyOD `TimeSeriesOD` + `AutoEncoder` (same series) | 0.493 | 0.355 | 0.311 | 0.514 | 0.411 |
