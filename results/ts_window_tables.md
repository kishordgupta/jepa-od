Coverage: 5 seeds; series per group: synthetic 15, SKAB 16, NAB 7; every run has every series.

#### Mean point-wise ROC-AUC, trained / untrained, 5 seeds (the default detector is the first row; the references have no untrained run)

| detector | score | synthetic (15) | SKAB (16) | NAB (7) |
|---|---|---|---|---|
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `pred` | 0.941 / 0.798 | 0.825 / 0.831 | 0.628 / 0.671 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `embed` | 0.928 / 0.932 | 0.825 / 0.828 | 0.627 / 0.619 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `combined` | 0.936 / 0.877 | 0.825 / 0.829 | 0.629 / 0.658 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `window` | 0.823 / 0.812 | 0.874 / 0.858 | 0.614 / 0.618 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `multiscale` | 0.913 / 0.910 | 0.850 / 0.847 | 0.685 / 0.678 |
| `TSJEPAOD`, two tokens a window | `pred` | 0.860 / 0.755 | 0.819 / 0.841 | 0.682 / 0.728 |
| `TSJEPAOD`, two tokens a window | `embed` | 0.872 / 0.873 | 0.809 / 0.811 | 0.666 / 0.660 |
| `TSJEPAOD`, two tokens a window | `combined` | 0.870 / 0.864 | 0.810 / 0.816 | 0.681 / 0.712 |
| `TSJEPAOD`, two tokens a window | `window` | 0.825 / 0.827 | 0.854 / 0.841 | 0.663 / 0.667 |
| `TSJEPAOD`, two tokens a window | `multiscale` | 0.857 / 0.859 | 0.824 / 0.821 | 0.675 / 0.672 |
| no network: Gaussian on raw patches (5 or 10 timestamps) |  | 0.956 | 0.862 | 0.617 |
| no network: Gaussian on raw half windows (30 or 50) |  | 0.875 | 0.820 | 0.647 |
| no network: Gaussian on raw windows (60 or 100) |  | 0.827 | 0.738 | 0.687 |
| PyOD `TimeSeriesOD` + `KNN` |  | 0.767 | 0.994 | 0.741 |
| PyOD `TimeSeriesOD` + `AutoEncoder` |  | 0.771 | 0.652 | 0.776 |

#### Mean point-wise average precision, trained / untrained, 5 seeds (the default detector is the first row; the references have no untrained run)

| detector | score | synthetic (15) | SKAB (16) | NAB (7) |
|---|---|---|---|---|
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `pred` | 0.560 / 0.345 | 0.626 / 0.637 | 0.283 / 0.322 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `embed` | 0.540 / 0.547 | 0.618 / 0.643 | 0.281 / 0.250 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `combined` | 0.551 / 0.474 | 0.621 / 0.642 | 0.284 / 0.309 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `window` | 0.254 / 0.242 | 0.781 / 0.754 | 0.355 / 0.328 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `multiscale` | 0.446 / 0.437 | 0.701 / 0.712 | 0.373 / 0.336 |
| `TSJEPAOD`, two tokens a window | `pred` | 0.328 / 0.274 | 0.621 / 0.680 | 0.380 / 0.438 |
| `TSJEPAOD`, two tokens a window | `embed` | 0.333 / 0.334 | 0.610 / 0.609 | 0.332 / 0.323 |
| `TSJEPAOD`, two tokens a window | `combined` | 0.333 / 0.335 | 0.603 / 0.617 | 0.365 / 0.401 |
| `TSJEPAOD`, two tokens a window | `window` | 0.266 / 0.273 | 0.752 / 0.729 | 0.400 / 0.394 |
| `TSJEPAOD`, two tokens a window | `multiscale` | 0.311 / 0.312 | 0.656 / 0.659 | 0.368 / 0.360 |
| no network: Gaussian on raw patches (5 or 10 timestamps) |  | 0.580 | 0.773 | 0.222 |
| no network: Gaussian on raw half windows (30 or 50) |  | 0.342 | 0.686 | 0.316 |
| no network: Gaussian on raw windows (60 or 100) |  | 0.271 | 0.579 | 0.373 |
| PyOD `TimeSeriesOD` + `KNN` |  | 0.134 | 0.991 | 0.442 |
| PyOD `TimeSeriesOD` + `AutoEncoder` |  | 0.135 | 0.526 | 0.492 |

#### Synthetic series by kind of anomaly: mean ROC-AUC of the trained detector, five series of each kind (not in the tests)

| score | 1ch-point | 1ch-subsequence | 3ch-both |
|---|---|---|---|
| `pred` | 0.954 | 0.977 | 0.892 |
| `embed` | 0.952 | 0.968 | 0.864 |
| `combined` | 0.953 | 0.974 | 0.881 |
| `window` | 0.742 | 0.900 | 0.828 |
| `multiscale` | 0.909 | 0.965 | 0.866 |
| `embed`, two tokens a window | 0.795 | 0.962 | 0.859 |
| no network: Gaussian on raw patches (5 or 10 timestamps) | 0.955 | 0.971 | 0.942 |
| no network: Gaussian on raw half windows (30 or 50) | 0.801 | 0.966 | 0.858 |
| no network: Gaussian on raw windows (60 or 100) | 0.743 | 0.925 | 0.812 |
| PyOD `TimeSeriesOD` + `KNN` | 0.712 | 0.840 | 0.747 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.714 | 0.838 | 0.761 |

#### The 26 tests of the plan: ROC-AUC, paired by series (two-sided Wilcoxon signed-rank, Holm over the 26; CI: bootstrap over series)

|  | family | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading | expected | held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | `window` | the default score `pred` | synthetic | 15 | 0.823 / 0.941 | -0.118 [-0.155, -0.085] | 0 / 15 | <0.001 | 0.001 | behind | A lower | yes |
| 2 | a | `multiscale` | the default score `pred` | synthetic | 15 | 0.913 / 0.941 | -0.028 [-0.039, -0.017] | 3 / 12 | 0.001 | 0.010 | behind | A lower | yes |
| 3 | a | `embed`, two tokens a window | the default score `pred` | synthetic | 15 | 0.872 / 0.941 | -0.069 [-0.105, -0.037] | 2 / 13 | <0.001 | 0.009 | behind | A lower | yes |
| 4 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.823 / 0.767 | +0.057 [+0.037, +0.082] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 5 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.913 / 0.767 | +0.147 [+0.121, +0.173] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 6 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.872 / 0.767 | +0.105 [+0.084, +0.128] | 15 / 0 | <0.001 | 0.001 | ahead | not known |  |
| 7 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.823 / 0.771 | +0.052 [+0.035, +0.074] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 8 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.913 / 0.771 | +0.143 [+0.115, +0.169] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 9 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.872 / 0.771 | +0.101 [+0.083, +0.121] | 15 / 0 | <0.001 | 0.001 | ahead | not known |  |
| 10 | d | `window` | the same score, untrained | synthetic | 15 | 0.823 / 0.812 | +0.011 [+0.005, +0.017] | 13 / 2 | 0.005 | 0.038 | training helps | not known |  |
| 11 | d | `multiscale` | the same score, untrained | synthetic | 15 | 0.913 / 0.910 | +0.004 [-0.000, +0.008] | 11 / 4 | 0.083 | 0.416 | not separated | not known |  |
| 12 | d | `embed`, two tokens a window | the same score, untrained | synthetic | 15 | 0.872 / 0.873 | -0.001 [-0.002, +0.000] | 5 / 10 | 0.277 | 0.846 | not separated | not known |  |
| 13 | e | `window` | the Gaussian on raw windows, no network | synthetic | 15 | 0.823 / 0.827 | -0.004 [-0.013, +0.006] | 7 / 8 | 0.561 | 0.846 | not separated | not separated | yes |
| 14 | a | `window` | the default score `pred` | SKAB | 16 | 0.874 / 0.825 | +0.049 [+0.037, +0.060] | 16 / 0 | <0.001 | <0.001 | ahead | A higher | yes |
| 15 | a | `multiscale` | the default score `pred` | SKAB | 16 | 0.850 / 0.825 | +0.026 [+0.014, +0.037] | 14 / 2 | 0.002 | 0.017 | ahead | not known |  |
| 16 | a | `embed`, two tokens a window | the default score `pred` | SKAB | 16 | 0.809 / 0.825 | -0.016 [-0.028, -0.006] | 5 / 11 | 0.016 | 0.093 | not separated | not known |  |
| 17 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.874 / 0.994 | -0.120 [-0.170, -0.074] | 1 / 15 | <0.001 | 0.001 | behind | A lower | yes |
| 18 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.850 / 0.994 | -0.144 [-0.195, -0.096] | 0 / 16 | <0.001 | <0.001 | behind | A lower | yes |
| 19 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.809 / 0.994 | -0.185 [-0.237, -0.136] | 0 / 16 | <0.001 | <0.001 | behind | A lower | yes |
| 20 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.874 / 0.652 | +0.222 [+0.136, +0.318] | 15 / 1 | <0.001 | 0.001 | ahead | A higher | yes |
| 21 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.850 / 0.652 | +0.199 [+0.112, +0.295] | 14 / 2 | <0.001 | 0.003 | ahead | A higher | yes |
| 22 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.809 / 0.652 | +0.157 [+0.075, +0.251] | 13 / 3 | 0.001 | 0.010 | ahead | A higher | yes |
| 23 | d | `window` | the same score, untrained | SKAB | 16 | 0.874 / 0.858 | +0.016 [+0.010, +0.022] | 15 / 1 | <0.001 | 0.003 | training helps | not known |  |
| 24 | d | `multiscale` | the same score, untrained | SKAB | 16 | 0.850 / 0.847 | +0.004 [-0.002, +0.009] | 10 / 6 | 0.211 | 0.846 | not separated | not known |  |
| 25 | d | `embed`, two tokens a window | the same score, untrained | SKAB | 16 | 0.809 / 0.811 | -0.002 [-0.004, +0.000] | 6 / 10 | 0.252 | 0.846 | not separated | not known |  |
| 26 | e | `window` | the Gaussian on raw windows, no network | SKAB | 16 | 0.874 / 0.738 | +0.136 [+0.079, +0.197] | 15 / 1 | <0.001 | 0.001 | ahead | not separated | no |

#### The same comparisons on the seven NAB series (no test: with seven series the smallest possible two-sided p is 0.016, which no correction over several comparisons lets through)

|  | family | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p (uncorrected) | expected | held |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | `window` | the default score `pred` | NAB | 7 | 0.614 / 0.628 | -0.015 [-0.208, +0.207] | 2 / 5 | 0.938 | A higher | no |
| 2 | a | `multiscale` | the default score `pred` | NAB | 7 | 0.685 / 0.628 | +0.056 [-0.083, +0.220] | 2 / 5 | 0.938 | A higher | yes |
| 3 | a | `embed`, two tokens a window | the default score `pred` | NAB | 7 | 0.666 / 0.628 | +0.038 [-0.068, +0.155] | 3 / 4 | 0.812 | A higher | yes |
| 4 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.614 / 0.741 | -0.128 [-0.258, -0.025] | 1 / 6 | 0.047 | not known |  |
| 5 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.685 / 0.741 | -0.057 [-0.141, +0.008] | 1 / 6 | 0.156 | not known |  |
| 6 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.666 / 0.741 | -0.075 [-0.150, -0.002] | 2 / 5 | 0.156 | not known |  |
| 7 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.614 / 0.776 | -0.162 [-0.358, -0.002] | 2 / 5 | 0.156 | A lower | yes |
| 8 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.685 / 0.776 | -0.091 [-0.226, +0.012] | 2 / 5 | 0.469 | A lower | yes |
| 9 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.666 / 0.776 | -0.110 [-0.221, -0.007] | 3 / 4 | 0.219 | A lower | yes |
| 10 | d | `window` | the same score, untrained | NAB | 7 | 0.614 / 0.618 | -0.004 [-0.021, +0.011] | 4 / 3 | 0.938 | not known |  |
| 11 | d | `multiscale` | the same score, untrained | NAB | 7 | 0.685 / 0.678 | +0.006 [-0.005, +0.017] | 4 / 3 | 0.469 | not known |  |
| 12 | d | `embed`, two tokens a window | the same score, untrained | NAB | 7 | 0.666 / 0.660 | +0.006 [-0.007, +0.025] | 5 / 2 | 0.375 | not known |  |
| 13 | e | `window` | the Gaussian on raw windows, no network | NAB | 7 | 0.614 / 0.687 | -0.074 [-0.233, +0.085] | 1 / 6 | 0.219 | not known |  |

Expectations written in the plan: 22; held: 20; not held: `window` against the Gaussian on raw windows, no network on SKAB (expected: not separated); `window` against the default score `pred` on NAB (expected: A higher).

#### The reading fixed in the plan: does this run speak for making a candidate the default score?

| candidate | synthetic: against `pred` | SKAB: against `pred` | NAB: mean difference | for the default |
|---|---|---|---|---|
| `window` | -0.118, behind | +0.049, ahead | -0.015 | speaks against |
| `multiscale` | -0.028, behind | +0.026, ahead | +0.056 | speaks against |

#### `multiscale` against its two parts, trained (not in the tests)

| group | against | series | ROC-AUC `multiscale` / other | difference [95 % CI] | better / worse |
|---|---|---|---|---|---|
| synthetic | `window` | 15 | 0.913 / 0.823 | +0.090 [+0.063, +0.120] | 15 / 0 |
| synthetic | `embed` | 15 | 0.913 / 0.928 | -0.015 [-0.030, +0.001] | 6 / 9 |
| SKAB | `window` | 16 | 0.850 / 0.874 | -0.023 [-0.030, -0.016] | 0 / 16 |
| SKAB | `embed` | 16 | 0.850 / 0.825 | +0.025 [+0.013, +0.038] | 13 / 3 |
| NAB | `window` | 7 | 0.685 / 0.614 | +0.071 [+0.006, +0.141] | 5 / 2 |
| NAB | `embed` | 7 | 0.685 / 0.627 | +0.057 [-0.107, +0.244] | 3 / 4 |

#### Checks (a pair is one series and one seed)

| check | pairs | largest difference in ROC-AUC | in AP |
|---|---|---|---|
| `pred` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `embed` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `combined` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `pred` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| `embed` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| `combined` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| PyOD `KNN` against the stored run of Section 7.2 | 29 | 0 | 0 |

#### Time per fit and per scored series, trained runs, two threads (the stored fits ran on another day, with other jobs beside them)

| group | fit, default detector, stored (s) | fit with the windows calibrated (s) | fit, two tokens (s) | scoring `pred` (s) | scoring `embed` (s) | scoring `window` (s) | scoring `multiscale` (s) |
|---|---|---|---|---|---|---|---|
| synthetic | 14.9 | 4.9 | 0.4 | 0.22 | 0.34 | 0.21 | 0.34 |
| SKAB | 50.8 | 12.6 | 1.0 | 0.13 | 0.21 | 0.13 | 0.21 |
| NAB | 19.5 | 7.4 | 0.9 | 1.36 | 1.96 | 1.33 | 1.98 |

#### Not in the plan: the candidates against `pred` in both measures (the ROC-AUC rows repeat the comparisons above; average precision was not tested)

| group | measure | A | A / `pred` | difference | better / worse | p (uncorrected) |
|---|---|---|---|---|---|---|
| synthetic | ROC-AUC | `window` | 0.823 / 0.941 | -0.118 | 0 / 15 | <0.001 |
| synthetic | ROC-AUC | `multiscale` | 0.913 / 0.941 | -0.028 | 3 / 12 | 0.001 |
| synthetic | ROC-AUC | `embed`, two tokens a window | 0.872 / 0.941 | -0.069 | 2 / 13 | <0.001 |
| synthetic | AP | `window` | 0.254 / 0.560 | -0.306 | 0 / 15 | <0.001 |
| synthetic | AP | `multiscale` | 0.446 / 0.560 | -0.115 | 1 / 14 | <0.001 |
| synthetic | AP | `embed`, two tokens a window | 0.333 / 0.560 | -0.228 | 1 / 14 | <0.001 |
| SKAB | ROC-AUC | `window` | 0.874 / 0.825 | +0.049 | 16 / 0 | <0.001 |
| SKAB | ROC-AUC | `multiscale` | 0.850 / 0.825 | +0.026 | 14 / 2 | 0.002 |
| SKAB | ROC-AUC | `embed`, two tokens a window | 0.809 / 0.825 | -0.016 | 5 / 11 | 0.016 |
| SKAB | AP | `window` | 0.781 / 0.626 | +0.155 | 16 / 0 | <0.001 |
| SKAB | AP | `multiscale` | 0.701 / 0.626 | +0.075 | 14 / 2 | <0.001 |
| SKAB | AP | `embed`, two tokens a window | 0.610 / 0.626 | -0.016 | 5 / 11 | 0.093 |
| NAB | ROC-AUC | `window` | 0.614 / 0.628 | -0.015 | 2 / 5 | 0.938 |
| NAB | ROC-AUC | `multiscale` | 0.685 / 0.628 | +0.056 | 2 / 5 | 0.938 |
| NAB | ROC-AUC | `embed`, two tokens a window | 0.666 / 0.628 | +0.038 | 3 / 4 | 0.812 |
| NAB | AP | `window` | 0.355 / 0.283 | +0.072 | 2 / 5 | 0.938 |
| NAB | AP | `multiscale` | 0.373 / 0.283 | +0.090 | 2 / 5 | 0.938 |
| NAB | AP | `embed`, two tokens a window | 0.332 / 0.283 | +0.049 | 3 / 4 | 1.000 |

#### Not in the plan: the Gaussian on raw patches (5 or 10 timestamps, no network) against the scores of the trained default network

| group | score of the trained network | measure | raw patches / network | difference | better / worse | p (uncorrected) |
|---|---|---|---|---|---|---|
| synthetic | `pred` | ROC-AUC | 0.956 / 0.941 | +0.015 | 11 / 4 | 0.048 |
| synthetic | `pred` | AP | 0.580 / 0.560 | +0.019 | 9 / 6 | 0.169 |
| synthetic | `embed` | ROC-AUC | 0.956 / 0.928 | +0.028 | 14 / 1 | <0.001 |
| synthetic | `embed` | AP | 0.580 / 0.540 | +0.040 | 12 / 3 | 0.003 |
| synthetic | `window` | ROC-AUC | 0.956 / 0.823 | +0.133 | 15 / 0 | <0.001 |
| synthetic | `window` | AP | 0.580 / 0.254 | +0.326 | 15 / 0 | <0.001 |
| synthetic | `multiscale` | ROC-AUC | 0.956 / 0.913 | +0.043 | 12 / 3 | <0.001 |
| synthetic | `multiscale` | AP | 0.580 / 0.446 | +0.134 | 15 / 0 | <0.001 |
| SKAB | `pred` | ROC-AUC | 0.862 / 0.825 | +0.037 | 16 / 0 | <0.001 |
| SKAB | `pred` | AP | 0.773 / 0.626 | +0.147 | 16 / 0 | <0.001 |
| SKAB | `embed` | ROC-AUC | 0.862 / 0.825 | +0.037 | 16 / 0 | <0.001 |
| SKAB | `embed` | AP | 0.773 / 0.618 | +0.155 | 16 / 0 | <0.001 |
| SKAB | `window` | ROC-AUC | 0.862 / 0.874 | -0.011 | 5 / 11 | 0.144 |
| SKAB | `window` | AP | 0.773 / 0.781 | -0.009 | 4 / 12 | 0.083 |
| SKAB | `multiscale` | ROC-AUC | 0.862 / 0.850 | +0.012 | 10 / 6 | 0.117 |
| SKAB | `multiscale` | AP | 0.773 / 0.701 | +0.071 | 14 / 2 | <0.001 |
| NAB | `pred` | ROC-AUC | 0.617 / 0.628 | -0.011 | 4 / 3 | 0.938 |
| NAB | `pred` | AP | 0.222 / 0.283 | -0.061 | 3 / 4 | 0.469 |
| NAB | `embed` | ROC-AUC | 0.617 / 0.627 | -0.010 | 4 / 3 | 0.938 |
| NAB | `embed` | AP | 0.222 / 0.281 | -0.059 | 3 / 4 | 0.219 |
| NAB | `window` | ROC-AUC | 0.617 / 0.614 | +0.004 | 4 / 3 | 0.938 |
| NAB | `window` | AP | 0.222 / 0.355 | -0.133 | 4 / 3 | 0.688 |
| NAB | `multiscale` | ROC-AUC | 0.617 / 0.685 | -0.067 | 4 / 3 | 0.812 |
| NAB | `multiscale` | AP | 0.222 / 0.373 | -0.151 | 4 / 3 | 0.578 |

#### NAB per series: ROC-AUC, mean of 5 seeds (trained)

| series | `pred` | `embed` | `window` | `multiscale` | `embed`, two tokens | raw patches | raw windows | PyOD `KNN` | PyOD `AutoEncoder` |
|---|---|---|---|---|---|---|---|---|---|
| ambient_temperature_system_failure | 0.507 | 0.559 | 0.200 | 0.391 | 0.506 | 0.669 | 0.620 | 0.672 | 0.849 |
| cpu_utilization_asg_misconfiguration | 0.941 | 0.903 | 0.849 | 0.930 | 0.934 | 0.817 | 0.890 | 0.854 | 0.885 |
| ec2_request_latency_system_failure | 0.560 | 0.563 | 0.988 | 0.974 | 0.875 | 0.568 | 0.989 | 0.982 | 0.983 |
| machine_temperature_system_failure | 0.684 | 0.795 | 0.401 | 0.619 | 0.541 | 0.785 | 0.707 | 0.653 | 0.833 |
| nyc_taxi | 0.566 | 0.478 | 0.943 | 0.906 | 0.750 | 0.358 | 0.615 | 0.982 | 0.879 |
| rogue_agent_key_hold | 0.539 | 0.484 | 0.336 | 0.393 | 0.415 | 0.490 | 0.369 | 0.437 | 0.402 |
| rogue_agent_key_updown | 0.602 | 0.610 | 0.577 | 0.579 | 0.642 | 0.632 | 0.620 | 0.609 | 0.600 |
| mean | 0.628 | 0.627 | 0.614 | 0.685 | 0.666 | 0.617 | 0.687 | 0.741 | 0.776 |
