# Leaderboard

All 51 [versions of `TSJEPAOD`](variants.md) on
[TSB-AD](https://github.com/TheDatumOrg/TSB-AD), the largest
benchmark of the [study](study.md): 200 multivariate and 870 univariate series. Every version was fitted on
the training prefix of each series at the defaults of the class, without tuning, and the whole series was
scored with `score='pred'`, the default up to version 0.11. The tables give the mean VUS-PR, the measure TSB-AD ranks by, with the
seeds 42, 0 and 1 and over the three, sorted by the mean of the three. The last column is the same network
with zero training epochs (mean of the three seeds): the control that shows what training adds.

Three things to keep in mind when reading a place:

- **A place is not a recommendation.** The differences between neighbouring rows are mostly not significant,
  and half of the leads over the default rest on particular source datasets. [](choosing.md) says which
  version and which score fit which data.
- **Detectors without a JEPA are above every row.** PyOD's sliding-window `KNN` and a Gaussian fitted to raw
  windows have higher means than the first row of both tables. The section after the tables has the numbers.
- **The status is not the place.** It says how firmly a version is kept ([](stability.md)): several
  experimental versions are above the stable default here and behind it on other data.

## Multivariate series

All 200 multivariate series of TSB-AD. The default version is in bold.

| place | `variant` | status | seed 42 | seed 0 | seed 1 | mean of the three seeds | zero epochs |
|---|---|---|---|---|---|---|---|
| 1 | `'straight'` | experimental | 0.429 | 0.424 | 0.425 | 0.426 | 0.364 |
| 2 | `'hepa'` | experimental | 0.421 | 0.414 | 0.415 | 0.417 | 0.396 |
| 3 | `'lindjepa'` | experimental | 0.401 | 0.396 | 0.403 | 0.400 | 0.361 |
| 4 | `'adajepa'` | experimental | 0.394 | 0.394 | 0.393 | 0.393 | 0.370 |
| 5 | `'sadl'` | experimental | 0.393 | 0.395 | 0.388 | 0.392 | 0.345 |
| 6 | `'atlas'` | experimental | 0.393 | 0.391 | 0.392 | 0.392 | 0.364 |
| 7 | `'intact-4od-jepa'` | experimental | 0.393 | 0.388 | 0.392 | 0.391 | 0.364 |
| 8 | `'migreg'` | experimental | 0.392 | 0.390 | 0.391 | 0.391 | 0.364 |
| 9 | `'lewm'` | stable | 0.392 | 0.389 | 0.391 | 0.391 | 0.364 |
| 10 | `'tdcare'` | experimental | 0.390 | 0.388 | 0.392 | 0.390 | 0.364 |
| 11 | `'midjepa'` | experimental | 0.391 | 0.387 | 0.390 | 0.389 | 0.389 |
| 12 | `'l2wm'` | experimental | 0.388 | 0.389 | 0.389 | 0.388 | 0.387 |
| 13 | `'motionjepa'` | experimental | 0.389 | 0.386 | 0.388 | 0.388 | 0.364 |
| 14 | `'logcosh'` | experimental | 0.388 | 0.383 | 0.383 | 0.385 | 0.364 |
| 15 | `'rewm'` | experimental | 0.385 | 0.383 | 0.385 | 0.384 | 0.364 |
| 16 | `'svreg'` | experimental | 0.385 | 0.380 | 0.384 | 0.383 | 0.353 |
| 17 | `'phasejepa'` | experimental | 0.382 | 0.383 | 0.383 | 0.383 | 0.380 |
| 18 | `'subjepa'` | experimental | 0.385 | 0.381 | 0.382 | 0.383 | 0.364 |
| 19 | `'apjepa'` | experimental | 0.371 | 0.371 | 0.371 | 0.371 | 0.365 |
| 20 | `'madjepa'` | experimental | 0.365 | 0.364 | 0.364 | 0.365 | 0.349 |
| 21 | `'vicreg'` | stable | 0.363 | 0.364 | 0.363 | 0.363 | 0.348 |
| 22 | `'scorejepa'` | experimental | 0.363 | 0.360 | 0.362 | 0.362 | 0.346 |
| 23 | `'ststjepa'` | experimental | 0.358 | 0.359 | 0.358 | 0.358 | 0.348 |
| 24 | `'lambdajepa'` | stable | 0.357 | 0.358 | 0.356 | 0.357 | 0.348 |
| 25 | `'lpjepa'` | stable | 0.356 | 0.357 | 0.356 | 0.356 | 0.348 |
| 26 | **`'lejepa'` (default)** | stable | **0.352** | **0.353** | **0.352** | **0.352** | **0.348** |
| 27 | `'pireg'` | experimental | 0.351 | 0.353 | 0.352 | 0.352 | 0.348 |
| 28 | `'glimpse'` | experimental | 0.350 | 0.357 | 0.349 | 0.352 | 0.172 |
| 29 | `'kerjepa'` | stable | 0.351 | 0.353 | 0.351 | 0.352 | 0.348 |
| 30 | `'lenepa'` | stable | 0.348 | 0.353 | 0.355 | 0.352 | 0.351 |
| 31 | `'harjepa'` | experimental | 0.347 | 0.349 | 0.348 | 0.348 | 0.348 |
| 32 | `'tsjepa'` | stable | 0.334 | 0.344 | 0.332 | 0.336 | 0.177 |
| 33 | `'tjepa'` | stable | 0.311 | 0.354 | 0.341 | 0.335 | 0.160 |
| 34 | `'ananke'` | experimental | 0.316 | 0.331 | 0.323 | 0.323 | 0.340 |
| 35 | `'cjepa'` | stable | 0.301 | 0.307 | 0.303 | 0.304 | 0.139 |
| 36 | `'variational'` | experimental | 0.305 | 0.295 | 0.311 | 0.304 | 0.145 |
| 37 | `'sjepa'` | stable | 0.302 | 0.301 | 0.306 | 0.303 | 0.139 |
| 38 | `'salt'` | stable | 0.310 | 0.302 | 0.289 | 0.300 | 0.130 |
| 39 | `'phijepa'` | experimental | 0.308 | 0.294 | 0.291 | 0.298 | 0.115 |
| 40 | `'hitsjepa'` | experimental | 0.289 | 0.304 | 0.296 | 0.297 | 0.136 |
| 41 | `'ijepa'` | stable | 0.295 | 0.297 | 0.295 | 0.296 | 0.139 |
| 42 | `'gmmjepa'` | experimental | 0.279 | 0.293 | 0.312 | 0.294 | 0.139 |
| 43 | `'vjepa'` | stable | 0.286 | 0.280 | 0.300 | 0.288 | 0.139 |
| 44 | `'rejepa'` | experimental | 0.286 | 0.274 | 0.286 | 0.282 | 0.147 |
| 45 | `'vjepa21'` | stable | 0.297 | 0.261 | 0.281 | 0.280 | 0.147 |
| 46 | `'strokejepa'` | experimental | 0.265 | 0.296 | 0.271 | 0.277 | 0.146 |
| 47 | `'njepa'` | experimental | 0.274 | 0.276 | 0.274 | 0.275 | 0.139 |
| 48 | `'decjepa'` | experimental | 0.267 | 0.271 | 0.285 | 0.274 | 0.136 |
| 49 | `'cfjepa'` | stable | 0.265 | 0.248 | 0.245 | 0.253 | 0.225 |
| 50 | `'dpc'` | experimental | 0.218 | 0.218 | 0.222 | 0.219 | 0.147 |
| 51 | `'scjepa'` | experimental | 0.128 | 0.130 | 0.133 | 0.130 | 0.118 |

## Univariate series

All 870 univariate series of TSB-AD.

| place | `variant` | status | seed 42 | seed 0 | seed 1 | mean of the three seeds | zero epochs |
|---|---|---|---|---|---|---|---|
| 1 | `'adajepa'` | experimental | 0.357 | 0.387 | 0.379 | 0.375 | 0.259 |
| 2 | `'apjepa'` | experimental | 0.373 | 0.381 | 0.369 | 0.375 | 0.359 |
| 3 | `'lindjepa'` | experimental | 0.338 | 0.355 | 0.351 | 0.348 | 0.306 |
| 4 | `'midjepa'` | experimental | 0.335 | 0.359 | 0.346 | 0.347 | 0.296 |
| 5 | `'svreg'` | experimental | 0.330 | 0.349 | 0.350 | 0.343 | 0.338 |
| 6 | `'lenepa'` | stable | 0.348 | 0.341 | 0.336 | 0.341 | 0.283 |
| 7 | `'ananke'` | experimental | 0.353 | 0.359 | 0.287 | 0.333 | 0.331 |
| 8 | `'sadl'` | experimental | 0.303 | 0.351 | 0.316 | 0.323 | 0.180 |
| 9 | `'vicreg'` | stable | 0.322 | 0.321 | 0.324 | 0.322 | 0.237 |
| 10 | `'intact-4od-jepa'` | experimental | 0.314 | 0.331 | 0.314 | 0.320 | 0.231 |
| 11 | `'l2wm'` | experimental | 0.310 | 0.323 | 0.315 | 0.316 | 0.346 |
| 12 | `'straight'` | experimental | 0.308 | 0.329 | 0.303 | 0.313 | 0.231 |
| 13 | `'scorejepa'` | experimental | 0.309 | 0.313 | 0.302 | 0.308 | 0.243 |
| 14 | `'lewm'` | stable | 0.296 | 0.319 | 0.295 | 0.304 | 0.231 |
| 15 | `'migreg'` | experimental | 0.295 | 0.319 | 0.296 | 0.304 | 0.231 |
| 16 | `'atlas'` | experimental | 0.294 | 0.317 | 0.291 | 0.301 | 0.231 |
| 17 | `'subjepa'` | experimental | 0.292 | 0.320 | 0.289 | 0.300 | 0.231 |
| 18 | `'madjepa'` | experimental | 0.296 | 0.303 | 0.296 | 0.298 | 0.241 |
| 19 | `'motionjepa'` | experimental | 0.287 | 0.314 | 0.292 | 0.297 | 0.231 |
| 20 | `'lambdajepa'` | stable | 0.295 | 0.298 | 0.297 | 0.297 | 0.237 |
| 21 | `'logcosh'` | experimental | 0.288 | 0.313 | 0.290 | 0.297 | 0.231 |
| 22 | `'rewm'` | experimental | 0.287 | 0.308 | 0.287 | 0.294 | 0.231 |
| 23 | `'strokejepa'` | experimental | 0.287 | 0.301 | 0.270 | 0.286 | 0.109 |
| 24 | `'tdcare'` | experimental | 0.274 | 0.303 | 0.279 | 0.285 | 0.231 |
| 25 | `'glimpse'` | experimental | 0.287 | 0.268 | 0.281 | 0.279 | 0.077 |
| 26 | `'dpc'` | experimental | 0.304 | 0.250 | 0.264 | 0.273 | 0.102 |
| 27 | `'kerjepa'` | stable | 0.267 | 0.268 | 0.269 | 0.268 | 0.237 |
| 28 | `'lpjepa'` | stable | 0.262 | 0.271 | 0.268 | 0.267 | 0.237 |
| 29 | `'ststjepa'` | experimental | 0.268 | 0.268 | 0.263 | 0.266 | 0.237 |
| 30 | **`'lejepa'` (default)** | stable | **0.267** | **0.266** | **0.266** | **0.266** | **0.237** |
| 31 | `'hepa'` | experimental | 0.260 | 0.266 | 0.255 | 0.260 | 0.218 |
| 32 | `'cfjepa'` | stable | 0.241 | 0.252 | 0.274 | 0.256 | 0.152 |
| 33 | `'tjepa'` | stable | 0.254 | 0.261 | 0.236 | 0.250 | 0.092 |
| 34 | `'pireg'` | experimental | 0.249 | 0.249 | 0.251 | 0.250 | 0.237 |
| 35 | `'tsjepa'` | stable | 0.254 | 0.250 | 0.236 | 0.246 | 0.080 |
| 36 | `'hitsjepa'` | experimental | 0.240 | 0.249 | 0.236 | 0.242 | 0.104 |
| 37 | `'variational'` | experimental | 0.249 | 0.243 | 0.231 | 0.241 | 0.078 |
| 38 | `'harjepa'` | experimental | 0.238 | 0.238 | 0.240 | 0.239 | 0.237 |
| 39 | `'phijepa'` | experimental | 0.228 | 0.234 | 0.251 | 0.238 | 0.079 |
| 40 | `'phasejepa'` | experimental | 0.231 | 0.234 | 0.232 | 0.232 | 0.231 |
| 41 | `'salt'` | stable | 0.233 | 0.224 | 0.225 | 0.228 | 0.071 |
| 42 | `'gmmjepa'` | experimental | 0.220 | 0.231 | 0.228 | 0.227 | 0.089 |
| 43 | `'cjepa'` | stable | 0.224 | 0.231 | 0.225 | 0.226 | 0.089 |
| 44 | `'ijepa'` | stable | 0.222 | 0.229 | 0.224 | 0.225 | 0.089 |
| 45 | `'sjepa'` | stable | 0.219 | 0.229 | 0.220 | 0.223 | 0.092 |
| 46 | `'decjepa'` | experimental | 0.212 | 0.223 | 0.224 | 0.219 | 0.104 |
| 47 | `'vjepa'` | stable | 0.212 | 0.216 | 0.215 | 0.215 | 0.089 |
| 48 | `'vjepa21'` | stable | 0.208 | 0.214 | 0.218 | 0.213 | 0.092 |
| 49 | `'njepa'` | experimental | 0.206 | 0.210 | 0.207 | 0.208 | 0.089 |
| 50 | `'rejepa'` | experimental | 0.168 | 0.168 | 0.196 | 0.177 | 0.092 |
| 51 | `'scjepa'` | experimental | 0.140 | 0.111 | 0.277 | 0.176 | 0.112 |

## What the versions are up against

Mean VUS-PR on the same series under the same protocol, one seed (42). With the score `pred` no version
reaches any of the first five rows on either set, and the last row is above every version on the univariate
series.

| detector | multivariate (200) | univariate (870) |
|---|---|---|
| a Gaussian fitted to raw windows, no network | 0.465 | 0.471 |
| `TSJEPAOD(score='window')`, default version | 0.472 | 0.459 |
| `TSJEPAOD(score='multiscale')`, default version | 0.461 | 0.478 |
| PyOD's `TimeSeriesOD` with `KNN` | 0.452 | 0.404 |
| PyOD's `TimeSeriesOD` with `AutoEncoder` | 0.440 | 0.408 |
| a Gaussian fitted to raw patches, no network | 0.348 | 0.508 |

## Notes on single rows

- `'straight'` leads the multivariate table through one source dataset, the 25 GHL series, and `'hepa'`
  through the ECG sets and SMAP.
- `'adajepa'` leads the univariate table through one source dataset, YAHOO. It keeps learning from a series
  while it scores it, so with zero epochs it still learns, and its scoring took 19 times as long as that of
  `'straight'`, whose fitted weights it has.
- `'apjepa'` is level with it over the three seeds (0.0001 apart) and first with seed 42. Its lead comes from
  two source datasets, YAHOO and WSD, and most of it is in the zero-epoch column: the score reads the change
  of an embedding from one patch to the next, with coefficients that are fitted in closed form.
- `'ananke'` is third on the univariate series with seed 42 and seventh over the three seeds, because with
  seed 1 it has 0.287. Its lead comes from the same two source datasets, YAHOO and WSD, and most of it is
  in the zero-epoch column. On the multivariate series it is behind `'lewm'`.
- `'l2wm'` has a higher mean with zero epochs than trained on the univariate series. Its untrained predictor
  returns the present state, so the score is the change of an embedding over one to five patches, and ten
  epochs are few for its predictor.
- `'migreg'` and `'atlas'` cannot be told from `'lewm'` on either set, and `'rewm'` is slightly behind it.
  `'atlas'` was also run without its relational term, `variant_params={'relational_weight': 0}`; that run
  is not in these tables and changes nothing.
- `'pireg'` is next to the default on the multivariate series and four places behind it on the univariate
  ones, where the difference holds when the source datasets are resampled.
- `'phasejepa'` has nearly the same mean trained and with zero epochs: ten epochs did not change what its
  score finds. It has a second `pred` score, `variant_params={'pred_score': 'paper'}`, the anomaly score of
  its paper, which is not in these tables and changes little.
- The univariate leads of `'lindjepa'`, `'midjepa'`, `'svreg'` and `'lenepa'` do not hold when the source
  datasets are resampled.
- `'intact-4od-jepa'` has a second `pred` score, `variant_params={'pred_score': 'action'}`, which is not in
  these tables. Its univariate mean is higher than every row (0.388 with seed 42), through a few source
  datasets, and it is behind on multivariate series.
- `'subjepa'`, `'straight'`, `'motionjepa'`, `'logcosh'`, `'tdcare'`, `'intact-4od-jepa'`, `'rewm'`,
  `'migreg'` and `'atlas'` start from the network of `'lewm'` and share its zero-epoch column, and `'pireg'`
  starts from that of the default.
- The seed matters more on the univariate series: `'scjepa'` has 0.140, 0.111 and 0.277 there.

## Where the rest is

The study keeps the full leaderboard in
[LEADERBOARD.md](https://github.com/kishordgupta/jepa-od/blob/study/LEADERBOARD.md): the nine measures of
TSB-AD for the scores `pred`, `embed` and `combined`, PyOD's fourteen time-series detectors, and the places
among the numbers TSB-AD publishes. The tests behind every statement of this page are in its
[final report](https://github.com/kishordgupta/jepa-od/blob/study/README.md).

The numbers of this page are the stored means of the study,
[`results/leaderboard/tsb_three_seeds.csv`](https://github.com/kishordgupta/jepa-od/blob/study/results/leaderboard/tsb_three_seeds.csv),
as of 31 December 2026. [](benchmark.md) says how to run a variant of your own against the
stored results.
