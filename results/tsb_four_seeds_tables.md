# Four further versions with the seeds 0 and 1: tables

Made by `benchmarks/make_tsb_four_seeds_tables.py` from `results/tsb/metrics/`. The tests are those of the addendum of 2026-12-15 to `results/tsb_seeds_plan.md`. VUS-PR of the score `pred`.

## (A2) The four, trained, against the default version, trained: 8 tests

| version | set | mean A / B | difference [95 % over sources] | better / worse | p (Holm, 8) | reading | robust to sources | seed 42: difference, reading |
|---|---|---|---|---|---|---|---|---|
| `glimpse` | M | 0.353 / 0.352 | +0.001 [-0.054, +0.056] | 84 / 116 | 0.607 | not separated | no | -0.002, not separated |
| `decjepa` | M | 0.278 / 0.352 | -0.075 [-0.176, +0.023] | 77 / 123 | <0.001 | behind | no | -0.085, behind |
| `strokejepa` | M | 0.283 / 0.352 | -0.069 [-0.206, +0.064] | 95 / 105 | 0.130 | not separated | no | -0.087, behind |
| `tdcare` | M | 0.390 / 0.352 | +0.038 [+0.012, +0.062] | 160 / 40 | <0.001 | ahead | yes | +0.038, ahead |
| `glimpse` | U | 0.275 / 0.266 | +0.009 [-0.077, +0.051] | 451 / 413 | 0.507 | not separated | no | +0.020, ahead |
| `decjepa` | U | 0.223 / 0.266 | -0.043 [-0.122, +0.018] | 481 / 388 | 0.607 | not separated | no | -0.055, behind |
| `strokejepa` | U | 0.286 / 0.266 | +0.019 [-0.159, +0.099] | 517 / 350 | <0.001 | ahead | no | +0.020, ahead |
| `tdcare` | U | 0.291 / 0.266 | +0.025 [-0.003, +0.058] | 527 / 337 | <0.001 | ahead | no | +0.007, ahead |

## (B2) The four, trained, against the zero-epoch control: 8 tests

| version | set | mean A / B | difference [95 % over sources] | better / worse | p (Holm, 8) | reading | robust to sources | seed 42: difference, reading |
|---|---|---|---|---|---|---|---|---|
| `glimpse` | M | 0.353 / 0.173 | +0.180 [+0.072, +0.299] | 158 / 42 | <0.001 | training helps | yes | +0.180, training helps |
| `decjepa` | M | 0.278 / 0.141 | +0.137 [+0.075, +0.203] | 154 / 46 | <0.001 | training helps | yes | +0.141, training helps |
| `strokejepa` | M | 0.283 / 0.136 | +0.147 [+0.076, +0.221] | 172 / 28 | <0.001 | training helps | yes | +0.098, training helps |
| `tdcare` | M | 0.390 / 0.361 | +0.029 [+0.009, +0.055] | 158 / 41 | <0.001 | training helps | yes | +0.019, training helps |
| `glimpse` | U | 0.275 / 0.086 | +0.189 [+0.108, +0.321] | 711 / 159 | <0.001 | training helps | yes | +0.228, training helps |
| `decjepa` | U | 0.223 / 0.091 | +0.132 [+0.092, +0.222] | 691 / 179 | <0.001 | training helps | yes | +0.082, training helps |
| `strokejepa` | U | 0.286 / 0.098 | +0.188 [+0.086, +0.273] | 731 / 139 | <0.001 | training helps | yes | +0.154, training helps |
| `tdcare` | U | 0.291 / 0.238 | +0.054 [+0.017, +0.110] | 584 / 277 | <0.001 | training helps | yes | +0.055, training helps |

13 of the 16 readings are those of the same tests on seed 42 alone. With one Holm correction over (A) and (A2) together (80 tests) and over (B) and (B2) together (82), no reading of either plan changes.

## Means with each seed, multivariate (200 series)

| version | seed 42 | seed 0 | seed 1 | mean of the three seeds | place of 41 |
|---|---|---|---|---|---|
| `glimpse` | 0.350 | 0.357 | 0.349 | 0.352 | 19 |
| `decjepa` | 0.267 | 0.271 | 0.285 | 0.274 | 38 |
| `strokejepa` | 0.265 | 0.296 | 0.271 | 0.277 | 36 |
| `tdcare` | 0.390 | 0.388 | 0.392 | 0.390 | 6 |
| `lejepa` | 0.352 | 0.353 | 0.352 | 0.352 | 18 |

Rank correlation of the 41 means: 0.977 between seed 42 and the mean of the new seeds, 0.971 between the seeds 0 and 1.

## Means with each seed, univariate (870 series)

| version | seed 42 | seed 0 | seed 1 | mean of the three seeds | place of 41 |
|---|---|---|---|---|---|
| `glimpse` | 0.287 | 0.268 | 0.281 | 0.279 | 17 |
| `decjepa` | 0.212 | 0.223 | 0.224 | 0.219 | 36 |
| `strokejepa` | 0.287 | 0.301 | 0.270 | 0.286 | 15 |
| `tdcare` | 0.274 | 0.303 | 0.279 | 0.285 | 16 |
| `lejepa` | 0.267 | 0.266 | 0.266 | 0.266 | 22 |

Rank correlation of the 41 means: 0.959 between seed 42 and the mean of the new seeds, 0.915 between the seeds 0 and 1.
