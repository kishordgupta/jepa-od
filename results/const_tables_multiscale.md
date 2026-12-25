Runs read: 48 of 48; missing: 0; series with an error: 0; score vectors with a value that is not finite: 0.

#### The 16 planned tests: VUS-PR of `multiscale`, the three rules on the one fitted network, the value of a series being its mean over the seeds 42, 0 and 1; two-sided Wilcoxon signed-rank over series, Holm over the 16

| test | version | A | B | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.406 / 0.375 | +0.031 [+0.010, +0.057] | 28 / 17 | 0.010 | 0.143 | not separated |
| 2 | `lejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.406 / 0.412 | -0.006 [-0.086, +0.076] | 33 / 36 | 0.907 | 1.000 | not separated |
| 3 | `lewm` | alarm | unit | the 71 series of TSB-AD-M | 0.404 / 0.356 | +0.048 [+0.018, +0.083] | 35 / 16 | <0.001 | 0.010 | ahead |
| 4 | `lewm` | alarm | amplify | the 71 series of TSB-AD-M | 0.404 / 0.408 | -0.004 [-0.075, +0.067] | 34 / 30 | 0.925 | 1.000 | not separated |
| 5 | `apjepa` | alarm | unit | the 71 series of TSB-AD-M | 0.403 / 0.353 | +0.050 [+0.020, +0.086] | 34 / 16 | <0.001 | 0.012 | ahead |
| 6 | `apjepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.403 / 0.406 | -0.003 [-0.076, +0.069] | 37 / 32 | 0.898 | 1.000 | not separated |
| 7 | `phasejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.411 / 0.357 | +0.054 [+0.021, +0.093] | 32 / 19 | 0.014 | 0.188 | not separated |
| 8 | `phasejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.411 / 0.423 | -0.012 [-0.086, +0.062] | 34 / 30 | 0.963 | 1.000 | not separated |
| 9 | `lejepa` | alarm | unit | the 21 series of ASD and HAI | 0.215 / 0.181 | +0.035 [-0.002, +0.085] | 13 / 4 | 0.124 | 1.000 | not separated |
| 10 | `lejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.215 / 0.190 | +0.025 [+0.005, +0.053] | 12 / 5 | 0.044 | 0.531 | not separated |
| 11 | `lewm` | alarm | unit | the 21 series of ASD and HAI | 0.198 / 0.159 | +0.039 [+0.003, +0.085] | 12 / 5 | 0.102 | 1.000 | not separated |
| 12 | `lewm` | alarm | amplify | the 21 series of ASD and HAI | 0.198 / 0.187 | +0.012 [+0.002, +0.024] | 10 / 7 | 0.124 | 1.000 | not separated |
| 13 | `apjepa` | alarm | unit | the 21 series of ASD and HAI | 0.235 / 0.203 | +0.032 [+0.001, +0.071] | 12 / 5 | 0.193 | 1.000 | not separated |
| 14 | `apjepa` | alarm | amplify | the 21 series of ASD and HAI | 0.235 / 0.223 | +0.012 [-0.000, +0.026] | 11 / 6 | 0.102 | 1.000 | not separated |
| 15 | `phasejepa` | alarm | unit | the 21 series of ASD and HAI | 0.286 / 0.266 | +0.020 [+0.000, +0.049] | 11 / 6 | 0.193 | 1.000 | not separated |
| 16 | `phasejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.286 / 0.288 | -0.002 [-0.025, +0.024] | 11 / 6 | 0.981 | 1.000 | not separated |

#### The rule of the plan for the default: the alarm is recommended only if all four hold

|  | condition | found | holds |
|---|---|---|---|
| 1 | On the 71 series of TSB-AD-M, default version: alarm ahead of unit after the correction, its mean not below that of amplify, not behind amplify after the correction | against unit: not separated (+0.031, Holm p 0.143); against amplify: -0.006, not separated (Holm p 1.000) | no |
| 2 | On the 21 series of ASD and HAI, default version: mean of alarm not below that of amplify, not behind amplify after the correction | against amplify: +0.025, not separated (Holm p 0.531) | yes |
| 3 | Without any one source dataset of TSB-AD-M, default version: mean of alarm not more than 0.010 below that of amplify | smallest difference -0.034, without SMD | no |
| 4 | For none of `lewm`, `apjepa` and `phasejepa` is alarm behind amplify after the correction, on either group of series | behind: none | yes |

Not all four hold: by the rule of the plan the default stays, and `alarm` stays an option.

#### Not tested: mean VUS-PR of `multiscale`, amplify / unit / alarm, mean of the three seeds

| version | TSB-AD-M, 71 | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | ASD and HAI, 21 |
|---|---|---|---|---|---|
| lejepa | 0.412 / 0.375 / 0.406 | 0.207 / 0.192 / 0.252 | 0.237 / 0.236 / 0.236 | 0.080 / 0.080 / 0.080 | 0.190 / 0.181 / 0.215 |
| lewm | 0.408 / 0.356 / 0.404 | 0.223 / 0.172 / 0.241 | 0.174 / 0.172 / 0.172 | 0.094 / 0.103 / 0.103 | 0.187 / 0.159 / 0.198 |
| apjepa | 0.406 / 0.353 / 0.403 | 0.228 / 0.189 / 0.244 | 0.324 / 0.325 / 0.325 | 0.083 / 0.095 / 0.095 | 0.223 / 0.203 / 0.235 |
| phasejepa | 0.423 / 0.357 / 0.411 | 0.238 / 0.213 / 0.248 | 0.528 / 0.529 / 0.530 | 0.141 / 0.096 / 0.096 | 0.288 / 0.266 / 0.286 |

#### Not tested: the differences of the means and the number of series on which a rule is better, and on which it is the best of the three alone

| version | series | alarm − unit | alarm / unit better | alarm − amplify | alarm / amplify better | unit − amplify | unit / amplify better | best alone: amplify / unit / alarm |
|---|---|---|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | +0.031 | 28 / 17 | -0.006 | 33 / 36 | -0.037 | 32 / 37 | 35 / 14 / 8 |
| lejepa | ASD (12) | +0.060 | 5 / 3 | +0.045 | 7 / 1 | -0.016 | 4 / 4 | 1 / 3 / 4 |
| lejepa | HAI 21.03 (5) | -0.000 | 4 / 1 | -0.001 | 2 / 3 | -0.001 | 2 / 3 | 3 / 1 / 1 |
| lejepa | HAI 22.04 (4) | +0.000 | 4 / 0 | -0.000 | 3 / 1 | -0.000 | 3 / 1 | 1 / 0 / 3 |
| lejepa | ASD and HAI, 21 | +0.035 | 13 / 4 | +0.025 | 12 / 5 | -0.009 | 9 / 8 | 5 / 4 / 8 |
| lewm | TSB-AD-M, 71 | +0.048 | 35 / 16 | -0.004 | 34 / 30 | -0.052 | 32 / 32 | 30 / 14 / 12 |
| lewm | ASD (12) | +0.069 | 5 / 3 | +0.018 | 6 / 2 | -0.051 | 3 / 5 | 2 / 3 / 3 |
| lewm | HAI 21.03 (5) | +0.000 | 3 / 2 | -0.002 | 1 / 4 | -0.002 | 1 / 4 | 4 / 0 / 1 |
| lewm | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.010 | 3 / 1 | +0.010 | 3 / 1 | 1 / 0 / 3 |
| lewm | ASD and HAI, 21 | +0.039 | 12 / 5 | +0.012 | 10 / 7 | -0.028 | 7 / 10 | 7 / 3 / 7 |
| apjepa | TSB-AD-M, 71 | +0.050 | 34 / 16 | -0.003 | 37 / 32 | -0.053 | 36 / 33 | 32 / 12 / 12 |
| apjepa | ASD (12) | +0.056 | 5 / 3 | +0.017 | 6 / 2 | -0.039 | 3 / 5 | 2 / 3 / 3 |
| apjepa | HAI 21.03 (5) | +0.000 | 3 / 2 | +0.001 | 3 / 2 | +0.001 | 3 / 2 | 2 / 2 / 1 |
| apjepa | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.012 | 2 / 2 | +0.012 | 2 / 2 | 2 / 0 / 2 |
| apjepa | ASD and HAI, 21 | +0.032 | 12 / 5 | +0.012 | 11 / 6 | -0.020 | 8 / 9 | 6 / 5 / 6 |
| phasejepa | TSB-AD-M, 71 | +0.054 | 32 / 19 | -0.012 | 34 / 30 | -0.066 | 33 / 31 | 29 / 17 / 10 |
| phasejepa | ASD (12) | +0.035 | 5 / 3 | +0.010 | 6 / 2 | -0.025 | 6 / 2 | 2 / 3 / 3 |
| phasejepa | HAI 21.03 (5) | +0.001 | 3 / 2 | +0.002 | 4 / 1 | +0.002 | 4 / 1 | 1 / 2 / 2 |
| phasejepa | HAI 22.04 (4) | +0.000 | 3 / 1 | -0.045 | 1 / 3 | -0.045 | 1 / 3 | 3 / 0 / 1 |
| phasejepa | ASD and HAI, 21 | +0.020 | 11 / 6 | -0.002 | 11 / 6 | -0.022 | 11 / 6 | 6 / 5 / 6 |

#### Not tested: the 71 series of TSB-AD-M by source dataset and by list: mean VUS-PR of `multiscale`, amplify / unit / alarm

| series | n | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 5 | 0.491 / 0.491 / 0.491 | 0.488 / 0.488 / 0.488 | 0.489 / 0.489 / 0.489 | 0.493 / 0.493 / 0.493 |
| MSL | 16 | 0.489 / 0.361 / 0.362 | 0.458 / 0.345 / 0.349 | 0.464 / 0.348 / 0.356 | 0.492 / 0.361 / 0.383 |
| OPPORTUNITY | 8 | 0.113 / 0.162 / 0.162 | 0.116 / 0.166 / 0.166 | 0.113 / 0.157 / 0.157 | 0.115 / 0.143 / 0.143 |
| SMAP | 21 | 0.483 / 0.370 / 0.475 | 0.483 / 0.308 / 0.469 | 0.479 / 0.302 / 0.466 | 0.492 / 0.290 / 0.460 |
| SMD | 19 | 0.379 / 0.451 / 0.450 | 0.390 / 0.468 / 0.467 | 0.382 / 0.459 / 0.458 | 0.404 / 0.482 / 0.479 |
| SWaT | 2 | 0.366 / 0.381 / 0.381 | 0.374 / 0.320 / 0.320 | 0.362 / 0.354 / 0.354 | 0.387 / 0.355 / 0.355 |
| evaluation list | 63 | 0.400 / 0.370 / 0.396 | 0.399 / 0.352 / 0.397 | 0.396 / 0.349 / 0.396 | 0.412 / 0.361 / 0.413 |
| tuning list | 8 | 0.506 / 0.416 / 0.483 | 0.480 / 0.390 / 0.462 | 0.484 / 0.382 / 0.456 | 0.510 / 0.329 / 0.396 |

#### Not tested: the 71 series of TSB-AD-M without one source dataset: mean of alarm minus mean of amplify / minus mean of unit

| without | series left | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 66 | -0.006 / +0.034 | -0.004 / +0.052 | -0.003 / +0.054 | -0.013 / +0.058 |
| MSL | 55 | +0.030 / +0.040 | +0.027 / +0.061 | +0.027 / +0.062 | +0.017 / +0.063 |
| OPPORTUNITY | 63 | -0.013 / +0.035 | -0.011 / +0.054 | -0.009 / +0.056 | -0.017 / +0.061 |
| SMAP | 50 | -0.005 / +0.000 | +0.000 / +0.001 | +0.001 / +0.002 | -0.003 / +0.006 |
| SMD | 52 | -0.034 / +0.043 | -0.033 / +0.066 | -0.032 / +0.069 | -0.044 / +0.075 |
| SWaT | 69 | -0.006 / +0.032 | -0.003 / +0.049 | -0.003 / +0.051 | -0.011 / +0.056 |

#### Not tested: the means per seed, amplify / unit / alarm

| version | seed | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|---|
| lejepa | 42 | 0.411 / 0.375 / 0.406 | 0.199 / 0.191 / 0.224 |
| lejepa | 0 | 0.412 / 0.375 / 0.407 | 0.185 / 0.176 / 0.212 |
| lejepa | 1 | 0.413 / 0.375 / 0.406 | 0.186 / 0.175 / 0.211 |
| lewm | 42 | 0.410 / 0.361 / 0.407 | 0.183 / 0.155 / 0.193 |
| lewm | 0 | 0.407 / 0.350 / 0.401 | 0.185 / 0.164 / 0.204 |
| lewm | 1 | 0.409 / 0.358 / 0.405 | 0.193 / 0.158 / 0.199 |
| apjepa | 42 | 0.406 / 0.351 / 0.402 | 0.234 / 0.215 / 0.247 |
| apjepa | 0 | 0.404 / 0.350 / 0.402 | 0.207 / 0.189 / 0.220 |
| apjepa | 1 | 0.407 / 0.357 / 0.404 | 0.228 / 0.206 / 0.239 |
| phasejepa | 42 | 0.424 / 0.359 / 0.414 | 0.290 / 0.265 / 0.282 |
| phasejepa | 0 | 0.425 / 0.360 / 0.414 | 0.289 / 0.274 / 0.290 |
| phasejepa | 1 | 0.421 / 0.352 / 0.406 | 0.287 / 0.259 / 0.286 |

#### Not tested: the nine measures of TSB-AD for the default version, `multiscale`, amplify / unit / alarm, mean of the three seeds

| measure | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|
| VUS-PR | 0.412 / 0.375 / 0.406 | 0.190 / 0.181 / 0.215 |
| VUS-ROC | 0.761 / 0.751 / 0.762 | 0.862 / 0.857 / 0.858 |
| AUC-PR | 0.418 / 0.378 / 0.407 | 0.296 / 0.274 / 0.337 |
| AUC-ROC | 0.777 / 0.757 / 0.772 | 0.886 / 0.883 / 0.885 |
| Standard-F1 | 0.497 / 0.435 / 0.463 | 0.379 / 0.365 / 0.413 |
| PA-F1 | 0.557 / 0.554 / 0.590 | 0.456 / 0.493 / 0.512 |
| Event-based-F1 | 0.485 / 0.447 / 0.498 | 0.346 / 0.378 / 0.396 |
| R-based-F1 | 0.390 / 0.394 / 0.420 | 0.316 / 0.318 / 0.362 |
| Affiliation-F | 0.805 / 0.827 / 0.836 | 0.698 / 0.738 / 0.750 |

#### Not tested: every series of ASD and HAI: VUS-PR of `multiscale`, amplify / unit / alarm, mean of three seeds

| series | constant channels with another value later | rows after the prefix in a raised window, % | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|---|
| 001_ASD_id_1_WebService | 0 | 0.0 | 0.074 / 0.074 / 0.074 | 0.082 / 0.082 / 0.082 | 0.094 / 0.094 / 0.094 | 0.167 / 0.167 / 0.167 |
| 002_ASD_id_2_WebService | 0 | 0.0 | 0.157 / 0.157 / 0.157 | 0.190 / 0.190 / 0.190 | 0.185 / 0.185 / 0.185 | 0.239 / 0.239 / 0.239 |
| 003_ASD_id_3_WebService | 0 | 0.0 | 0.041 / 0.041 / 0.041 | 0.051 / 0.051 / 0.051 | 0.038 / 0.038 / 0.038 | 0.168 / 0.168 / 0.168 |
| 004_ASD_id_4_WebService | 1 | 4.8 | 0.149 / 0.108 / 0.146 | 0.137 / 0.090 / 0.132 | 0.139 / 0.073 / 0.129 | 0.232 / 0.244 / 0.246 |
| 005_ASD_id_5_WebService | 0 | 0.0 | 0.182 / 0.182 / 0.182 | 0.168 / 0.168 / 0.168 | 0.182 / 0.182 / 0.182 | 0.134 / 0.134 / 0.134 |
| 006_ASD_id_6_WebService | 1 | 4.6 | 0.183 / 0.284 / 0.214 | 0.174 / 0.239 / 0.201 | 0.183 / 0.275 / 0.221 | 0.093 / 0.103 / 0.100 |
| 007_ASD_id_7_WebService | 1 | 4.8 | 0.126 / 0.052 / 0.162 | 0.128 / 0.081 / 0.159 | 0.128 / 0.112 / 0.159 | 0.318 / 0.368 / 0.369 |
| 008_ASD_id_8_WebService | 1 | 10.6 | 0.387 / 0.443 / 0.477 | 0.365 / 0.167 / 0.389 | 0.381 / 0.225 / 0.414 | 0.312 / 0.094 / 0.260 |
| 009_ASD_id_9_WebService | 1 | 32.8 | 0.455 / 0.285 / 0.700 | 0.611 / 0.257 / 0.591 | 0.616 / 0.301 / 0.562 | 0.535 / 0.193 / 0.436 |
| 010_ASD_id_10_WebService | 1 | 4.8 | 0.164 / 0.180 / 0.172 | 0.211 / 0.251 / 0.227 | 0.178 / 0.205 / 0.190 | 0.158 / 0.165 / 0.164 |
| 011_ASD_id_11_WebService | 1 | 4.8 | 0.264 / 0.337 / 0.307 | 0.240 / 0.313 / 0.282 | 0.279 / 0.367 / 0.330 | 0.152 / 0.176 / 0.173 |
| 012_ASD_id_12_WebService | 1 | 4.6 | 0.306 / 0.159 / 0.397 | 0.320 / 0.178 / 0.421 | 0.331 / 0.209 / 0.429 | 0.347 / 0.509 / 0.526 |
| 013_HAI21_id_1_Facility | 1 | 0.6 | 0.235 / 0.231 / 0.231 | 0.179 / 0.174 / 0.174 | 0.235 / 0.230 / 0.230 | 0.385 / 0.364 / 0.368 |
| 014_HAI21_id_2_Facility | 3 | 1.0 | 0.260 / 0.262 / 0.262 | 0.149 / 0.148 / 0.148 | 0.343 / 0.345 / 0.345 | 0.376 / 0.378 / 0.378 |
| 015_HAI21_id_3_Facility | 3 | 1.1 | 0.237 / 0.238 / 0.238 | 0.230 / 0.231 / 0.231 | 0.255 / 0.258 / 0.258 | 0.507 / 0.510 / 0.510 |
| 016_HAI21_id_4_Facility | 1 | 0.6 | 0.263 / 0.261 / 0.261 | 0.142 / 0.141 / 0.141 | 0.520 / 0.519 / 0.519 | 0.859 / 0.867 / 0.867 |
| 017_HAI21_id_5_Facility | 3 | 1.3 | 0.189 / 0.186 / 0.186 | 0.169 / 0.165 / 0.165 | 0.269 / 0.274 / 0.274 | 0.511 / 0.528 / 0.528 |
| 018_HAI22_id_1_Facility | 7 | 100.0 | 0.016 / 0.026 / 0.026 | 0.018 / 0.032 / 0.032 | 0.020 / 0.035 / 0.035 | 0.018 / 0.024 / 0.024 |
| 019_HAI22_id_2_Facility | 2 | 100.0 | 0.050 / 0.052 / 0.052 | 0.060 / 0.062 / 0.062 | 0.066 / 0.053 / 0.053 | 0.077 / 0.058 / 0.058 |
| 020_HAI22_id_3_Facility | 2 | 100.0 | 0.170 / 0.135 / 0.135 | 0.164 / 0.202 / 0.202 | 0.142 / 0.195 / 0.195 | 0.300 / 0.186 / 0.186 |
| 021_HAI22_id_4_Facility | 9 | 100.0 | 0.084 / 0.106 / 0.106 | 0.134 / 0.117 / 0.117 | 0.103 / 0.099 / 0.099 | 0.170 / 0.116 / 0.116 |

#### Not tested: the readings of these runs next to the stored runs with the score `multiscale`, which exist for the default version with seed 42 (Sections 7.16 and 7.26; fitted with the default rule and the score `pred`, the Gaussian of whole windows fitted afterwards)

| series | amplify: these runs / stored | amplify: mean and largest absolute difference of a series | unit: these runs / stored | unit: mean and largest absolute difference of a series |
|---|---|---|---|---|
| TSB-AD-M, 71 | 0.411 / 0.411 | 0.000, 0.001 |  |  |
| ASD and HAI, 21 | 0.199 / 0.199 | 0.000, 0.005 | 0.191 / 0.191 | 0.000, 0.005 |

#### Not tested: the two scores side by side: mean VUS-PR, amplify / unit / alarm, mean of the three seeds

| version | series | `pred` | `multiscale` |
|---|---|---|---|
| lejepa | TSB-AD-M, 71 | 0.334 / 0.305 / 0.382 | 0.412 / 0.375 / 0.406 |
| lejepa | ASD (12) | 0.183 / 0.103 / 0.216 | 0.207 / 0.192 / 0.252 |
| lejepa | HAI 21.03 (5) | 0.224 / 0.220 / 0.235 | 0.237 / 0.236 / 0.236 |
| lejepa | HAI 22.04 (4) | 0.064 / 0.052 / 0.052 | 0.080 / 0.080 / 0.080 |
| lejepa | ASD and HAI, 21 | 0.170 / 0.121 / 0.189 | 0.190 / 0.181 / 0.215 |
| lewm | TSB-AD-M, 71 | 0.372 / 0.321 / 0.381 | 0.408 / 0.356 / 0.404 |
| lewm | ASD (12) | 0.222 / 0.118 / 0.222 | 0.223 / 0.172 / 0.241 |
| lewm | HAI 21.03 (5) | 0.128 / 0.123 / 0.125 | 0.174 / 0.172 / 0.172 |
| lewm | HAI 22.04 (4) | 0.055 / 0.059 / 0.059 | 0.094 / 0.103 / 0.103 |
| lewm | ASD and HAI, 21 | 0.168 / 0.108 / 0.168 | 0.187 / 0.159 / 0.198 |
| apjepa | TSB-AD-M, 71 | 0.361 / 0.321 / 0.398 | 0.406 / 0.353 / 0.403 |
| apjepa | ASD (12) | 0.206 / 0.093 / 0.212 | 0.228 / 0.189 / 0.244 |
| apjepa | HAI 21.03 (5) | 0.416 / 0.410 / 0.509 | 0.324 / 0.325 / 0.325 |
| apjepa | HAI 22.04 (4) | 0.088 / 0.097 / 0.101 | 0.083 / 0.095 / 0.095 |
| apjepa | ASD and HAI, 21 | 0.234 / 0.169 / 0.261 | 0.223 / 0.203 / 0.235 |
| phasejepa | TSB-AD-M, 71 | 0.386 / 0.322 / 0.391 | 0.423 / 0.357 / 0.411 |
| phasejepa | ASD (12) | 0.145 / 0.045 / 0.122 | 0.238 / 0.213 / 0.248 |
| phasejepa | HAI 21.03 (5) | 0.515 / 0.508 / 0.585 | 0.528 / 0.529 / 0.530 |
| phasejepa | HAI 22.04 (4) | 0.044 / 0.126 / 0.132 | 0.141 / 0.096 / 0.096 |
| phasejepa | ASD and HAI, 21 | 0.214 / 0.171 / 0.234 | 0.288 / 0.266 / 0.286 |

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds; the score is the pass for unit and alarm, the pass for amplify is not in it; shared GPUs, so rough figures)

| version | TSB-AD-M, 71: fit, s | TSB-AD-M, 71: score, s | ASD (12): fit, s | ASD (12): score, s | HAI (9): fit, s | HAI (9): score, s |
|---|---|---|---|---|---|---|
| lejepa | 3.1 | 2.6 | 8.6 | 1.1 | 34.7 | 23.9 |
| lewm | 2.0 | 1.9 | 5.0 | 0.6 | 24.1 | 18.2 |
| apjepa | 1.6 | 1.9 | 4.1 | 0.6 | 20.7 | 17.6 |
| phasejepa | 1.9 | 3.7 | 4.9 | 1.0 | 26.6 | 37.7 |
