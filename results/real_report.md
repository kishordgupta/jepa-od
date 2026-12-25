# ASD and HAI: two real datasets outside TSB-AD

*Added 2026-12-25.* Every benchmark of the time-series detector before this one is a generator, SKAB, NAB or TSB-AD. This section adds two real, multivariate datasets that TSB-AD does not hold, and runs the default version, `lewm` and the four versions of Section 4.17 on them: **ASD**, 45 days of 19 metrics from each of 12 servers of an internet company (InterFusion, KDD 2021), and **HAI**, a testbed of industrial control (a boiler, a turbine and a water-treatment process) recorded once a second in normal operation and under attacks on its controllers, in its versions 21.03 (79 channels) and 22.04 (86 channels). Both are public without a request form; WADI is not and was left out. That makes 21 series: the 12 servers of ASD, five test recordings of HAI 21.03 and four of HAI 22.04.

**Setup.** The plan is `results/real_plan.md`, committed with the conversion script and the queue before any detector was run on these data (commit bd319ad); the script that computes the tests was committed before the queue was started (commit 4af4b73). `benchmarks/prepare_real_sets.py` writes the series in the file format of TSB-AD, so the runner and the nine measures are those of Section 7.9. A server of ASD is one series, its 30 days of training data followed by its 15 days of test data. A test recording of HAI is one series; its training prefix is the last 100,000 rows (about 28 hours) of the last training recording of its version, which is ours and was not varied. Class defaults, no tuning, the seeds 42, 0 and 1; the value of a series is its mean VUS-PR over the three.

Before the plan only the data had been looked at, and one property of them shaped it. The detector divides every channel by its standard deviation in the training prefix plus 1e-8, so a channel that is constant there and has another value later is multiplied by 1e8 (Section 7.9, finding 8). In HAI 21 and 27 channels are constant in the prefix, and in HAI 22.04 two to nine of them have another value in every row of the test recordings. The plan therefore fixed two readings of every run: **shipped**, the detector as it is, and **unit**, in which such a channel is divided by 1 when a series is scored (`bench_tsb.py --unit-const`). The comparison of the versions was to rest on unit, and each reading has the same 17 tests on the 21 series with a Holm correction of its own: every version against the default version (A), against its zero-epoch control (B) and against `lewm` (C), and the paper's score of `phasejepa` against its default score (D). The plan has no tests per dataset: nine HAI series cannot pass a correction over 17.

All 228 runs of the queue have every series, none failed and no score is outside the finite numbers (51 minutes, up to 14 processes at a time on two GPUs; a check on one series of each list came before it, with scores only). The references without a JEPA were run after it with one seed.

**Findings.**

1. **On the 21 series no version is separated from the default version.** In the reading unit the means are 0.121 for the default version, 0.108 for `lewm`, 0.094 for `rewm`, 0.103 for `migreg`, 0.169 for `apjepa`, 0.171 for `phasejepa` and 0.121 for `phasejepa` with the score of its paper. One of the 17 tests is significant after the correction: `rewm` is behind `lewm` (0.014 lower, on 18 of the 21 series), as on TSB-AD (Section 7.25, finding 4). `migreg` is not separated from `lewm` here either.
2. **The two datasets put the versions in opposite orders** (no tests). On ASD the versions with the network of `lewm` are in front (`migreg` 0.128, `lewm` 0.118, `rewm` 0.104, the default version 0.103) and `phasejepa` is last (0.045, below the default version on 10 of the 12 servers). On HAI it is the other way round: `phasejepa` has 0.508 and `apjepa` 0.410 on HAI 21.03, where the default version has 0.220 and the three with the network of `lewm` 0.088 to 0.123; on HAI 22.04 they have 0.126 and 0.097 against 0.052. `phasejepa` and `apjepa` are above the default version on all nine HAI recordings. The differences cancel on the 21 series, which is why the tests of finding 1 separate nothing.
3. **`phasejepa` learns on HAI.** Trained, it has 0.508 against 0.225 with zero epochs on HAI 21.03 and 0.126 against 0.055 on HAI 22.04, higher on all nine recordings (no test). On ASD training changes nothing for it (0.045 against 0.052), and on TSB-AD it did not either (Section 7.25, finding 5). HAI is the data of this study that is closest to what its paper is about: many channels of one plant, sampled densely. The score of its paper is below its default score on HAI (0.323 against 0.508 and 0.080 against 0.126).
4. **`apjepa` is ahead on HAI without training**, as on TSB-AD: 0.410 against 0.404 with zero epochs on HAI 21.03 and 0.097 against 0.093 on HAI 22.04.
5. **Training hurts the versions with the network of `lewm` on HAI 21.03** (no test). `lewm`, `rewm` and `migreg` have 0.123, 0.104 and 0.088 trained and 0.193 before training, lower on all five recordings; their `embed` score falls as well (0.084 to 0.093 against 0.147). On ASD training helps the same three on 10 or 11 of the 12 servers (by 0.049 to 0.073). The default version gains 0.047 on ASD (11 of 12 servers) and is not moved on HAI (+0.028 and -0.006).
6. **The controls without a network are above every version** (one seed, no tests). A Gaussian on raw windows of 100 timestamps has 0.232 on ASD, 0.592 on HAI 21.03 and 0.338 on HAI 22.04, 0.338 over the 21 series, twice the best `pred` mean of a version (0.171) and above the best score of any version (`embed` of `phasejepa`, 0.221). A Gaussian on raw patches has the highest value of all rows on ASD (0.299). The scores of whole windows of the default version are above its `pred` score, as on TSB-AD (`window` 0.199 and `multiscale` 0.191 against 0.122 with the same seed), and below both controls. PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder` have 0.158 and 0.168 over the 21 series: above the default version (0.121) and level with `apjepa` and `phasejepa`. They are not above them everywhere: on ASD both are higher than the `pred` score of every version (0.150 and 0.183 against 0.128 at most), and on HAI `phasejepa` and `apjepa` are far above both (0.508 and 0.410 against 0.244 and 0.230 on HAI 21.03, 0.126 and 0.097 against 0.075 and 0.044 on HAI 22.04). `IForest` in the same wrapper has 0.098. The Gaussian on raw windows is above all three of PyOD's detectors on every dataset.
7. **Neither reading of the constant channels is the right one.** On ASD the detector as it is has higher means than the reading unit for every version (0.183 against 0.103 for the default version). The reason is in the data (looked at for all servers after the results; the plan had looked at two): on eight of the twelve servers one channel that is constant in the training part moves in the test part, in 0.02 to 7.6 % of its rows, and on seven of the eight every one of those rows is labelled anomalous. The factor 1e8 makes that move the whole score, and there it is a correct alarm; divided by 1, the same move, at most 0.5 in the units of the data, is small next to the standardised channels. On HAI 21.03 the two readings agree to within 0.015. On HAI 22.04 the detector as it is says little, as the plan expected: `phasejepa` falls from 0.126 to 0.044 and every version is between 0.044 and 0.088, where 0.5 to 2.4 % of the rows are anomalous. So a floor of 1e-8 turns any change of such a channel into the whole score, which is right when the change is the anomaly and wrong when the plant is in another setting for a whole recording, and a divisor of 1 hides a change that matters.
8. **The planned tests read the same in both readings but one.** In the detector as it is, `apjepa` is ahead of the default version on the 21 series (0.234 against 0.170, on 16 series; corrected p = 0.03); in the reading unit that test is not significant (0.169 against 0.121, on 13 series). The other 16 tests agree, `rewm` behind `lewm` among them.
9. **Seeds and measures** (no tests). Between the three seeds the mean of a trained version on the 21 series moves by 0.002 to 0.020. The nine measures do not rank the versions alike: `phasejepa` has the highest VUS-PR, AUC-PR and Standard-F1 of the seven readings and, with the score of its paper, the two lowest VUS-ROC and AUC-ROC.
10. **Cost.** A fit takes 4 to 8 seconds on a server of ASD and 19 to 43 seconds on a HAI series, scoring up to 40 seconds; no run needs more than 0.5 GB of GPU memory. PyOD's `KNN` and `AutoEncoder` needed 10 to 30 minutes for a HAI series on CPU cores of a busy machine.

**What this means.**

* What the study says on its other benchmarks holds on these two datasets: no version is ahead of the default version on all data, which version leads depends on the dataset, training adds little or, for `lewm` and its relatives on HAI, takes away, a Gaussian without a network is above every JEPA version, and PyOD's windowed `KNN` and `AutoEncoder` are above the default version.
* `phasejepa` and `apjepa` are the two to try on recordings of a plant. They are the versions without a Transformer over the patches, they lead on all nine HAI recordings, and they had the highest means on SKAB, the other testbed of the study (Section 7.25, finding 9). On the servers of ASD both are behind the default version. This rests on nine recordings of one testbed and on no planned test.
* How the detector scales a channel that is constant in the training data decides results on real multivariate data: 8 of the 12 servers of ASD and every HAI recording have such channels. The current rule is right on ASD and fails on HAI 22.04. Changing it in the library is a decision of its own and was not part of the plan.
* The default version and the default score of the detector are unchanged, as the plan says.
* The limits: 21 series from two sources, 12 of them from one, so a test on the 21 is mostly a test on ASD and nothing here shows that a difference would hold on other data; the statements per dataset are not planned tests; the length of the HAI prefix is ours and was not varied; one training budget; the references have one seed. Findings 2 to 7, 9 and 10 are not planned tests, and the description of the constant channels on all servers of ASD was made after the results were read.

Coverage: 216 of 216 runs of the queue are there (two readings, three lists, the seeds 42, 0 and 1, twelve runs each); series with an error: 0; fitting and scoring took 9.1 hours in all; largest GPU memory of a run 0.5 GB.

No run has a `pred` score that is not finite or constant.

#### The 21 series (`results/real/manifest.csv`)

| dataset | series | timestamps of a series | channels | training prefix | anomalous timestamps, % | anomalous stretches of a series | channels constant in the prefix |
|---|---|---|---|---|---|---|---|
| ASD | 12 | 11,611 to 12,960 | 19 | 7,291 to 8,640 | 0.4 to 3.4 | 3 to 10 | 0 to 2 |
| HAI 21.03 | 5 | 139,601 to 218,801 | 79 | 100,000 | 0.4 to 1.6 | 5 to 20 | 21 to 21 |
| HAI 22.04 | 4 | 162,400 to 229,600 | 86 | 100,000 | 0.5 to 2.4 | 7 to 24 | 27 to 27 |

#### Mean VUS-PR, **reading unit** (a channel that is constant in the training prefix is scaled by 1): trained / zero epochs, mean of the seeds 42, 0 and 1; the rows below the versions have one seed and no zero-epoch run

| version | score | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.103 / 0.056 | 0.220 / 0.192 | 0.052 / 0.058 | 0.121 / 0.089 |
| lejepa (default) | `embed` | 0.107 / 0.110 | 0.200 / 0.189 | 0.050 / 0.055 | 0.118 / 0.118 |
| lejepa (default) | `combined` | 0.105 / 0.091 | 0.209 / 0.190 | 0.051 / 0.056 | 0.119 / 0.108 |
| lewm | `pred` | 0.118 / 0.055 | 0.123 / 0.193 | 0.059 / 0.058 | 0.108 / 0.088 |
| lewm | `embed` | 0.134 / 0.159 | 0.089 / 0.147 | 0.056 / 0.058 | 0.109 / 0.137 |
| lewm | `combined` | 0.140 / 0.136 | 0.121 / 0.151 | 0.060 / 0.058 | 0.120 / 0.125 |
| rewm | `pred` | 0.104 / 0.055 | 0.104 / 0.193 | 0.054 / 0.058 | 0.094 / 0.088 |
| rewm | `embed` | 0.136 / 0.159 | 0.093 / 0.147 | 0.047 / 0.058 | 0.109 / 0.137 |
| rewm | `combined` | 0.137 / 0.136 | 0.107 / 0.151 | 0.050 / 0.058 | 0.113 / 0.125 |
| migreg | `pred` | 0.128 / 0.055 | 0.088 / 0.193 | 0.050 / 0.058 | 0.103 / 0.088 |
| migreg | `embed` | 0.142 / 0.159 | 0.084 / 0.147 | 0.051 / 0.058 | 0.111 / 0.137 |
| migreg | `combined` | 0.149 / 0.136 | 0.088 / 0.151 | 0.050 / 0.058 | 0.116 / 0.125 |
| apjepa | `pred` | 0.093 / 0.088 | 0.410 / 0.404 | 0.097 / 0.093 | 0.169 / 0.164 |
| apjepa | `embed` | 0.138 / 0.159 | 0.177 / 0.147 | 0.047 / 0.058 | 0.130 / 0.137 |
| apjepa | `combined` | 0.122 / 0.140 | 0.230 / 0.166 | 0.060 / 0.063 | 0.136 / 0.131 |
| phasejepa | `pred` | 0.045 / 0.052 | 0.508 / 0.225 | 0.126 / 0.055 | 0.171 / 0.094 |
| phasejepa | `embed` | 0.177 / 0.144 | 0.444 / 0.428 | 0.077 / 0.069 | 0.221 / 0.198 |
| phasejepa | `combined` | 0.145 / 0.114 | 0.494 / 0.335 | 0.086 / 0.070 | 0.217 / 0.158 |
| phasejepa [paper] | `pred` | 0.050 / 0.059 | 0.323 / 0.224 | 0.080 / 0.055 | 0.121 / 0.098 |
| phasejepa [paper] | `embed` | 0.177 / 0.144 | 0.444 / 0.428 | 0.077 / 0.069 | 0.221 / 0.198 |
| phasejepa [paper] | `combined` | 0.140 / 0.116 | 0.402 / 0.334 | 0.080 / 0.069 | 0.191 / 0.159 |
| default version, score `window` |  | 0.219 | 0.247 | 0.082 | 0.199 |
| default version, score `multiscale` |  | 0.195 | 0.267 | 0.082 | 0.191 |
| no network: Gaussian on raw patches |  | 0.299 | 0.272 | 0.124 | 0.259 |
| no network: Gaussian on raw windows of 100 timestamps |  | 0.232 | 0.592 | 0.338 | 0.338 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.150 | 0.244 | 0.075 | 0.158 |
| PyOD `TimeSeriesOD` with `AutoEncoder` |  | 0.183 | 0.230 | 0.044 | 0.168 |
| PyOD `TimeSeriesOD` with `IForest` |  | 0.118 | 0.072 | 0.070 | 0.098 |

#### Mean VUS-PR, **reading shipped** (the detector as it is): trained / zero epochs, mean of the seeds 42, 0 and 1; the rows below the versions have one seed and no zero-epoch run

| version | score | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.183 / 0.137 | 0.224 / 0.196 | 0.064 / 0.062 | 0.170 / 0.137 |
| lejepa (default) | `embed` | 0.186 / 0.189 | 0.204 / 0.193 | 0.058 / 0.057 | 0.166 / 0.165 |
| lejepa (default) | `combined` | 0.184 / 0.169 | 0.213 / 0.194 | 0.061 / 0.053 | 0.168 / 0.153 |
| lewm | `pred` | 0.222 / 0.156 | 0.128 / 0.196 | 0.055 / 0.062 | 0.168 / 0.148 |
| lewm | `embed` | 0.221 / 0.236 | 0.093 / 0.150 | 0.060 / 0.067 | 0.160 / 0.183 |
| lewm | `combined` | 0.247 / 0.229 | 0.127 / 0.156 | 0.058 / 0.074 | 0.183 / 0.182 |
| rewm | `pred` | 0.211 / 0.156 | 0.109 / 0.196 | 0.072 / 0.062 | 0.160 / 0.148 |
| rewm | `embed` | 0.220 / 0.236 | 0.097 / 0.150 | 0.068 / 0.067 | 0.162 / 0.183 |
| rewm | `combined` | 0.243 / 0.229 | 0.112 / 0.156 | 0.070 / 0.074 | 0.179 / 0.182 |
| migreg | `pred` | 0.234 / 0.156 | 0.093 / 0.196 | 0.070 / 0.062 | 0.169 / 0.148 |
| migreg | `embed` | 0.227 / 0.236 | 0.089 / 0.150 | 0.054 / 0.067 | 0.161 / 0.183 |
| migreg | `combined` | 0.256 / 0.229 | 0.094 / 0.156 | 0.062 / 0.074 | 0.180 / 0.182 |
| apjepa | `pred` | 0.206 / 0.201 | 0.416 / 0.408 | 0.088 / 0.073 | 0.234 / 0.226 |
| apjepa | `embed` | 0.215 / 0.236 | 0.182 / 0.150 | 0.054 / 0.067 | 0.177 / 0.183 |
| apjepa | `combined` | 0.224 / 0.238 | 0.235 / 0.169 | 0.056 / 0.070 | 0.195 / 0.190 |
| phasejepa | `pred` | 0.145 / 0.171 | 0.515 / 0.232 | 0.044 / 0.044 | 0.214 / 0.161 |
| phasejepa | `embed` | 0.286 / 0.248 | 0.448 / 0.432 | 0.113 / 0.092 | 0.292 / 0.262 |
| phasejepa | `combined` | 0.263 / 0.230 | 0.497 / 0.336 | 0.116 / 0.094 | 0.291 / 0.229 |
| phasejepa [paper] | `pred` | 0.150 / 0.184 | 0.328 / 0.230 | 0.044 / 0.044 | 0.172 / 0.168 |
| phasejepa [paper] | `embed` | 0.286 / 0.248 | 0.448 / 0.432 | 0.113 / 0.092 | 0.292 / 0.262 |
| phasejepa [paper] | `combined` | 0.257 / 0.232 | 0.405 / 0.336 | 0.115 / 0.094 | 0.265 / 0.230 |
| default version, score `window` |  | 0.211 | 0.247 | 0.067 | 0.192 |
| default version, score `multiscale` |  | 0.208 | 0.268 | 0.082 | 0.199 |
| no network: Gaussian on raw patches |  | 0.324 | 0.274 | 0.043 | 0.258 |

#### The 17 tests of the plan, reading unit: `pred`, VUS-PR, all 21 series, the value of a series is its mean over the three seeds (two-sided Wilcoxon signed-rank; Holm over the 17; CI: bootstrap over series)

| test |  | A | B | reading of the detector | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 17) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | unit | 21 | 0.094 / 0.121 | -0.027 [-0.062, +0.000] | 10 / 11 | 0.473 | 1.000 | not separated |
| 2 | A | `migreg` | the default version `lejepa`, trained | unit | 21 | 0.103 / 0.121 | -0.018 [-0.057, +0.015] | 13 / 8 | 1.000 | 1.000 | not separated |
| 3 | A | `apjepa` | the default version `lejepa`, trained | unit | 21 | 0.169 / 0.121 | +0.048 [+0.009, +0.095] | 13 / 8 | 0.076 | 0.988 | not separated |
| 4 | A | `phasejepa` | the default version `lejepa`, trained | unit | 21 | 0.171 / 0.121 | +0.050 [-0.014, +0.119] | 11 / 10 | 0.452 | 1.000 | not separated |
| 5 | A | `phasejepa [paper]` | the default version `lejepa`, trained | unit | 21 | 0.121 / 0.121 | -0.000 [-0.033, +0.033] | 10 / 11 | 0.838 | 1.000 | not separated |
| 6 | B | `rewm` | its zero-epoch control (that of `lewm`) | unit | 21 | 0.094 / 0.088 | +0.006 [-0.026, +0.037] | 12 / 9 | 0.658 | 1.000 | not separated |
| 7 | B | `migreg` | its zero-epoch control (that of `lewm`) | unit | 21 | 0.103 / 0.088 | +0.015 [-0.023, +0.053] | 13 / 8 | 0.432 | 1.000 | not separated |
| 8 | B | `apjepa` | its zero-epoch control | unit | 21 | 0.169 / 0.164 | +0.005 [-0.008, +0.018] | 14 / 7 | 0.243 | 1.000 | not separated |
| 9 | B | `phasejepa` | its zero-epoch control | unit | 21 | 0.171 / 0.094 | +0.077 [+0.025, +0.137] | 15 / 6 | 0.014 | 0.212 | not separated |
| 10 | B | `phasejepa [paper]` | its zero-epoch control | unit | 21 | 0.121 / 0.098 | +0.023 [-0.001, +0.050] | 14 / 7 | 0.103 | 1.000 | not separated |
| 11 | B | `lejepa` | its zero-epoch control | unit | 21 | 0.121 / 0.089 | +0.032 [+0.012, +0.054] | 15 / 6 | 0.009 | 0.144 | not separated |
| 12 | C | `rewm` | `lewm`, trained | unit | 21 | 0.094 / 0.108 | -0.014 [-0.018, -0.009] | 3 / 18 | <0.001 | <0.001 | behind |
| 13 | C | `migreg` | `lewm`, trained | unit | 21 | 0.103 / 0.108 | -0.004 [-0.017, +0.007] | 12 / 9 | 0.838 | 1.000 | not separated |
| 14 | C | `apjepa` | `lewm`, trained | unit | 21 | 0.169 / 0.108 | +0.062 [+0.007, +0.124] | 10 / 11 | 0.473 | 1.000 | not separated |
| 15 | C | `phasejepa` | `lewm`, trained | unit | 21 | 0.171 / 0.108 | +0.063 [-0.018, +0.150] | 11 / 10 | 0.562 | 1.000 | not separated |
| 16 | C | `phasejepa [paper]` | `lewm`, trained | unit | 21 | 0.121 / 0.108 | +0.013 [-0.040, +0.072] | 10 / 11 | 1.000 | 1.000 | not separated |
| 17 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | unit | 21 | 0.121 / 0.171 | -0.050 [-0.095, -0.013] | 7 / 14 | 0.032 | 0.447 | not separated |

#### The 17 tests of the plan, reading shipped: `pred`, VUS-PR, all 21 series, the value of a series is its mean over the three seeds (two-sided Wilcoxon signed-rank; Holm over the 17; CI: bootstrap over series)

| test |  | A | B | reading of the detector | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 17) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | shipped | 21 | 0.160 / 0.170 | -0.010 [-0.048, +0.020] | 12 / 9 | 0.633 | 1.000 | not separated |
| 2 | A | `migreg` | the default version `lejepa`, trained | shipped | 21 | 0.169 / 0.170 | -0.001 [-0.044, +0.037] | 14 / 7 | 0.393 | 1.000 | not separated |
| 3 | A | `apjepa` | the default version `lejepa`, trained | shipped | 21 | 0.234 / 0.170 | +0.064 [+0.027, +0.108] | 16 / 5 | 0.002 | 0.032 | ahead |
| 4 | A | `phasejepa` | the default version `lejepa`, trained | shipped | 21 | 0.214 / 0.170 | +0.044 [-0.020, +0.115] | 9 / 12 | 0.658 | 1.000 | not separated |
| 5 | A | `phasejepa [paper]` | the default version `lejepa`, trained | shipped | 21 | 0.172 / 0.170 | +0.002 [-0.033, +0.039] | 9 / 12 | 0.919 | 1.000 | not separated |
| 6 | B | `rewm` | its zero-epoch control (that of `lewm`) | shipped | 21 | 0.160 / 0.148 | +0.012 [-0.023, +0.047] | 14 / 7 | 0.304 | 1.000 | not separated |
| 7 | B | `migreg` | its zero-epoch control (that of `lewm`) | shipped | 21 | 0.169 / 0.148 | +0.021 [-0.020, +0.063] | 15 / 6 | 0.229 | 1.000 | not separated |
| 8 | B | `apjepa` | its zero-epoch control | shipped | 21 | 0.234 / 0.226 | +0.008 [-0.007, +0.024] | 13 / 8 | 0.304 | 1.000 | not separated |
| 9 | B | `phasejepa` | its zero-epoch control | shipped | 21 | 0.214 / 0.161 | +0.053 [-0.009, +0.120] | 10 / 11 | 0.432 | 1.000 | not separated |
| 10 | B | `phasejepa [paper]` | its zero-epoch control | shipped | 21 | 0.172 / 0.168 | +0.004 [-0.035, +0.039] | 10 / 11 | 0.919 | 1.000 | not separated |
| 11 | B | `lejepa` | its zero-epoch control | shipped | 21 | 0.170 / 0.137 | +0.033 [+0.012, +0.056] | 16 / 5 | 0.011 | 0.170 | not separated |
| 12 | C | `rewm` | `lewm`, trained | shipped | 21 | 0.160 / 0.168 | -0.008 [-0.016, +0.002] | 4 / 17 | 0.003 | 0.046 | behind |
| 13 | C | `migreg` | `lewm`, trained | shipped | 21 | 0.169 / 0.168 | +0.001 [-0.012, +0.013] | 15 / 6 | 0.412 | 1.000 | not separated |
| 14 | C | `apjepa` | `lewm`, trained | shipped | 21 | 0.234 / 0.168 | +0.066 [+0.012, +0.128] | 11 / 10 | 0.229 | 1.000 | not separated |
| 15 | C | `phasejepa` | `lewm`, trained | shipped | 21 | 0.214 / 0.168 | +0.046 [-0.039, +0.138] | 8 / 13 | 0.946 | 1.000 | not separated |
| 16 | C | `phasejepa [paper]` | `lewm`, trained | shipped | 21 | 0.172 / 0.168 | +0.004 [-0.054, +0.067] | 8 / 13 | 0.633 | 1.000 | not separated |
| 17 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | shipped | 21 | 0.172 / 0.214 | -0.042 [-0.088, -0.004] | 10 / 11 | 0.320 | 1.000 | not separated |

#### The two readings of the detector side by side (16 of 17 tests read the same)

| comparison | version | against | reading unit | reading shipped | the same |
|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `migreg` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `apjepa` | the default version `lejepa`, trained | not separated | ahead | no |
| A | `phasejepa` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | not separated | not separated | yes |
| B | `rewm` | its zero-epoch control (that of `lewm`) | not separated | not separated | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | not separated | not separated | yes |
| B | `apjepa` | its zero-epoch control | not separated | not separated | yes |
| B | `phasejepa` | its zero-epoch control | not separated | not separated | yes |
| B | `phasejepa [paper]` | its zero-epoch control | not separated | not separated | yes |
| B | `lejepa` | its zero-epoch control | not separated | not separated | yes |
| C | `rewm` | `lewm`, trained | behind | behind | yes |
| C | `migreg` | `lewm`, trained | not separated | not separated | yes |
| C | `apjepa` | `lewm`, trained | not separated | not separated | yes |
| C | `phasejepa` | `lewm`, trained | not separated | not separated | yes |
| C | `phasejepa [paper]` | `lewm`, trained | not separated | not separated | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | not separated | not separated | yes |

#### Not tested: the comparisons per dataset, reading unit: mean difference A − B of VUS-PR (`pred`, mean of three seeds), in brackets the series on which A / B is better

|  | A | B | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | +0.001 (7 / 5) | -0.116 (0 / 5) | +0.001 (3 / 1) | -0.027 (10 / 11) |
| A | `migreg` | the default version `lejepa`, trained | +0.025 (10 / 2) | -0.132 (1 / 4) | -0.002 (2 / 2) | -0.018 (13 / 8) |
| A | `apjepa` | the default version `lejepa`, trained | -0.010 (4 / 8) | +0.190 (5 / 0) | +0.045 (4 / 0) | +0.048 (13 / 8) |
| A | `phasejepa` | the default version `lejepa`, trained | -0.058 (2 / 10) | +0.288 (5 / 0) | +0.074 (4 / 0) | +0.050 (11 / 10) |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | -0.053 (2 / 10) | +0.103 (5 / 0) | +0.027 (3 / 1) | -0.000 (10 / 11) |
| B | `rewm` | its zero-epoch control (that of `lewm`) | +0.049 (10 / 2) | -0.089 (0 / 5) | -0.005 (2 / 2) | +0.006 (12 / 9) |
| B | `migreg` | its zero-epoch control (that of `lewm`) | +0.073 (11 / 1) | -0.105 (0 / 5) | -0.008 (2 / 2) | +0.015 (13 / 8) |
| B | `apjepa` | its zero-epoch control | +0.005 (7 / 5) | +0.006 (3 / 2) | +0.005 (4 / 0) | +0.005 (14 / 7) |
| B | `phasejepa` | its zero-epoch control | -0.007 (6 / 6) | +0.283 (5 / 0) | +0.071 (4 / 0) | +0.077 (15 / 6) |
| B | `phasejepa [paper]` | its zero-epoch control | -0.009 (5 / 7) | +0.100 (5 / 0) | +0.024 (4 / 0) | +0.023 (14 / 7) |
| B | `lejepa` | its zero-epoch control | +0.047 (11 / 1) | +0.028 (2 / 3) | -0.006 (2 / 2) | +0.032 (15 / 6) |
| C | `rewm` | `lewm`, trained | -0.014 (0 / 12) | -0.019 (1 / 4) | -0.006 (2 / 2) | -0.014 (3 / 18) |
| C | `migreg` | `lewm`, trained | +0.010 (10 / 2) | -0.035 (1 / 4) | -0.009 (1 / 3) | -0.004 (12 / 9) |
| C | `apjepa` | `lewm`, trained | -0.025 (2 / 10) | +0.287 (5 / 0) | +0.038 (3 / 1) | +0.062 (10 / 11) |
| C | `phasejepa` | `lewm`, trained | -0.072 (2 / 10) | +0.385 (5 / 0) | +0.067 (4 / 0) | +0.063 (11 / 10) |
| C | `phasejepa [paper]` | `lewm`, trained | -0.067 (2 / 10) | +0.200 (5 / 0) | +0.020 (3 / 1) | +0.013 (10 / 11) |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | +0.005 (6 / 6) | -0.185 (1 / 4) | -0.047 (0 / 4) | -0.050 (7 / 14) |

#### Not tested: the comparisons per dataset, reading shipped: mean difference A − B of VUS-PR (`pred`, mean of three seeds), in brackets the series on which A / B is better

|  | A | B | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | +0.028 (9 / 3) | -0.116 (1 / 4) | +0.008 (2 / 2) | -0.010 (12 / 9) |
| A | `migreg` | the default version `lejepa`, trained | +0.051 (11 / 1) | -0.131 (1 / 4) | +0.005 (2 / 2) | -0.001 (14 / 7) |
| A | `apjepa` | the default version `lejepa`, trained | +0.023 (8 / 4) | +0.192 (5 / 0) | +0.023 (3 / 1) | +0.064 (16 / 5) |
| A | `phasejepa` | the default version `lejepa`, trained | -0.038 (4 / 8) | +0.291 (5 / 0) | -0.021 (0 / 4) | +0.044 (9 / 12) |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | -0.033 (4 / 8) | +0.104 (5 / 0) | -0.021 (0 / 4) | +0.002 (9 / 12) |
| B | `rewm` | its zero-epoch control (that of `lewm`) | +0.055 (11 / 1) | -0.088 (0 / 5) | +0.011 (3 / 1) | +0.012 (14 / 7) |
| B | `migreg` | its zero-epoch control (that of `lewm`) | +0.078 (11 / 1) | -0.103 (0 / 5) | +0.008 (4 / 0) | +0.021 (15 / 6) |
| B | `apjepa` | its zero-epoch control | +0.006 (6 / 6) | +0.008 (3 / 2) | +0.015 (4 / 0) | +0.008 (13 / 8) |
| B | `phasejepa` | its zero-epoch control | -0.026 (4 / 8) | +0.283 (5 / 0) | +0.000 (1 / 3) | +0.053 (10 / 11) |
| B | `phasejepa [paper]` | its zero-epoch control | -0.035 (4 / 8) | +0.098 (5 / 0) | -0.000 (1 / 3) | +0.004 (10 / 11) |
| B | `lejepa` | its zero-epoch control | +0.046 (11 / 1) | +0.028 (2 / 3) | +0.003 (3 / 1) | +0.033 (16 / 5) |
| C | `rewm` | `lewm`, trained | -0.011 (1 / 11) | -0.020 (0 / 5) | +0.017 (3 / 1) | -0.008 (4 / 17) |
| C | `migreg` | `lewm`, trained | +0.012 (10 / 2) | -0.035 (1 / 4) | +0.015 (4 / 0) | +0.001 (15 / 6) |
| C | `apjepa` | `lewm`, trained | -0.016 (2 / 10) | +0.288 (5 / 0) | +0.032 (4 / 0) | +0.066 (11 / 10) |
| C | `phasejepa` | `lewm`, trained | -0.077 (2 / 10) | +0.387 (5 / 0) | -0.012 (1 / 3) | +0.046 (8 / 13) |
| C | `phasejepa [paper]` | `lewm`, trained | -0.072 (2 / 10) | +0.200 (5 / 0) | -0.012 (1 / 3) | +0.004 (8 / 13) |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | +0.005 (6 / 6) | -0.187 (1 / 4) | -0.000 (3 / 1) | -0.042 (10 / 11) |

#### Not tested: mean VUS-PR of `pred` on all 21 series with each seed

| reading | version | run | seed 42 | seed 0 | seed 1 | largest difference between seeds |
|---|---|---|---|---|---|---|
| unit | lejepa | trained | 0.122 | 0.122 | 0.120 | 0.002 |
| unit | lejepa | zero epochs | 0.093 | 0.087 | 0.088 | 0.006 |
| unit | lewm | trained | 0.120 | 0.099 | 0.104 | 0.020 |
| unit | lewm | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | rewm | trained | 0.098 | 0.094 | 0.091 | 0.007 |
| unit | rewm | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | migreg | trained | 0.104 | 0.100 | 0.107 | 0.007 |
| unit | migreg | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | apjepa | trained | 0.169 | 0.168 | 0.171 | 0.003 |
| unit | apjepa | zero epochs | 0.169 | 0.167 | 0.156 | 0.013 |
| unit | phasejepa | trained | 0.169 | 0.170 | 0.174 | 0.004 |
| unit | phasejepa | zero epochs | 0.091 | 0.095 | 0.096 | 0.005 |
| unit | phasejepa [paper] | trained | 0.113 | 0.129 | 0.120 | 0.016 |
| unit | phasejepa [paper] | zero epochs | 0.096 | 0.100 | 0.097 | 0.004 |
| shipped | lejepa | trained | 0.173 | 0.170 | 0.168 | 0.005 |
| shipped | lejepa | zero epochs | 0.142 | 0.136 | 0.132 | 0.010 |
| shipped | lewm | trained | 0.175 | 0.167 | 0.162 | 0.013 |
| shipped | lewm | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | rewm | trained | 0.158 | 0.164 | 0.158 | 0.007 |
| shipped | rewm | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | migreg | trained | 0.166 | 0.171 | 0.171 | 0.005 |
| shipped | migreg | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | apjepa | trained | 0.235 | 0.233 | 0.233 | 0.002 |
| shipped | apjepa | zero epochs | 0.227 | 0.230 | 0.221 | 0.009 |
| shipped | phasejepa | trained | 0.212 | 0.212 | 0.217 | 0.005 |
| shipped | phasejepa | zero epochs | 0.158 | 0.160 | 0.165 | 0.007 |
| shipped | phasejepa [paper] | trained | 0.164 | 0.179 | 0.173 | 0.015 |
| shipped | phasejepa [paper] | zero epochs | 0.166 | 0.169 | 0.170 | 0.004 |

#### Not tested: the nine measures of TSB-AD, reading unit: trained, `pred`, all 21 series, mean of three seeds

| version | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.121 | 0.801 | 0.163 | 0.816 | 0.255 | 0.470 | 0.304 | 0.253 | 0.741 |
| lewm | 0.108 | 0.803 | 0.173 | 0.809 | 0.240 | 0.503 | 0.357 | 0.254 | 0.734 |
| rewm | 0.094 | 0.784 | 0.155 | 0.796 | 0.225 | 0.500 | 0.344 | 0.232 | 0.728 |
| migreg | 0.103 | 0.804 | 0.184 | 0.813 | 0.245 | 0.520 | 0.383 | 0.263 | 0.735 |
| apjepa | 0.169 | 0.820 | 0.196 | 0.814 | 0.278 | 0.512 | 0.359 | 0.216 | 0.739 |
| phasejepa | 0.171 | 0.729 | 0.225 | 0.746 | 0.301 | 0.509 | 0.362 | 0.200 | 0.717 |
| phasejepa [paper] | 0.121 | 0.701 | 0.197 | 0.740 | 0.273 | 0.504 | 0.362 | 0.260 | 0.717 |

#### Not tested: the nine measures of TSB-AD, reading shipped: trained, `pred`, all 21 series, mean of three seeds

| version | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.170 | 0.825 | 0.247 | 0.838 | 0.321 | 0.496 | 0.362 | 0.238 | 0.700 |
| lewm | 0.168 | 0.819 | 0.266 | 0.824 | 0.337 | 0.497 | 0.382 | 0.253 | 0.708 |
| rewm | 0.160 | 0.808 | 0.257 | 0.819 | 0.332 | 0.497 | 0.381 | 0.247 | 0.704 |
| migreg | 0.169 | 0.826 | 0.273 | 0.833 | 0.344 | 0.500 | 0.389 | 0.258 | 0.711 |
| apjepa | 0.234 | 0.847 | 0.288 | 0.841 | 0.359 | 0.507 | 0.384 | 0.237 | 0.700 |
| phasejepa | 0.214 | 0.763 | 0.305 | 0.791 | 0.390 | 0.490 | 0.383 | 0.265 | 0.694 |
| phasejepa [paper] | 0.172 | 0.735 | 0.287 | 0.778 | 0.377 | 0.498 | 0.389 | 0.283 | 0.694 |

#### Not tested: every series, reading unit: VUS-PR of trained `pred`, mean of three seeds

| series | anomalous, % | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | PyOD `KNN` |
|---|---|---|---|---|---|---|---|---|---|
| ASD, 1 | 3.4 | 0.049 | 0.059 | 0.055 | 0.076 | 0.049 | 0.037 | 0.041 | 0.092 |
| ASD, 2 | 0.4 | 0.168 | 0.193 | 0.167 | 0.222 | 0.155 | 0.083 | 0.103 | 0.225 |
| ASD, 3 | 1.1 | 0.019 | 0.020 | 0.020 | 0.020 | 0.018 | 0.029 | 0.025 | 0.087 |
| ASD, 4 | 1.2 | 0.032 | 0.044 | 0.030 | 0.054 | 0.027 | 0.025 | 0.021 | 0.093 |
| ASD, 5 | 0.6 | 0.154 | 0.165 | 0.138 | 0.155 | 0.082 | 0.025 | 0.031 | 0.071 |
| ASD, 6 | 1.5 | 0.100 | 0.148 | 0.133 | 0.179 | 0.115 | 0.035 | 0.029 | 0.142 |
| ASD, 7 | 0.7 | 0.022 | 0.059 | 0.045 | 0.081 | 0.059 | 0.028 | 0.027 | 0.060 |
| ASD, 8 | 1.5 | 0.100 | 0.035 | 0.030 | 0.040 | 0.050 | 0.077 | 0.087 | 0.194 |
| ASD, 9 | 2.3 | 0.223 | 0.168 | 0.152 | 0.195 | 0.164 | 0.073 | 0.118 | 0.159 |
| ASD, 10 | 2.9 | 0.118 | 0.171 | 0.151 | 0.148 | 0.109 | 0.045 | 0.037 | 0.214 |
| ASD, 11 | 1.9 | 0.105 | 0.139 | 0.128 | 0.142 | 0.101 | 0.044 | 0.035 | 0.315 |
| ASD, 12 | 1.1 | 0.146 | 0.210 | 0.195 | 0.219 | 0.186 | 0.047 | 0.049 | 0.145 |
| HAI 21.03, 1 | 0.4 | 0.167 | 0.076 | 0.061 | 0.044 | 0.280 | 0.440 | 0.226 | 0.239 |
| HAI 21.03, 2 | 1.6 | 0.253 | 0.162 | 0.122 | 0.105 | 0.320 | 0.398 | 0.402 | 0.364 |
| HAI 21.03, 3 | 0.7 | 0.099 | 0.099 | 0.099 | 0.101 | 0.454 | 0.547 | 0.255 | 0.278 |
| HAI 21.03, 4 | 0.8 | 0.388 | 0.112 | 0.100 | 0.103 | 0.530 | 0.611 | 0.497 | 0.154 |
| HAI 21.03, 5 | 1.1 | 0.191 | 0.166 | 0.138 | 0.086 | 0.467 | 0.544 | 0.236 | 0.184 |
| HAI 22.04, 1 | 0.5 | 0.016 | 0.025 | 0.022 | 0.018 | 0.034 | 0.066 | 0.015 | 0.024 |
| HAI 22.04, 2 | 1.6 | 0.048 | 0.051 | 0.052 | 0.057 | 0.049 | 0.078 | 0.053 | 0.052 |
| HAI 22.04, 3 | 2.4 | 0.078 | 0.093 | 0.073 | 0.065 | 0.169 | 0.183 | 0.151 | 0.123 |
| HAI 22.04, 4 | 1.9 | 0.068 | 0.068 | 0.068 | 0.061 | 0.138 | 0.178 | 0.099 | 0.101 |

#### Not tested: every series, reading shipped: VUS-PR of trained `pred`, mean of three seeds

| series | anomalous, % | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | PyOD `KNN` |
|---|---|---|---|---|---|---|---|---|---|
| ASD, 1 | 3.4 | 0.049 | 0.059 | 0.055 | 0.076 | 0.049 | 0.037 | 0.041 | 0.092 |
| ASD, 2 | 0.4 | 0.168 | 0.193 | 0.167 | 0.222 | 0.155 | 0.083 | 0.103 | 0.225 |
| ASD, 3 | 1.1 | 0.019 | 0.020 | 0.020 | 0.020 | 0.018 | 0.029 | 0.025 | 0.087 |
| ASD, 4 | 1.2 | 0.063 | 0.091 | 0.076 | 0.108 | 0.067 | 0.088 | 0.081 | 0.093 |
| ASD, 5 | 0.6 | 0.154 | 0.165 | 0.138 | 0.155 | 0.082 | 0.025 | 0.031 | 0.071 |
| ASD, 6 | 1.5 | 0.137 | 0.200 | 0.185 | 0.228 | 0.198 | 0.050 | 0.044 | 0.142 |
| ASD, 7 | 0.7 | 0.072 | 0.161 | 0.143 | 0.211 | 0.156 | 0.157 | 0.152 | 0.060 |
| ASD, 8 | 1.5 | 0.317 | 0.300 | 0.302 | 0.305 | 0.364 | 0.428 | 0.437 | 0.194 |
| ASD, 9 | 2.3 | 0.673 | 0.729 | 0.728 | 0.733 | 0.746 | 0.570 | 0.619 | 0.159 |
| ASD, 10 | 2.9 | 0.148 | 0.220 | 0.205 | 0.195 | 0.144 | 0.063 | 0.057 | 0.214 |
| ASD, 11 | 1.9 | 0.146 | 0.179 | 0.177 | 0.179 | 0.150 | 0.084 | 0.072 | 0.315 |
| ASD, 12 | 1.1 | 0.251 | 0.349 | 0.336 | 0.373 | 0.349 | 0.129 | 0.136 | 0.145 |
| HAI 21.03, 1 | 0.4 | 0.169 | 0.079 | 0.063 | 0.046 | 0.292 | 0.454 | 0.227 | 0.239 |
| HAI 21.03, 2 | 1.6 | 0.255 | 0.165 | 0.124 | 0.107 | 0.322 | 0.401 | 0.404 | 0.364 |
| HAI 21.03, 3 | 0.7 | 0.106 | 0.109 | 0.108 | 0.116 | 0.461 | 0.557 | 0.267 | 0.278 |
| HAI 21.03, 4 | 0.8 | 0.395 | 0.117 | 0.104 | 0.103 | 0.536 | 0.612 | 0.501 | 0.154 |
| HAI 21.03, 5 | 1.1 | 0.195 | 0.171 | 0.143 | 0.094 | 0.471 | 0.550 | 0.241 | 0.184 |
| HAI 22.04, 1 | 0.5 | 0.015 | 0.013 | 0.014 | 0.013 | 0.014 | 0.014 | 0.014 | 0.024 |
| HAI 22.04, 2 | 1.6 | 0.054 | 0.047 | 0.047 | 0.048 | 0.062 | 0.046 | 0.046 | 0.052 |
| HAI 22.04, 3 | 2.4 | 0.134 | 0.083 | 0.152 | 0.137 | 0.164 | 0.070 | 0.070 | 0.123 |
| HAI 22.04, 4 | 1.9 | 0.055 | 0.078 | 0.076 | 0.081 | 0.109 | 0.044 | 0.044 | 0.101 |

#### Not tested: the two readings on every HAI series: VUS-PR of trained `pred`, shipped / unit, mean of three seeds

| series | channels constant in the prefix | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] |
|---|---|---|---|---|---|---|---|---|
| HAI 21.03, 1 | 21 | 0.169 / 0.167 | 0.079 / 0.076 | 0.063 / 0.061 | 0.046 / 0.044 | 0.292 / 0.280 | 0.454 / 0.440 | 0.227 / 0.226 |
| HAI 21.03, 2 | 21 | 0.255 / 0.253 | 0.165 / 0.162 | 0.124 / 0.122 | 0.107 / 0.105 | 0.322 / 0.320 | 0.401 / 0.398 | 0.404 / 0.402 |
| HAI 21.03, 3 | 21 | 0.106 / 0.099 | 0.109 / 0.099 | 0.108 / 0.099 | 0.116 / 0.101 | 0.461 / 0.454 | 0.557 / 0.547 | 0.267 / 0.255 |
| HAI 21.03, 4 | 21 | 0.395 / 0.388 | 0.117 / 0.112 | 0.104 / 0.100 | 0.103 / 0.103 | 0.536 / 0.530 | 0.612 / 0.611 | 0.501 / 0.497 |
| HAI 21.03, 5 | 21 | 0.195 / 0.191 | 0.171 / 0.166 | 0.143 / 0.138 | 0.094 / 0.086 | 0.471 / 0.467 | 0.550 / 0.544 | 0.241 / 0.236 |
| HAI 22.04, 1 | 27 | 0.015 / 0.016 | 0.013 / 0.025 | 0.014 / 0.022 | 0.013 / 0.018 | 0.014 / 0.034 | 0.014 / 0.066 | 0.014 / 0.015 |
| HAI 22.04, 2 | 27 | 0.054 / 0.048 | 0.047 / 0.051 | 0.047 / 0.052 | 0.048 / 0.057 | 0.062 / 0.049 | 0.046 / 0.078 | 0.046 / 0.053 |
| HAI 22.04, 3 | 27 | 0.134 / 0.078 | 0.083 / 0.093 | 0.152 / 0.073 | 0.137 / 0.065 | 0.164 / 0.169 | 0.070 / 0.183 | 0.070 / 0.151 |
| HAI 22.04, 4 | 27 | 0.055 / 0.068 | 0.078 / 0.068 | 0.076 / 0.068 | 0.081 / 0.061 | 0.109 / 0.138 | 0.044 / 0.178 | 0.044 / 0.099 |

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds) and the largest GPU memory, trained runs of the reading unit (shared GPUs and a busy machine, so rough figures)

| version | ASD: fit, s | ASD: score, s | ASD: GPU memory, GB | HAI 21.03: fit, s | HAI 21.03: score, s | HAI 21.03: GPU memory, GB | HAI 22.04: fit, s | HAI 22.04: score, s | HAI 22.04: GPU memory, GB |
|---|---|---|---|---|---|---|---|---|---|
| lejepa | 8.4 | 0.9 | 0.39 | 35.5 | 23.0 | 0.44 | 36.9 | 25.3 | 0.45 |
| lewm | 5.0 | 0.5 | 0.13 | 24.5 | 18.9 | 0.19 | 23.6 | 21.7 | 0.20 |
| rewm | 7.5 | 0.5 | 0.14 | 29.2 | 15.6 | 0.19 | 29.8 | 21.8 | 0.20 |
| migreg | 6.4 | 0.5 | 0.13 | 31.6 | 15.4 | 0.19 | 42.7 | 23.0 | 0.20 |
| apjepa | 4.0 | 0.4 | 0.10 | 19.0 | 15.3 | 0.19 | 20.9 | 22.1 | 0.20 |
| phasejepa | 5.1 | 0.8 | 0.46 | 27.1 | 33.3 | 0.50 | 28.6 | 38.0 | 0.51 |
| phasejepa [paper] | 6.0 | 0.8 | 0.46 | 29.1 | 36.0 | 0.50 | 32.7 | 40.0 | 0.51 |
