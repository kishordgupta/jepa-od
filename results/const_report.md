# Three rules for a channel that is constant in the training data

*Added 2026-12-25.* `TSJEPAOD` divides every channel by its standard deviation in the training data plus 1e-8, as the deep detectors of PyOD do, so a channel that has one value in all of the training data and another value later is multiplied by 1e8. Section 7.9 (finding 8) and Section 7.26 (finding 7) found that this decides results on real multivariate data in both directions. The library now has a setting for such channels, `constant_channels`, and this section tests its three values against each other: **amplify**, the rule of before and still the default; **unit**, which divides such a channel by 1; and **alarm**, which divides it by 1 and raises every scoring window that holds a row in which such a channel has another value than in training by a fixed amount, the spread of the scores of the training data, a timestamp getting the share of the windows over it that were raised.

**Setup.** The plan is `results/const_plan.md`, committed with the setting, the runner and the queue before any detector was run with the setting on a benchmark series (commit de44154); the script that computes the tests was committed before any measure was read (commit dcd9ae5). The series are those of the study on which the three rules can differ: the 71 multivariate series of TSB-AD in which a channel that is constant in the training prefix has another value later (63 of the evaluation list and 8 of the tuning list, from six source datasets; `benchmarks/prepare_const_list.py`), and the 21 series of ASD and HAI of Section 7.26, of which 17 have such a channel. The versions are the default version `lejepa`, `lewm`, `apjepa` and `phasejepa`, trained with the class defaults, seeds 42, 0 and 1: 48 runs. One run fits the detector with `constant_channels='alarm'` and saves the `pred` score of the three rules for that one fitted network (`bench_tsb.py --const-readings`), so the rules are compared on the same weights. The 16 tests are, for each version, alarm against unit and alarm against amplify, on the 71 series and on the 21 series; VUS-PR of `pred`, the value of a series being its mean over the three seeds, two-sided Wilcoxon signed-rank test, one Holm correction.

**This is not a test on new data, and the plan says so.** The form of the alarm was chosen in an exploratory check on stored scores (`benchmarks/diag_const_alarm.py`, `results/const/explore/`), on the 63 series of the evaluation list for the default version and on the 21 series of ASD and HAI. An alarm on the rows in which such a channel has another value was tried first and recovered little of what amplify gains; the alarm on whole windows was tried after that. Only the eight series of the tuning list had no part in it. What this section adds to that check is the rule as the library computes it, four versions and three seeds on TSB-AD, tests fixed before the runs, and a rule, fixed before the runs, for what the result means for the default.

All 48 runs have every series, none failed and no score is outside the finite numbers (16 minutes for the queue). Before the queue, one series of each source was run with a comparison against the class: the saved score with the alarm is the `decision_function` of the class to the last digit.

**Findings.**

1. **The alarm is ahead of dividing by 1 in all eight tests.** On the 71 series of TSB-AD the means are 0.382 against 0.305 for the default version, 0.381 against 0.321 for `lewm`, 0.398 against 0.321 for `apjepa` and 0.391 against 0.322 for `phasejepa`; on the 21 series of ASD and HAI 0.189 against 0.121, 0.168 against 0.108, 0.261 against 0.169 and 0.234 against 0.171 (Holm p at most 0.007). On ASD and HAI the alarm is below unit on no series, for any version. On TSB-AD it is not uniform: for the default version the alarm is better than unit on 39 of the 71 series and worse on 23.
2. **Against the rule of before, the alarm is ahead for two versions on TSB-AD and not separated in the other six tests; it is behind in none.** On the 71 series the default version has 0.382 with the alarm and 0.334 with amplify (better on 43 series, worse on 23, Holm p 0.006), and `apjepa` 0.398 against 0.361 (Holm p 0.013). For both, the bootstrap interval of the difference of the means reaches zero (−0.001 to +0.094 and −0.009 to +0.082): the test is one of ranks, and the difference of the means is carried by a part of the series. `lewm` (0.381 against 0.372) and `phasejepa` (0.391 against 0.386) are not separated. On the 21 series of ASD and HAI no version is separated: +0.019 for the default version (better on 13, worse on 4; p 0.04 before the correction), +0.000 for `lewm`, +0.028 for `apjepa`, +0.020 for `phasejepa`.
3. **On TSB-AD the lead over the rule of before is one source dataset, SMAP** (no tests). On its 21 series the default version has 0.374 with the alarm, 0.224 with amplify and 0.154 with unit; `apjepa` 0.384, 0.280 and 0.179. Without SMAP the alarm is 0.004 above amplify for the default version and for `lewm`, 0.010 above it for `apjepa` and 0.010 below it for `phasejepa`. On MSL the alarm is below amplify for all four versions (0.342 against 0.398 for the default version, 0.363 against 0.452 for `phasejepa`) and above unit (0.287). On SMD the alarm and unit are level and above amplify for all four versions (0.492 and 0.493 against 0.448 for the default version), on OPPORTUNITY for three of them. On Exathlon the three rules give the same scores to three decimals.
4. **The eight series that had no part in the design** (the tuning list; no test). The alarm is above amplify for three versions, 0.427 against 0.389 for the default version, 0.483 against 0.441 for `lewm` and 0.415 against 0.388 for `apjepa`, and below it for `phasejepa`, 0.414 against 0.487. It is above unit for all four.
5. **ASD and HAI, dataset by dataset** (no tests). On ASD the alarm keeps what amplify gains over unit: alarm, amplify and unit have 0.216, 0.183 and 0.103 for the default version and 0.222, 0.222 and 0.118 for `lewm`; for `phasejepa` the alarm keeps most of it (0.122, 0.145 and 0.045). On HAI 21.03 it is above both other rules for `apjepa` (0.509 against 0.416 and 0.410) and `phasejepa` (0.585 against 0.515 and 0.508), on all five recordings; for `lewm` it is 0.003 below amplify, on all five. On HAI 22.04, where such channels have another value in every row, the alarm raises every row after the prefix by the same amount, so it orders those rows as unit does: `phasejepa` has 0.132 (unit 0.126), where amplify leaves 0.044, and the default version has 0.052, where amplify has 0.064 through one recording.
6. **The library computes what the check computed, and the other two readings are the stored runs.** For the default version with seed 42 on the 63 series of the evaluation list, the alarm of the library has 0.372, as in the check; the largest difference of a series is 0.008. On ASD the two agree to 0.0001. The readings amplify and unit of these runs, which come from a network fitted with such channels at zero, have the means of the stored runs of Sections 7.9, 7.12, 7.25 and 7.26, which were fitted with the default rule, to three decimals for every version; the largest difference of a series is 0.007.
7. **Seeds and measures** (no tests). The mean of a rule on the 71 series moves by at most 0.010 between the three seeds, and the order of the three rules is the same for every seed and version there. For the default version the alarm has the highest mean of the three rules on all nine measures of TSB-AD on the 71 series, and on seven of nine on ASD and HAI (VUS-ROC and AUC-ROC are 0.005 and 0.002 below amplify).
8. **The rule of the plan.** The plan fixed four conditions under which the alarm is recommended as the default, and all four hold: for the default version the alarm is ahead of unit and not behind amplify on the 71 series, with a mean above that of amplify; its mean is above that of amplify on ASD and HAI; without any one source dataset its mean on TSB-AD is not more than 0.010 below that of amplify (the smallest difference is +0.004, without SMAP); and for none of the other three versions is it behind amplify in a test.

**What this means.**

* The alarm does what it was built for on these series. Where a change of such a channel marks an anomaly it keeps the gain of the factor 1e8 (ASD) or does better (SMAP, HAI 21.03 for two versions), and where the channel has another value for good it leaves the score of the network as it is (HAI 22.04, SMD, OPPORTUNITY) instead of replacing it. Dividing by 1 alone loses on every group of series.
* By the rule that was fixed before the runs, the alarm is the recommended default for a detector that scores with `pred`; the addendum below reads the rule again with the score `multiscale`, where it does not hold. The default of the library is unchanged: the plan left that out, because a change would move the default score of every version on 71 of the 200 multivariate series of TSB-AD and on 17 of the 21 series of ASD and HAI, so the tables of Sections 7.12 and 7.26 would have to be run again.
* What speaks for waiting with it: the series are those the rule was designed on, except eight; the lead over the rule of before on TSB-AD is SMAP, and without SMAP the two are level; on MSL the rule of before is better for all four versions, and for `phasejepa` it is better on ASD and on the tuning list as well.
* The limits: four of the 47 versions; the default score only, the other scores get the same alarm in the library and were not run; one size of the alarm and one length of its window, neither varied; multivariate series only. For the default version on the whole multivariate evaluation list with seed 42, the mean would be 0.366 with the alarm in place of 0.351 with the rule of before and 0.340 with unit.

**Addendum of 2026-12-25: the same test with the score `multiscale`.** On the day of this test the default score of `TSJEPAOD` in the library's main branch became `multiscale`, the mean of the scores `embed` and `window` after standardising (Sections 7.15 to 7.17); it was `pred`. The alarm was designed on `pred` and tested above with `pred` only, and the library adds the same alarm to every score, with the spread of the training scores of the score that is fitted as its size. The addendum of the plan, committed before any run with the setting and another score than `pred` (commit a6c4c2c; the change of the table script before any of these measures was read, commit 54df501), repeats the test with `multiscale`: the same four versions, three seeds and series, 48 runs that fit `TSJEPAOD(score='multiscale', constant_channels='alarm')` and save the three readings of `multiscale` for the one fitted network, and 16 tests with a Holm correction of their own. Nothing about the alarm was chosen on `multiscale`. All 48 runs have every series, none failed and no score is outside the finite numbers (25 minutes for the queue); in the check before the queue the saved score with the alarm was the `decision_function` of the class.

**Findings of the addendum.**

9. **With `multiscale` the alarm is not separated from the rule of before in any of the eight tests, and on TSB-AD its mean is slightly lower.** On the 71 series the default version has 0.406 with the alarm and 0.412 with amplify (better on 33 series, worse on 36), `lewm` 0.404 and 0.408, `apjepa` 0.403 and 0.406, `phasejepa` 0.411 and 0.423. On the 21 series of ASD and HAI the alarm is 0.025 above amplify for the default version (0.215 against 0.190; p 0.04 before the correction), 0.012 above it for `lewm` and for `apjepa` and 0.002 below it for `phasejepa`. It is behind in no test.
10. **Against dividing by 1 the alarm is ahead for two versions on TSB-AD and not separated in the other six tests.** `lewm` has 0.404 against 0.356 and `apjepa` 0.403 against 0.353 (Holm p 0.010 and 0.012). The default version has 0.406 against 0.375 (p 0.010 before the correction, 0.14 after) and `phasejepa` 0.411 against 0.357. On ASD and HAI the differences are +0.020 to +0.039 and no test separates them: with `multiscale` the alarm is below unit on four to six of the 17 series with such a channel, where with `pred` it was below unit on none.
11. **The lead that the alarm had on SMAP with `pred` is not there with `multiscale`, because amplify is as high** (no tests). For the default version on the 21 series of SMAP, amplify, unit and alarm have 0.483, 0.370 and 0.475; with `pred` they had 0.224, 0.154 and 0.374. On MSL the alarm adds little to unit (0.362 and 0.361 for the default version, at most 0.022 for the others) and amplify is far above both (0.489), for all four versions. On SMD and OPPORTUNITY unit and the alarm are level and above amplify (SMD: 0.451 and 0.450 against 0.379), again for all four. The source datasets pull in opposite directions: without SMD the alarm is 0.034 below amplify for the default version, without MSL 0.030 above it. On the eight series of the tuning list amplify is the highest for all four versions (0.506 against 0.483 with the alarm for the default version).
12. **ASD and HAI** (no tests). On ASD the alarm has the highest mean for all four versions (default version: 0.252 against 0.207 with amplify and 0.192 with unit), though for the default version unit is the best of the three on three of the eight servers with such a channel. On HAI 21.03 the three rules agree to 0.002 for every version: the gain of the alarm for `apjepa` and `phasejepa` with `pred` (finding 5) is a gain of that score. On HAI 22.04 the rule of before does not spoil `multiscale` as it spoils `pred`: the default version has 0.080 with all three rules, and `phasejepa` has 0.141 with amplify against 0.096 with the other two.
13. **The two scores** (no tests). For the default version `multiscale` is above `pred` under each of the three rules, on the 71 series (0.412, 0.375 and 0.406 against 0.334, 0.305 and 0.382 for amplify, unit and alarm) and on ASD and HAI (0.190, 0.181 and 0.215 against 0.170, 0.121 and 0.189). The readings amplify and unit of these runs have the means of the stored runs with `multiscale`, which exist for the default version with seed 42, to three decimals.
14. **The rule of the plan does not hold with `multiscale`.** Two of its four conditions fail for the default version: the alarm is not ahead of unit on the 71 series after the correction, and without SMD its mean is 0.034 below that of amplify, more than the 0.010 the plan allows. So for a detector that scores with `multiscale` the rule of before stays the default.

**What the addendum means.**

* The case for the alarm as the default rule was a case for the score `pred`. With the score the library now has by default, the alarm is level with the rule of before on TSB-AD and no test separates the two anywhere, so the default rule stays `'amplify'`, as the plan's own rule says.
* Dividing by 1 alone is the lowest of the three on TSB-AD with either score.
* The setting stays useful as an option: with `score='pred'` the alarm is the better rule on these series (findings 1 to 8), and on the servers of ASD it has the highest mean with either score.
* The same limits apply: series that the alarm was designed on, four of the 47 versions, one size of the alarm, multivariate series only. The scores `embed`, `window` and `combined` on their own were not tested.

Runs read: 48 of 48; missing: 0; series with an error: 0; score vectors with a value that is not finite: 0.

#### The 16 planned tests: VUS-PR of `pred`, the three rules on the one fitted network, the value of a series being its mean over the seeds 42, 0 and 1; two-sided Wilcoxon signed-rank over series, Holm over the 16

| test | version | A | B | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.382 / 0.305 | +0.077 [+0.039, +0.120] | 39 / 23 | <0.001 | 0.007 | ahead |
| 2 | `lejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.382 / 0.334 | +0.047 [-0.001, +0.094] | 43 / 23 | <0.001 | 0.006 | ahead |
| 3 | `lewm` | alarm | unit | the 71 series of TSB-AD-M | 0.381 / 0.321 | +0.060 [+0.030, +0.094] | 41 / 25 | <0.001 | 0.005 | ahead |
| 4 | `lewm` | alarm | amplify | the 71 series of TSB-AD-M | 0.381 / 0.372 | +0.009 [-0.045, +0.059] | 44 / 26 | 0.048 | 0.197 | not separated |
| 5 | `apjepa` | alarm | unit | the 71 series of TSB-AD-M | 0.398 / 0.321 | +0.078 [+0.041, +0.119] | 47 / 22 | <0.001 | 0.004 | ahead |
| 6 | `apjepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.398 / 0.361 | +0.038 [-0.009, +0.082] | 48 / 23 | 0.002 | 0.013 | ahead |
| 7 | `phasejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.391 / 0.322 | +0.069 [+0.033, +0.110] | 46 / 18 | <0.001 | <0.001 | ahead |
| 8 | `phasejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.391 / 0.386 | +0.005 [-0.049, +0.056] | 43 / 26 | 0.078 | 0.235 | not separated |
| 9 | `lejepa` | alarm | unit | the 21 series of ASD and HAI | 0.189 / 0.121 | +0.068 [+0.024, +0.124] | 15 / 1 | <0.001 | 0.006 | ahead |
| 10 | `lejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.189 / 0.170 | +0.019 [+0.002, +0.042] | 13 / 4 | 0.039 | 0.197 | not separated |
| 11 | `lewm` | alarm | unit | the 21 series of ASD and HAI | 0.168 / 0.108 | +0.060 [+0.016, +0.120] | 17 / 0 | <0.001 | 0.004 | ahead |
| 12 | `lewm` | alarm | amplify | the 21 series of ASD and HAI | 0.168 / 0.168 | +0.000 [-0.008, +0.010] | 7 / 10 | 0.831 | 0.831 | not separated |
| 13 | `apjepa` | alarm | unit | the 21 series of ASD and HAI | 0.261 / 0.169 | +0.092 [+0.046, +0.147] | 17 / 0 | <0.001 | 0.004 | ahead |
| 14 | `apjepa` | alarm | amplify | the 21 series of ASD and HAI | 0.261 / 0.234 | +0.028 [+0.002, +0.055] | 13 / 4 | 0.022 | 0.130 | not separated |
| 15 | `phasejepa` | alarm | unit | the 21 series of ASD and HAI | 0.234 / 0.171 | +0.063 [+0.030, +0.103] | 17 / 0 | <0.001 | 0.004 | ahead |
| 16 | `phasejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.234 / 0.214 | +0.020 [-0.011, +0.050] | 11 / 6 | 0.177 | 0.355 | not separated |

#### The rule of the plan for the default: the alarm is recommended only if all four hold

|  | condition | found | holds |
|---|---|---|---|
| 1 | On the 71 series of TSB-AD-M, default version: alarm ahead of unit after the correction, its mean not below that of amplify, not behind amplify after the correction | against unit: ahead (+0.077, Holm p 0.007); against amplify: +0.047, ahead (Holm p 0.006) | yes |
| 2 | On the 21 series of ASD and HAI, default version: mean of alarm not below that of amplify, not behind amplify after the correction | against amplify: +0.019, not separated (Holm p 0.197) | yes |
| 3 | Without any one source dataset of TSB-AD-M, default version: mean of alarm not more than 0.010 below that of amplify | smallest difference +0.004, without SMAP | yes |
| 4 | For none of `lewm`, `apjepa` and `phasejepa` is alarm behind amplify after the correction, on either group of series | behind: none | yes |

All four hold: by the rule of the plan the alarm is recommended as the default.

#### Not tested: mean VUS-PR of `pred`, amplify / unit / alarm, mean of the three seeds

| version | TSB-AD-M, 71 | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | ASD and HAI, 21 |
|---|---|---|---|---|---|
| lejepa | 0.334 / 0.305 / 0.382 | 0.183 / 0.103 / 0.216 | 0.224 / 0.220 / 0.235 | 0.064 / 0.052 / 0.052 | 0.170 / 0.121 / 0.189 |
| lewm | 0.372 / 0.321 / 0.381 | 0.222 / 0.118 / 0.222 | 0.128 / 0.123 / 0.125 | 0.055 / 0.059 / 0.059 | 0.168 / 0.108 / 0.168 |
| apjepa | 0.361 / 0.321 / 0.398 | 0.206 / 0.093 / 0.212 | 0.416 / 0.410 / 0.509 | 0.088 / 0.097 / 0.101 | 0.234 / 0.169 / 0.261 |
| phasejepa | 0.386 / 0.322 / 0.391 | 0.145 / 0.045 / 0.122 | 0.515 / 0.508 / 0.585 | 0.044 / 0.126 / 0.132 | 0.214 / 0.171 / 0.234 |

#### Not tested: the differences of the means and the number of series on which a rule is better, and on which it is the best of the three alone

| version | series | alarm − unit | alarm / unit better | alarm − amplify | alarm / amplify better | unit − amplify | unit / amplify better | best alone: amplify / unit / alarm |
|---|---|---|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | +0.077 | 39 / 23 | +0.047 | 43 / 23 | -0.030 | 28 / 37 | 18 / 17 / 27 |
| lejepa | ASD (12) | +0.113 | 8 / 0 | +0.033 | 7 / 1 | -0.080 | 0 / 8 | 1 / 0 / 7 |
| lejepa | HAI 21.03 (5) | +0.015 | 5 / 0 | +0.011 | 4 / 1 | -0.004 | 0 / 5 | 1 / 0 / 4 |
| lejepa | HAI 22.04 (4) | +0.000 | 2 / 1 | -0.012 | 2 / 2 | -0.012 | 2 / 2 | 2 / 0 / 2 |
| lejepa | ASD and HAI, 21 | +0.068 | 15 / 1 | +0.019 | 13 / 4 | -0.049 | 2 / 15 | 4 / 0 / 13 |
| lewm | TSB-AD-M, 71 | +0.060 | 41 / 25 | +0.009 | 44 / 26 | -0.051 | 32 / 37 | 20 / 23 / 23 |
| lewm | ASD (12) | +0.105 | 8 / 0 | +0.000 | 4 / 4 | -0.105 | 0 / 8 | 4 / 0 / 4 |
| lewm | HAI 21.03 (5) | +0.002 | 5 / 0 | -0.003 | 0 / 5 | -0.005 | 0 / 5 | 5 / 0 / 0 |
| lewm | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.004 | 3 / 1 | +0.004 | 3 / 1 | 1 / 0 / 3 |
| lewm | ASD and HAI, 21 | +0.060 | 17 / 0 | +0.000 | 7 / 10 | -0.060 | 3 / 14 | 10 / 0 / 7 |
| apjepa | TSB-AD-M, 71 | +0.078 | 47 / 22 | +0.038 | 48 / 23 | -0.040 | 28 / 35 | 15 / 18 / 35 |
| apjepa | ASD (12) | +0.119 | 8 / 0 | +0.005 | 5 / 3 | -0.114 | 0 / 8 | 3 / 0 / 5 |
| apjepa | HAI 21.03 (5) | +0.099 | 5 / 0 | +0.093 | 5 / 0 | -0.006 | 0 / 5 | 0 / 0 / 5 |
| apjepa | HAI 22.04 (4) | +0.004 | 4 / 0 | +0.014 | 3 / 1 | +0.010 | 3 / 1 | 1 / 0 / 3 |
| apjepa | ASD and HAI, 21 | +0.092 | 17 / 0 | +0.028 | 13 / 4 | -0.065 | 3 / 14 | 4 / 0 / 13 |
| phasejepa | TSB-AD-M, 71 | +0.069 | 46 / 18 | +0.005 | 43 / 26 | -0.064 | 28 / 35 | 20 / 17 / 28 |
| phasejepa | ASD (12) | +0.076 | 8 / 0 | -0.024 | 2 / 6 | -0.100 | 0 / 8 | 6 / 0 / 2 |
| phasejepa | HAI 21.03 (5) | +0.077 | 5 / 0 | +0.070 | 5 / 0 | -0.007 | 0 / 5 | 0 / 0 / 5 |
| phasejepa | HAI 22.04 (4) | +0.006 | 4 / 0 | +0.089 | 4 / 0 | +0.083 | 4 / 0 | 0 / 0 / 4 |
| phasejepa | ASD and HAI, 21 | +0.063 | 17 / 0 | +0.020 | 11 / 6 | -0.043 | 4 / 13 | 6 / 0 / 11 |

#### Not tested: the 71 series of TSB-AD-M by source dataset and by list: mean VUS-PR of `pred`, amplify / unit / alarm

| series | n | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 5 | 0.485 / 0.485 / 0.485 | 0.486 / 0.486 / 0.486 | 0.498 / 0.498 / 0.498 | 0.493 / 0.493 / 0.493 |
| MSL | 16 | 0.398 / 0.287 / 0.342 | 0.434 / 0.338 / 0.415 | 0.430 / 0.348 / 0.416 | 0.452 / 0.310 / 0.363 |
| OPPORTUNITY | 8 | 0.128 / 0.158 / 0.158 | 0.132 / 0.177 / 0.177 | 0.122 / 0.111 / 0.112 | 0.127 / 0.153 / 0.153 |
| SMAP | 21 | 0.224 / 0.154 / 0.374 | 0.317 / 0.195 / 0.335 | 0.280 / 0.179 / 0.384 | 0.381 / 0.231 / 0.421 |
| SMD | 19 | 0.448 / 0.493 / 0.492 | 0.454 / 0.470 / 0.474 | 0.458 / 0.493 / 0.497 | 0.417 / 0.454 / 0.455 |
| SWaT | 2 | 0.364 / 0.370 / 0.373 | 0.354 / 0.245 / 0.247 | 0.333 / 0.347 / 0.362 | 0.376 / 0.376 / 0.379 |
| evaluation list | 63 | 0.327 / 0.299 / 0.376 | 0.363 / 0.311 / 0.368 | 0.357 / 0.318 / 0.396 | 0.373 / 0.320 / 0.388 |
| tuning list | 8 | 0.389 / 0.350 / 0.427 | 0.441 / 0.401 / 0.483 | 0.388 / 0.339 / 0.415 | 0.487 / 0.339 / 0.414 |

#### Not tested: the 71 series of TSB-AD-M without one source dataset: mean of alarm minus mean of amplify / minus mean of unit

| without | series left | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 66 | +0.051 / +0.083 | +0.009 / +0.064 | +0.041 / +0.083 | +0.005 / +0.074 |
| MSL | 55 | +0.077 / +0.084 | +0.017 / +0.055 | +0.053 / +0.080 | +0.032 / +0.073 |
| OPPORTUNITY | 63 | +0.050 / +0.087 | +0.004 / +0.067 | +0.044 / +0.087 | +0.002 / +0.077 |
| SMAP | 50 | +0.004 / +0.017 | +0.004 / +0.026 | +0.010 / +0.024 | -0.010 / +0.018 |
| SMD | 52 | +0.049 / +0.106 | +0.004 / +0.080 | +0.037 / +0.104 | -0.007 / +0.093 |
| SWaT | 69 | +0.049 / +0.079 | +0.012 / +0.061 | +0.038 / +0.079 | +0.005 / +0.071 |

#### Not tested: the means per seed, amplify / unit / alarm

| version | seed | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|---|
| lejepa | 42 | 0.335 / 0.303 / 0.378 | 0.173 / 0.122 / 0.191 |
| lejepa | 0 | 0.334 / 0.304 / 0.380 | 0.170 / 0.122 / 0.190 |
| lejepa | 1 | 0.335 / 0.308 / 0.387 | 0.168 / 0.120 / 0.188 |
| lewm | 42 | 0.372 / 0.322 / 0.379 | 0.175 / 0.120 / 0.181 |
| lewm | 0 | 0.371 / 0.321 / 0.387 | 0.167 / 0.099 / 0.160 |
| lewm | 1 | 0.373 / 0.319 / 0.377 | 0.162 / 0.104 / 0.164 |
| apjepa | 42 | 0.362 / 0.323 / 0.399 | 0.235 / 0.169 / 0.262 |
| apjepa | 0 | 0.358 / 0.319 / 0.398 | 0.233 / 0.168 / 0.258 |
| apjepa | 1 | 0.362 / 0.319 / 0.399 | 0.233 / 0.171 / 0.265 |
| phasejepa | 42 | 0.384 / 0.321 / 0.390 | 0.212 / 0.169 / 0.228 |
| phasejepa | 0 | 0.387 / 0.321 / 0.391 | 0.212 / 0.170 / 0.235 |
| phasejepa | 1 | 0.387 / 0.324 / 0.392 | 0.217 / 0.174 / 0.239 |

#### Not tested: the nine measures of TSB-AD for the default version, `pred`, amplify / unit / alarm, mean of the three seeds

| measure | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|
| VUS-PR | 0.334 / 0.305 / 0.382 | 0.170 / 0.121 / 0.189 |
| VUS-ROC | 0.724 / 0.712 / 0.767 | 0.825 / 0.801 / 0.820 |
| AUC-PR | 0.350 / 0.306 / 0.377 | 0.248 / 0.163 / 0.278 |
| AUC-ROC | 0.711 / 0.692 / 0.765 | 0.838 / 0.816 / 0.836 |
| Standard-F1 | 0.431 / 0.378 / 0.450 | 0.321 / 0.255 / 0.360 |
| PA-F1 | 0.567 / 0.601 / 0.652 | 0.496 / 0.470 / 0.527 |
| Event-based-F1 | 0.495 / 0.445 / 0.551 | 0.362 / 0.304 / 0.386 |
| R-based-F1 | 0.295 / 0.312 / 0.350 | 0.238 / 0.253 / 0.316 |
| Affiliation-F | 0.800 / 0.798 / 0.839 | 0.700 / 0.741 / 0.755 |

#### Not tested: every series of ASD and HAI: VUS-PR of `pred`, amplify / unit / alarm, mean of three seeds

| series | constant channels with another value later | rows after the prefix in a raised window, % | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|---|
| 001_ASD_id_1_WebService | 0 | 0.0 | 0.049 / 0.049 / 0.049 | 0.059 / 0.059 / 0.059 | 0.049 / 0.049 / 0.049 | 0.037 / 0.037 / 0.037 |
| 002_ASD_id_2_WebService | 0 | 0.0 | 0.168 / 0.168 / 0.168 | 0.193 / 0.193 / 0.193 | 0.155 / 0.155 / 0.155 | 0.083 / 0.083 / 0.083 |
| 003_ASD_id_3_WebService | 0 | 0.0 | 0.019 / 0.019 / 0.019 | 0.020 / 0.020 / 0.020 | 0.018 / 0.018 / 0.018 | 0.029 / 0.029 / 0.029 |
| 004_ASD_id_4_WebService | 1 | 4.8 | 0.063 / 0.032 / 0.099 | 0.091 / 0.044 / 0.112 | 0.067 / 0.027 / 0.096 | 0.088 / 0.025 / 0.070 |
| 005_ASD_id_5_WebService | 0 | 0.0 | 0.154 / 0.154 / 0.154 | 0.165 / 0.165 / 0.165 | 0.082 / 0.082 / 0.082 | 0.025 / 0.025 / 0.025 |
| 006_ASD_id_6_WebService | 1 | 4.6 | 0.137 / 0.100 / 0.167 | 0.200 / 0.148 / 0.167 | 0.198 / 0.115 / 0.205 | 0.050 / 0.035 / 0.045 |
| 007_ASD_id_7_WebService | 1 | 4.8 | 0.072 / 0.022 / 0.118 | 0.161 / 0.059 / 0.156 | 0.156 / 0.059 / 0.162 | 0.157 / 0.028 / 0.102 |
| 008_ASD_id_8_WebService | 1 | 10.6 | 0.317 / 0.100 / 0.377 | 0.300 / 0.035 / 0.311 | 0.364 / 0.050 / 0.351 | 0.428 / 0.077 / 0.347 |
| 009_ASD_id_9_WebService | 1 | 32.8 | 0.673 / 0.223 / 0.674 | 0.729 / 0.168 / 0.682 | 0.746 / 0.164 / 0.616 | 0.570 / 0.073 / 0.385 |
| 010_ASD_id_10_WebService | 1 | 4.8 | 0.148 / 0.118 / 0.129 | 0.220 / 0.171 / 0.200 | 0.144 / 0.109 / 0.127 | 0.063 / 0.045 / 0.057 |
| 011_ASD_id_11_WebService | 1 | 4.8 | 0.146 / 0.105 / 0.190 | 0.179 / 0.139 / 0.182 | 0.150 / 0.101 / 0.193 | 0.084 / 0.044 / 0.095 |
| 012_ASD_id_12_WebService | 1 | 4.6 | 0.251 / 0.146 / 0.449 | 0.349 / 0.210 / 0.423 | 0.349 / 0.186 / 0.486 | 0.129 / 0.047 / 0.184 |
| 013_HAI21_id_1_Facility | 1 | 0.6 | 0.169 / 0.167 / 0.184 | 0.079 / 0.076 / 0.078 | 0.292 / 0.280 / 0.488 | 0.454 / 0.440 / 0.606 |
| 014_HAI21_id_2_Facility | 3 | 1.0 | 0.255 / 0.253 / 0.288 | 0.165 / 0.162 / 0.164 | 0.322 / 0.320 / 0.369 | 0.401 / 0.398 / 0.445 |
| 015_HAI21_id_3_Facility | 3 | 1.1 | 0.106 / 0.099 / 0.102 | 0.109 / 0.099 / 0.100 | 0.461 / 0.454 / 0.543 | 0.557 / 0.547 / 0.605 |
| 016_HAI21_id_4_Facility | 1 | 0.6 | 0.395 / 0.389 / 0.396 | 0.117 / 0.112 / 0.113 | 0.536 / 0.530 / 0.607 | 0.612 / 0.611 / 0.668 |
| 017_HAI21_id_5_Facility | 3 | 1.3 | 0.195 / 0.191 / 0.205 | 0.171 / 0.166 / 0.168 | 0.471 / 0.467 / 0.538 | 0.550 / 0.544 / 0.599 |
| 018_HAI22_id_1_Facility | 7 | 100.0 | 0.015 / 0.016 / 0.016 | 0.013 / 0.025 / 0.025 | 0.014 / 0.034 / 0.034 | 0.014 / 0.066 / 0.067 |
| 019_HAI22_id_2_Facility | 2 | 100.0 | 0.054 / 0.048 / 0.048 | 0.047 / 0.051 / 0.051 | 0.062 / 0.049 / 0.051 | 0.046 / 0.078 / 0.082 |
| 020_HAI22_id_3_Facility | 2 | 100.0 | 0.134 / 0.078 / 0.078 | 0.083 / 0.093 / 0.093 | 0.164 / 0.169 / 0.180 | 0.070 / 0.183 / 0.196 |
| 021_HAI22_id_4_Facility | 9 | 100.0 | 0.055 / 0.068 / 0.068 | 0.078 / 0.068 / 0.068 | 0.109 / 0.138 / 0.140 | 0.044 / 0.178 / 0.184 |

#### Not tested: the readings of these runs next to the stored runs of Sections 7.9, 7.12, 7.25 and 7.26, which were fitted with the default rule (another fit of the same version and seed; on TSB-AD the stored runs are those of the evaluation and the tuning list)

| version | series | amplify: these runs / stored | amplify: mean and largest absolute difference of a series | unit: these runs / stored | unit: mean and largest absolute difference of a series |
|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | 0.334 / 0.334 | 0.000, 0.000 |  |  |
| lejepa | ASD and HAI, 21 | 0.170 / 0.170 | 0.000, 0.000 | 0.121 / 0.121 | 0.000, 0.001 |
| lewm | TSB-AD-M, 71 | 0.372 / 0.372 | 0.000, 0.007 |  |  |
| lewm | ASD and HAI, 21 | 0.168 / 0.168 | 0.000, 0.000 | 0.108 / 0.108 | 0.000, 0.000 |
| apjepa | TSB-AD-M, 71 | 0.361 / 0.361 | 0.000, 0.004 |  |  |
| apjepa | ASD and HAI, 21 | 0.234 / 0.234 | 0.000, 0.000 | 0.169 / 0.169 | 0.000, 0.000 |
| phasejepa | TSB-AD-M, 71 | 0.386 / 0.386 | 0.000, 0.000 |  |  |
| phasejepa | ASD and HAI, 21 | 0.214 / 0.214 | 0.000, 0.000 | 0.171 / 0.171 | 0.000, 0.000 |

The reading unit of the default version with seed 42 on the 63 series of the evaluation list: 0.298 in these runs, 0.298 in the stored run of Section 7.9 (fitted with the default rule, such channels divided by 1 when scoring); mean absolute difference of a series 0.000, largest 0.000.

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds; the score is the pass for unit and alarm, the pass for amplify is not in it; shared GPUs, so rough figures)

| version | TSB-AD-M, 71: fit, s | TSB-AD-M, 71: score, s | ASD (12): fit, s | ASD (12): score, s | HAI (9): fit, s | HAI (9): score, s |
|---|---|---|---|---|---|---|
| lejepa | 3.1 | 1.7 | 7.9 | 0.7 | 30.2 | 14.1 |
| lewm | 1.8 | 1.1 | 4.8 | 0.4 | 18.4 | 10.1 |
| apjepa | 1.4 | 1.1 | 3.7 | 0.4 | 14.8 | 9.7 |
| phasejepa | 1.6 | 2.0 | 4.0 | 0.5 | 19.8 | 22.6 |

**The tables below are those of the addendum: the same runs fitted with the score `multiscale`, the three rules read from that score.**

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
