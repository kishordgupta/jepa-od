# Plan: three rules for a channel that is constant in the training data

*Written 2026-12-25, after the setting `constant_channels` was written and unit-tested, after an exploratory
check on stored scores, and before any detector was run with the setting on a benchmark series.*

## Why

`TSJEPAOD` divides every channel by its standard deviation in the training data plus 1e-8, as the deep
detectors of PyOD do. A channel that has one value in all of the training data and another value later is
therefore multiplied by 1e8, and that change becomes the whole score of every window that holds it.
Section 7.9 (finding 8) found this on 63 of the 180 multivariate evaluation series of TSB-AD, where it
raises the mean of the default version, and Section 7.26 (finding 7) found that it raises the scores on the
servers of ASD and leaves scores that say little on HAI 22.04, where such channels have another value for a
whole recording.

The library now has a setting for these channels, with the rule of before as the default:

| `constant_channels` | what happens to a channel that is constant in the training data |
|---|---|
| `'amplify'` (default) | divided by its standard deviation plus 1e-8: a later change is multiplied by 1e8 |
| `'unit'` | divided by 1, as `sklearn.preprocessing.StandardScaler` does |
| `'alarm'` | divided by 1, and every scoring window that holds a row in which such a channel has another value than in training is raised by a fixed amount, the spread (largest minus smallest) of the scores of the training data. A timestamp gets the share of the windows over it that were raised |

The same code is in this branch's copy, `jepa_od/ts_jepa.py`. This plan tests the third rule against the
other two with the library itself, on every benchmark series of the study in which the three can differ.

## What was seen before this plan

More than before the other plans of this study, and it limits what the test can show.

* **The first two rules on the same series.** Section 7.9 has the default version with `'amplify'` and
  with such channels divided by 1 on the 180 multivariate evaluation series (one seed), and Section 7.26
  has six versions in both readings on the 21 series of ASD and HAI (three seeds).
* **An exploratory check of a third rule, from stored scores** (`benchmarks/diag_const_alarm.py`, output in
  `results/const/explore/`). No detector was run: an alarm was added to the stored scores of the reading
  with such channels divided by 1. Two forms were tried, in this order. An alarm on the rows in which such
  a channel has another value came first; it recovered little of what `'amplify'` gains. The alarm on
  whole windows, which is the form the library now has, was tried after that result. Mean VUS-PR of `pred`:

  | series | `'amplify'` | divided by 1 | alarm on rows | alarm on windows |
  |---|---|---|---|---|
  | TSB-AD-M evaluation list, the 63 series with such a channel, default version, seed 42 | 0.328 | 0.298 | 0.306 | 0.372 |
  | the same without the 19 series of SMAP | 0.369 | 0.353 | 0.364 | 0.367 |
  | ASD (12), default version, three seeds | 0.183 | 0.103 | 0.125 | 0.216 |
  | HAI 21.03 (5), default version, three seeds | 0.224 | 0.220 | 0.220 | 0.237 |
  | HAI 22.04 (4), default version, three seeds | 0.064 | 0.052 | 0.052 | 0.052 |

  On the 63 series the alarm on windows was better than `'amplify'` on 34 and worse on 25, and better than
  dividing by 1 on 35 and worse on 18. By source dataset it was far above `'amplify'` on SMAP (0.385
  against 0.233), above it on SMD and OPPORTUNITY and below it on MSL (0.327 against 0.407). On the 21
  series of ASD and HAI it was never below dividing by 1, for any of the six versions of Section 7.26.
* So **no series of this plan is new for the default version**, except the eight of the tuning list: the
  form of the alarm was chosen on the 63 evaluation series and the 21 series of ASD and HAI. The versions
  `lewm`, `apjepa` and `phasejepa` were in the check on ASD and HAI and not on TSB-AD.

What the planned test adds: the rule as the library computes it, not a sum on stored scores; four versions
and three seeds on TSB-AD, where the check had the default version with one seed; tests that are fixed
before the runs, with a correction; and a rule, written below before the runs, for what the result means
for the default. What it cannot show: that the alarm does as well on data that had no part in its design.

Three things differ between the check and the library. The size of the alarm is the spread of the scores
of the training series scored on its own, where the check took the spread over the prefix rows of the
whole scored series. The network is fitted with such channels exactly zero. And the check used the stored
scores of a detector that was fitted with `'amplify'`.

## The data

`benchmarks/prepare_const_list.py` finds the channels with one value in all of the training prefix (the
rule of the library; on every series these are the channels that `bench_tsb.py --unit-const` divides by 1)
and writes `results/const/series_tsb.csv` and `series_real.csv`.

* **TSB-AD-M:** of the 200 multivariate series (180 of the evaluation list, 20 of the tuning list), 80 have
  such a channel and in 71 one of them has another value after the prefix: 63 of the evaluation list and 8
  of the tuning list. These 71 are the list `M-Const`.

  | source dataset | series (evaluation / tuning list) | channels | constant in the prefix (median) | of them with another value later (median) | rows after the prefix with such a value, % | rows in a raised window, % | anomalous rows, % |
  |---|---|---|---|---|---|---|---|
  | Exathlon | 5 (4 / 1) | 19 | 1 | 1 | 62.4 | 62.5 | 13.8 |
  | MSL | 16 (14 / 2) | 55 | 45 | 4 | 4.4 | 50.7 | 6.3 |
  | OPPORTUNITY | 8 (7 / 1) | 248 | 18 | 15 | 58.3 | 68.8 | 3.5 |
  | SMAP | 21 (19 / 2) | 25 | 6 | 5 | 2.3 | 6.5 | 4.2 |
  | SMD | 19 (17 / 2) | 38 | 8 | 1 | 2.2 | 11.4 | 4.8 |
  | SWaT | 2 (2 / 0) | 58.5 | 22 | 7 | 23.3 | 28.8 | 13.4 |

  The percentages are over all rows of a source after the prefixes. The median series has such a value in
  0.19 % of its rows.
* **ASD and HAI:** all 21 series of Section 7.26 are run. 17 have such a channel that moves: 8 of the 12
  servers of ASD (1.1 % of the rows after the prefix, 45 % of them labelled anomalous), the 5 recordings of
  HAI 21.03 (0.3 %, 86 % of them anomalous) and the 4 of HAI 22.04 (every row). On the other four servers
  alarm and unit give the same scores by construction, and amplify can differ from them by rounding only.
* **Left out:** the univariate series. Three of the 350 of the evaluation list have a prefix with one
  value; there the constant channel is the whole input, which is another question.

## Runs

`benchmarks/run_const.sh`: the versions `lejepa` (the default), `lewm`, `apjepa` and `phasejepa`, trained
with the class defaults, seeds 42, 0 and 1, on the lists `M-Const`, `M-ASD`, `M-HAI21` and `M-HAI22`:
48 runs. `lewm` is the strongest family of the study on TSB-AD; `apjepa` and `phasejepa` are the versions
that Section 7.26 found to depend most on the rule.

One run fits `TSJEPAOD(constant_channels='alarm')` on the prefix of a series and saves three readings of
the `pred` score of that one fitted network (`bench_tsb.py --const-readings`):

* **alarm**: what the class returns;
* **unit**: the same without the alarm, which is what `constant_channels='unit'` returns, since the two
  settings fit the same network;
* **amplify**: the score of the same network when every channel is divided by its standard deviation in the
  prefix plus 1e-8. A detector fitted with `'amplify'` sees, for such a channel in training, the rounding
  error of its mean times 1e8, which is zero whenever the mean is exact, where this network saw exactly
  zero. The tables compare this reading with the stored runs that were fitted with `'amplify'`.

So the three readings of a series differ in the rule and in nothing else, not even in the network.
Before the queue, two series of each list are run with `--check`, which compares the saved `pred` score
with the `decision_function` of the class.

Not run: zero-epoch controls, the other scores (`embed` and `combined` are saved without the alarm and are
not part of this plan), and the other 43 versions.

## Tests

VUS-PR of `pred`, the value of a series being its mean over the three seeds; two-sided Wilcoxon signed-rank
test over series; one Holm correction over the 16 tests:

* for each of the four versions, **alarm against unit** and **alarm against amplify**,
* on the 71 series of `M-Const`, and on the 21 series of ASD and HAI together.

Expected from the check, and written here before the runs: alarm ahead of unit everywhere; alarm against
amplify not separated or ahead, with MSL behind and SMAP ahead.

Reported without a test: unit against amplify; the means by source dataset and by list; the means of
`M-Const` without one source dataset at a time; the eight series of the tuning list on their own; the
number of series on which each rule is the best; the means per seed; the other measures of TSB-AD; how far
the readings amplify and unit of these runs are from the stored runs of Sections 7.9 and 7.26; time.

## What the result will mean for the default

Fixed now. The alarm is recommended as the default only if all four hold:

1. On the 71 series of `M-Const`, for the default version, alarm is ahead of unit after the correction, its
   mean is not below that of amplify, and it is not behind amplify after the correction.
2. On the 21 series of ASD and HAI, for the default version, the mean of alarm is not below that of amplify
   and it is not behind amplify after the correction.
3. Without any one source dataset of `M-Const`, the mean of alarm for the default version is not more than
   0.010 below that of amplify.
4. For none of the other three versions is alarm behind amplify after the correction, on either group of
   series.

Otherwise the default stays and `'alarm'` stays an option. A change of the default is not part of this
plan in either case: it would change the scores of the default score on 71 of the 200 multivariate series
of TSB-AD and on 17 of the 21 series of ASD and HAI for every version, so the tables of Sections 7.12 and
7.26 would have to be run again, and it would rest on series that shaped the rule.

The size of the alarm and the length of its window are those of the check and are not varied.

## Addendum of 2026-12-25: the same test with the score `multiscale`

*Written after the results of the plan above (Section 7.27 of `REPORT.md`) and before any detector was run
with the setting and another score than `pred`.*

**Why.** On the same day the default score of `TSJEPAOD` in the library's main branch became `multiscale`
(the mean of the scores `embed` and `window` after standardising; it was `pred`). The alarm was designed on
`pred` and the plan above tested it with `pred` only. The library adds the same alarm to every score: the
amount is the spread of the training scores of the score that is fitted. This addendum runs the test again
with `multiscale`, so that the setting is also tested with the score a detector now has by default.

**What was seen.** Everything the plan above names, and its results: with `pred`, on these series, the
alarm is ahead of unit in all eight tests and behind amplify in none. For `multiscale` the study has the
default version with one seed and the rule amplify on TSB-AD (Section 7.16) and with amplify and with such
channels divided by 1 on ASD and HAI (Section 7.26). No score other than `pred` has been computed with an
alarm. The form and the size of the alarm stay as they are: nothing is chosen on `multiscale`.

**Runs.** The same 48: `lejepa`, `lewm`, `apjepa` and `phasejepa`, seeds 42, 0 and 1, lists `M-Const`,
`M-ASD`, `M-HAI21` and `M-HAI22` (`SCORE=multiscale sh benchmarks/run_const.sh`). A run fits
`TSJEPAOD(score='multiscale', constant_channels='alarm')` and saves three readings of `multiscale` for the
one fitted network (`bench_tsb.py --const-readings --window-scores`): alarm, what the class returns; unit,
the same without the alarm; amplify, the score when every channel is divided by its standard deviation in
the prefix plus 1e-8. The network and its training are those of the runs above: the score does not enter
the training. Before the queue, one series of each source is run with `--check`.

**Tests.** As above, with `multiscale` in place of `pred`: for each of the four versions alarm against
unit and alarm against amplify, on the 71 series of `M-Const` and on the 21 series of ASD and HAI; VUS-PR,
the value of a series being its mean over the three seeds, two-sided Wilcoxon signed-rank test, one Holm
correction over these 16 tests. They are a family of their own; the 16 tests above keep their correction.

Expected, and written here before the runs: as with `pred`. Both parts of `multiscale` are distances of
embeddings, which a channel multiplied by 1e8 moves as far as it moves the prediction error, so amplify
should again make a change of such a channel the whole score, and the alarm should again be ahead of unit
and not behind amplify.

Reported without a test: the same tables as above, and the three rules with `multiscale` next to the three
with `pred`.

**What the result will mean for the default.** The four conditions above are read once more with
`multiscale`. The alarm is recommended as the default rule of a detector that scores with `multiscale` only
if all four hold there as well. A change of the default is not part of this addendum either.
