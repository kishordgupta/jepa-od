# Plan: two real datasets outside TSB-AD (ASD and HAI)

*Written 2026-12-25, after the data were downloaded and converted and before any detector was run on them.*

## Why

Every benchmark of the time-series detector so far is one of four: series from a generator, SKAB, NAB, and
TSB-AD, whose 1070 series come from about forty public datasets. This plan adds two real, multivariate
datasets that TSB-AD does not hold, to see whether what the study says about the default version and the
four newest versions (`rewm`, `migreg`, `apjepa`, `phasejepa`; `REPORT.md` Sections 4.17 and 7.25) holds
on data that none of its choices has seen.

## The data

Both can be downloaded without an account or a request form. WADI, the third candidate, is given out only
after a request form and is left out.

| dataset | what it is | source | series |
|---|---|---|---|
| ASD, the Application Server Dataset | 12 servers of an internet company, 19 metrics each, one value per five minutes for 45 days. The first 30 days of a server are its training part, the last 15 its test part, and every timestamp of the test part has a label | InterFusion (Li et al., KDD 2021), https://github.com/zhhlee/InterFusion, `data/processed/omi-*.pkl` | 12 |
| HAI 21.03 | a testbed of industrial control: a boiler, a turbine and a water-treatment process, coupled by a simulator of power generation; 79 measured and control values, one row per second. Recorded in normal operation (training files) and under attacks on the controllers (test files), with a label per row | Shin et al., https://github.com/icsdataset/hai (CC BY-SA 4.0), `hai-21.03/` | 5 |
| HAI 22.04 | the same testbed a year later, 86 values, attacks that its authors describe as harder to detect | the same repository, `hai-22.04/` (Git LFS) | 4 |

`benchmarks/prepare_real_sets.py` writes them in the file format of TSB-AD, so that the runner and the
measures are those of Section 7.9 without a change; `results/real/manifest.csv` has one row per series with
its size, its anomalies and the SHA-256 of the files it was made from.

* **ASD:** a server is one series, its training part followed by its test part (12,960 timestamps; 11,611
  for one server). The training part is the prefix on which a detector is fitted. It has no labels; like the
  authors of the dataset we take it as it is.
* **HAI:** a test recording is one series (39,601 to 129,600 rows). The recordings are separate sessions,
  and no training recording runs into a test recording in time. **Ours:** the training prefix of every test
  recording is the last 100,000 rows, about 28 hours, of the last training recording of its version
  (`train3` of 21.03, `train6` of 22.04). The whole training data of a version has about a million rows;
  with all of it in front, a series would be ten times as long as its test part and the measures, which are
  computed over the whole series as in TSB-AD, would be about the prefix. The length was fixed before any
  run and is not varied.
* The lists are `M-ASD` (12 series), `M-HAI21` (5) and `M-HAI22` (4): 21 series, 0.4 to 3.4 % of their
  timestamps anomalous, in 3 to 24 stretches a series.

The pickle files of ASD are read with an unpickler that accepts three names of numpy and nothing else.

## What was seen before this plan

The data only: sizes, labels and the channels that do not vary. No detector, no score and no measure of
detection quality was computed on either dataset.

One property of the data was looked at because the detector is known to react to it (Section 7.9, finding 8). The detector standardises every channel with the mean and the standard deviation of the
training prefix plus 1e-8, so a channel that is constant there and has another value later is multiplied by
1e8.

* ASD: 0 to 2 of the 19 channels of a server are constant in the training part. On the two servers that
  were looked at, none of them moves in the test part.
* HAI 21.03: 21 of 79 channels are constant in the prefix. One to three of them move in the test part, in
  0.06 to 0.39 % of its rows; 72 to 100 % of those rows are under attack, and they are 2 to 21 % of the
  rows under attack.
* HAI 22.04: 27 of 86 channels are constant in the prefix. Two to nine of them have another value than in
  the prefix **in every row of the test recording**: the plant was in another setting.

So it is expected, and written here before the runs, that with the detector as it is the scores on HAI
22.04 are those channels in every version and say little about the networks, and that on HAI 21.03 a part
of the attacks is found by them alone.

## Two readings

For that reason every run exists twice, and both readings were fixed here:

* **shipped**: the detector as it is, at the class defaults, as in every benchmark of the study.
* **unit**: the same fit; when the series is scored, a channel that is constant in the training prefix is
  divided by 1 and not by 1e-8 (`bench_tsb.py --unit-const`, the ablation of Section 7.9, finding 8). PyOD's own
  detectors and the controls on raw windows are run that way in the study as well.

The comparison of the versions rests on **unit**, where the scores come from the networks. **shipped** is
what a user of the library gets today. Nothing else differs between the two.

## What is run

`benchmarks/run_real.sh`: for each reading, each of the three lists and each of the seeds 42, 0 and 1

* trained: `lejepa` (the default version), `lewm`, `rewm`, `migreg`, `apjepa`, `phasejepa`, and `phasejepa`
  with the `pred` score of its paper (`phasejepa [paper]`);
* with zero epochs: `lejepa`, `lewm` (the control of `rewm` and `migreg` as well), `apjepa`, `phasejepa`
  and `phasejepa [paper]`.

That is 216 runs. With seed 42, per reading and list, also the default version with the scores of whole
windows (`window`, `multiscale`) and the control without a network on raw patches: 12 more, 228 in all.
Class defaults, no tuning; the code is that of commit ba61716 of this branch with the two changes of this
commit (a list name in `bench_tsb.py`, the queue script). Before the queue one series of each list is run
once per version to see that it runs; the scores are written and no measure is computed. A series that
fails is run again; one that fails twice is left out and named.

Outside the queue, with the reading **unit** by their construction and one seed:

* the Gaussian on raw windows of 100 timestamps (`benchmarks/diag_tsb_nonet.py`);
* PyOD's `TimeSeriesOD` with `KNN`, with `AutoEncoder` and with `IForest` at their class defaults
  (`benchmarks/bench_tsb_pyod.py`), with two hours of wall time per series; a detector that does not finish
  every series of a list has no row for that list.

## Tests fixed in advance

Default score `pred`, VUS-PR, two-sided Wilcoxon signed-rank test, paired by series. The value of a series
is its mean over the three seeds. The set is all 21 series. The comparisons are those of the addendum of
2026-12-24 of `results/tsb_more_plan.md` without `subjepa`:

  (A) each of the five readings `rewm`, `migreg`, `apjepa`, `phasejepa`, `phasejepa [paper]`, trained,
  against the default version `lejepa`, trained: 5 tests;
  (B) each of the five, trained, against its zero-epoch control (that of `lewm` for `rewm` and `migreg`),
  and the default version against its own: 6 tests;
  (C) each of the five, trained, against `lewm`, trained: 5 tests;
  (D) `phasejepa [paper]` against `phasejepa`, both trained: 1 test.

* **Reading unit: 17 tests, one Holm correction.** These are the tests of this plan.
* **Reading shipped: the same 17 tests, a Holm correction of their own.** They say what the same
  comparisons look like in the detector as it is.

**Reading of a test.** As before: ahead (behind) when the test is significant after the correction and the
mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**What these tests can and cannot show.** 21 series from two sources, 12 of them from one. A test on the
21 is mostly a test on ASD, and it cannot say that a difference would hold on other data: the interval over
source datasets of the earlier sections needs more than two sources and is not computed. On the nine HAI
series alone no test can pass a correction over 17 (the smallest p of a signed-rank test on nine pairs is
0.004), so there are no tests per dataset.

## Reported without a test

For each dataset (ASD, HAI 21.03, HAI 22.04) and both readings: the mean VUS-PR of every run, the mean
difference of every comparison and on how many series it is positive; the `embed` and `combined` scores;
the means with each seed; the other eight measures of TSB-AD; the scores `window` and `multiscale` of the
default version, the controls without a network and PyOD's three detectors next to the versions; for each
HAI series how the two readings differ; fitting time and GPU memory.

## Not done

No tuning of any constant, of the window or of the length of the prefix. Anything varied after the results
are read is exploratory and labelled so. The default version and the default score of the detector stay as
they are whatever the outcome. If the reading **shipped** fails on HAI as expected, that is reported as a
property of the detector's standardisation; changing it in the library is a separate decision and is not
part of this plan.
