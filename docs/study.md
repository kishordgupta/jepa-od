# The study behind the library

The library comes from a benchmark study that asked whether a JEPA makes a useful outlier detector and
whether it is better than the detectors PyOD already has. The study is on the branch
[`study`](https://github.com/kishordgupta/jepa-od/tree/study) of the repository: its
[final report](https://github.com/kishordgupta/jepa-od/blob/study/README.md), the laboratory
notebook, the benchmark scripts and the per-series results. It is not part of the installed package.

## What was measured

- **Tabular data**: the 47 datasets of ADBench, against 12 detectors of PyOD.
- **Time series**: synthetic series, SKAB and NAB, and the 1070 series of TSB-AD, against 14 time-series
  detectors of PyOD and the numbers TSB-AD publishes.
- **Controls**: every network also with zero training epochs, and scores computed without any network.
- The comparisons and statistical tests of the later runs were written down and committed before the
  runs; everything else is reported as exploratory.

## What it found, in short

- The time-series detector is the part worth using. With the score `pred` it is strong where anomalies break
  temporal structure, and with `window` and `multiscale`, the default since version 0.12, it is competitive with PyOD's leading windowed
  detectors on TSB-AD.
- It is not better than PyOD's detectors in general. With the score `pred` it is in the middle of the
  fourteen time-series detectors of PyOD on TSB-AD.
- A control without any network is hard to beat: a Gaussian fitted to raw windows does as well as the
  window scores, and outside the synthetic series training adds little.
- The tabular detectors are mid-table on ADBench, behind `IForest`, and the same networks without
  training score at least as well.

The numbers, the tests behind each statement and the limitations are in the
[final report](https://github.com/kishordgupta/jepa-od/blob/study/README.md). [](choosing.md) turns
the findings into advice, [](leaderboard.md) lists the 47 versions of `TSJEPAOD` that it covers on TSB-AD with three
seeds, and [](benchmark.md) says how to run a JEPA variant of your own against the stored results.
