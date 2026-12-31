# Plan: ten further JEPA versions and all nine TSB-AD measures

Written on 2026-11-25, after the ten versions were implemented and their runs were started, and before any result of
them was read (two series per version were run to see that the code works; only their run times were looked at).
The constants of the ten versions, including those the papers leave open, are in `jepa_od/_recipes2.py` as committed
with this file; none will be changed after results are seen.

## What is run

* **Versions.** The ten `variant` values added in version 0.5.0: `ststjepa` (STST-JEPA, arXiv 2607.06629), `hepa`
  (HEPA, 2605.11130), `subjepa` (Sub-JEPA, 2605.09241), `straight` (temporal straightening, 2603.12231),
  `motionjepa` (MotionJEPA, 2609.23881), `njepa` (N-JEPA, 2507.15216), `gmmjepa` (GMM-anchored JEPA, 2602.09040),
  `variational` (VJEPA, 2601.14354), `phijepa` (PhiJEPA, 2611.27516), `harjepa` (HAR-JEPA, 2607.16350).
* **Lists.** All five lists of sections 7.9 and 7.10: M-Eva (180 series), U-Eva (350), M-Tuning (20), U-Tuning (48)
  and U-Rest (472). No list is held out for these versions, and none has been used to choose anything about them.
* **Protocol.** That of section 7.9: class defaults, seed 42, fit on the training prefix, score the whole series,
  trained (10 epochs) and untrained (0 epochs). `subjepa`, `straight` and `motionjepa` start from the network of
  `lewm`, so their untrained control is `lewm`'s (a unit test checks that the scores are equal).
* **Class.** `jepa_od.TSJEPAOD`, not the PyOD port, which does not have the ten versions. For `lejepa` and `vicreg`
  the two classes gave identical scores on ten series (largest difference 0.0 for all three score types).

## Tests fixed in advance

Measure: VUS-PR, paired by series, two-sided Wilcoxon signed-rank test, default score `pred`.

* (A) each new version, trained, against the default version (`lejepa`, trained): 10 versions x 5 lists = 50 tests.
* (B) each new version, trained, against its untrained control: 50 tests.

Holm correction over all 100. Reading of a test: "ahead" or "behind" when the corrected p is below 0.05, otherwise
"not separated". M-Tuning has 20 series; a test there can only show large differences.

## Reported without a test

* The `embed` and `combined` scores of the ten versions, and the cell with the highest mean per list.
* The control without a network (raw patches) and the re-run reference detectors (PCA, Sub-PCA) next to them.
* **All nine measures of TSB-AD** (VUS-PR, VUS-ROC, AUC-PR, AUC-ROC, Standard-F1, PA-F1, Event-based-F1, R-based-F1,
  Affiliation-F) for every saved run: the sixteen older versions, the ten new ones, the controls and the reference
  detectors, on all five lists. They are computed from the saved score vectors with `jepa_od/metrics.py`, which is
  compared with TSB-AD's own code first (`benchmarks/check_metrics_tsb.py`). The four measures already in
  `results/tsb/metrics/` are recomputed and compared with the stored values.
  VUS-PR stays the measure the conclusions are drawn from. The five F measures use the best of 100 thresholds, chosen
  with the labels, as TSB-AD reports them; PA-F1 is known to reward a single hit in a long anomaly.
  TSB-AD publishes per-series numbers of its detectors for VUS-PR only, so places among published detectors can be
  given for that measure only.

## Small benchmarks (synthetic, SKAB, NAB)

The protocol of section 7.8: 5 seeds, ROC-AUC of `block[pred]`, for each new version and each of the three groups
(a) trained against its zero-epoch control and (b) trained against the trained default: 10 x 3 x 2 = 60 tests,
Holm over the 60.

## Not done

No tuning of any constant; one seed on TSB-AD; no re-run of further published detectors; the default `variant` and
the default `score` stay as they are whatever the outcome.

## Addendum, 2026-11-27: `scjepa` (version 0.5.1)

Written after `scjepa` was implemented and before its benchmark runs were started. One thing was seen before: as a
check that the code runs, `scjepa` was fitted on three synthetic series of the small benchmark (seed 0, trained and
untrained), and their ROC-AUC was printed. Nothing was changed afterwards.

**Correction.** Sections 4.10 and 7.11 of the report and the README said that the text read of SC-JEPA (MTS-JEPA,
arXiv 2602.04643) gives none of its loss weights. That was true of the main text only. Appendix B.1 of the paper
gives all of them, with the codebook size, the temperature and the EMA decay, and `scjepa` uses those values
(`jepa_od/_recipes2.py`). What is ours is the mapping onto the detector (the two halves of a window stand for the
paper's two consecutive windows), the tokenizer, positions and decoder, and the scores.

**What is run.** The protocol above: all five TSB-AD lists, trained and untrained (ten runs), and the small
benchmarks with 5 seeds (two runs).

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series.

* TSB-AD, VUS-PR: `scjepa`, trained, against (A) the default version, trained, and (B) its untrained control, on
  each of the five lists: 10 tests, Holm over these 10. The 100 tests above keep their correction.
* Small benchmarks, ROC-AUC of `block[pred]`: the same two comparisons in the three groups: 6 tests, Holm over the 6.

**Reported without a test.** The `embed` and `combined` scores (the `embed` score of `scjepa` is computed on its
code distributions, 128 values per patch, not on encoder outputs); its place among the 27 versions; the nine
measures; a view per source dataset; the comparison with the control without a network.

**Not done.** No tuning; one seed on TSB-AD; the default stays as it is.

## Addendum, 2026-12-06: seven versions from papers of November 2026 (version 0.7.0)

Written after the seven versions were implemented and their unit tests passed, and before any benchmark run. One
thing was seen before: as a check that the code runs, each of the seven and `lewm` was fitted on a sine series
with noise made for that check (one and three channels, a level shift of 60 steps as the anomaly; zero and two
epochs), and its ROC-AUC was printed. That series belongs to no benchmark. Nothing was changed afterwards.

**The versions** (`jepa_od/_recipes3.py`; REPORT.md, section 4.12, says for each what is the paper's and what is
ours):

| key | paper | arXiv | what it changes |
|---|---|---|---|
| `logcosh` | ReJEPA | 2611.31910 | `lewm` with the squared prediction error replaced by log cosh |
| `lindjepa` | LiND-JEPA | 2611.40543 | `lewm` with a linear and a nonlinear part of the embedding |
| `svreg` | Slow SVReg | 2611.35007 | `lewm` with a variance floor along random directions instead of SIGReg, slow channels and a gated residual predictor |
| `sadl` | SADL | 2611.21596 | `lewm` with a projector and a supply regulariser on the encoder output |
| `hitsjepa` | JEPA-HITS | 2611.02489 | masked, EMA; Huber loss on normalised embeddings, a spectral term, VICReg terms |
| `rejepa` | Re-JEPA | 2611.27299 | masked, EMA; latent prediction at several depths plus reconstruction of Fourier amplitudes and phases |
| `madjepa` | MADJEPA | 2611.25194 | I-JEPA, then a distilled student, then a classifier of pseudo-abnormal windows; the score sums the three |

**What is run.** The protocol above: all five TSB-AD lists and the small benchmarks with 5 seeds, each version
trained and with zero epochs. `logcosh` has the network of `lewm`, so its zero-epoch control is that of `lewm`
and is not run again: 13 runs per list and 13 on the small benchmarks.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series.

* TSB-AD, VUS-PR, on each of the five lists:
  (A) each of the seven, trained, against the default version `lejepa`, trained (35 tests);
  (B) each of the seven, trained, against its zero-epoch control (35 tests);
  (C) each of the four that change `lewm` (`logcosh`, `lindjepa`, `svreg`, `sadl`), trained, against `lewm`,
  trained (20 tests). C asks whether the paper's change helps in this detector.
  Holm over these 90. The tests of the earlier parts of this plan keep their corrections.
* Small benchmarks, ROC-AUC of `block[pred]`: the same three comparisons in the three groups (synthetic, SKAB,
  NAB): 21 + 21 + 12 = 54 tests, Holm over the 54.

**Reading.** A version is ahead of (behind) the other side of a test when the test is significant after the
correction and the mean difference is positive (negative). Where a significant test has a mean difference and
signed ranks of opposite sign, it is reported as mixed, with both numbers. Not significant: not separated.

**Reported without a test.** The `embed` and `combined` scores; the place of each version among the 34; a view
per source dataset; the comparison with the control without a network (raw patches); for `madjepa` the three
parts of its score one at a time, if they are computed; fitting time.

**Not done.** No tuning: every constant, also those marked "ours" in the code, stays as committed with this
addendum, and anything varied after results are read is exploratory and labelled so. One seed on TSB-AD. The
default version and the default score stay as they are whatever the outcome.

## Addendum, 2026-12-10: three versions from papers of November and December 2026

Written after the three versions were implemented and their unit tests passed (commit aa3b63d of the library,
branch `feature/three-variants-dec-2026`), and before any benchmark run.

**What was seen before, and one change made after it.** As a check that the code runs and trains, each of the
three and `lewm` was fitted on a series from PyOD's `generate_ts_data` (three channels, anomaly type `both`,
`random_state=1`), which is the generator of the unit tests and also of the synthetic group of the small
benchmarks: with 1,500 training steps, a window of 40 and patches of 5, zero and five epochs, the ROC-AUC of
the three scores was printed; with 3,000 training steps and the default window, eight epochs, the training loss
per epoch and the spread of the embeddings were printed. After that check one thing was changed: `dpc` got a
layer normalisation of its latents, because its loss stayed at the level of predicting the mean and its latents
were about six times smaller than the unit noise they are mixed with. Nothing else was changed, and no ROC-AUC
was looked at after the change. So the synthetic group is not unseen for these three versions (one of its
configurations was looked at, at other lengths); TSB-AD, SKAB and NAB were not touched.

**The versions** (`jepa_od/_recipes4.py`, `jepa_od/_variant_nets4.py`; the docstrings say for each what is the
paper's and what is ours). All three papers train on videos with actions; here a patch takes the place of a
frame and there are no actions, as for `lewm`. None hides patches.

| key | paper | arXiv | what it does |
|---|---|---|---|
| `midjepa` | Mid-JEPA | 2612.03235 | the embedding of the middle patch of an interval is predicted from those of its two ends, recursively; SIGReg; the paper's action heads are left out |
| `dpc` | Denoising Predictive Coding, forecasting case | 2612.07941 | a denoiser estimates the latent of a patch from a noised copy and the clean latents before it; the encoder learns through the clean context only; no regulariser |
| `scorejepa` | "Planning as Likelihood Evaluation" (its S-JEPA) | 2611.39990 | the predictor is a conditional denoiser of the target representation of the next patches; EMA targets, a variance hinge; `pred` is the paper's energy of the observed next patch |

**What is run.** The protocol above: all five TSB-AD lists and the small benchmarks with 5 seeds, each version
trained and with zero epochs. Each of the three has its own network, so each has its own zero-epoch control:
6 runs per list (30 on TSB-AD) and 6 on the small benchmarks. The code that runs is the library of this branch
(0.7.0) with the two modules of commit aa3b63d added; for a fixed seed the three versions return the same scores
there as in the library branch (checked on one series, on the CPU). Before the queue, every version is run on
one series of each tuning list, trained and with zero epochs, to see that it runs on a GPU; the scores are
written and no measure is computed.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series.

* TSB-AD, VUS-PR, on each of the five lists:
  (A) each of the three, trained, against the default version `lejepa`, trained (15 tests);
  (B) each of the three, trained, against its zero-epoch control (15 tests);
  (C) each of the three, trained, against `lewm`, trained (15 tests). `lewm` is the plain version of what the
  three do: the same per-patch encoder, the next embedding predicted by regression. C asks whether the paper's
  objective does more in this detector than that.
  Holm over these 45. The tests of the earlier parts of this plan keep their corrections.
* Small benchmarks, ROC-AUC of `block[pred]`: the same three comparisons in the three groups (synthetic, SKAB,
  NAB): 9 + 9 + 9 = 27 tests, Holm over the 27.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the place of each version among the 37; a view
per source dataset; the comparison with the control without a network (raw patches) and with the references of
the earlier sections; fitting time and GPU memory.

**Not done.** No tuning: every constant, also those marked "ours" in the code, stays as committed with this
addendum, and anything varied after results are read is exploratory and labelled so. One seed on TSB-AD. The
default version and the default score stay as they are whatever the outcome.

## Addendum, 2026-12-15: four versions from papers of the middle of December 2026

Written after the four versions were implemented, their unit tests passed and they were merged into the library
(commit 95f305e, `main` = b8dc24c), and before any benchmark run.

**What was seen before.** As a check that the code runs and trains, each of the four and `lejepa`, `ijepa` and
`lewm` was fitted on one series from PyOD's `generate_ts_data` (three channels, `random_state=42`, the generator's
default lengths and anomaly type) with the class defaults, zero and ten epochs, and the ROC-AUC of `pred` and
`embed` and the training loss per epoch were printed. That is the generator of the synthetic group of the small
benchmarks, at other settings, so the synthetic group is not unseen for these versions. After that check two things
were changed, neither of them because of a score: the tokenizer of `glimpse` (its convolution is written as a
linear map, because the gradient of `Conv1d` did not repeat to the last digit on a GPU, and it reads every timestamp
of a patch instead of leaving out the tenth), and the way `tdcare` picks the second patch of a pair (a matrix
product instead of a gather, for the same reason; the value is the same). No ROC-AUC was looked at after the
changes. The four were also timed on a made-up series of 100,000 timestamps, and the scripts of the documentation
page on benchmarks were run with them on two made-up files; the measures written there were not read. TSB-AD, SKAB
and NAB were not touched.

**The versions** (`jepa_od/_recipes5.py`, `jepa_od/_variant_nets5.py`; the docstrings say for each what is left out
of the paper and what is ours).

| key | paper | arXiv | what it does |
|---|---|---|---|
| `glimpse` | GLIMPSE, an encoder of gaze and pupil series | 2612.22218 | hidden samples replaced at the input, the encoder reads the whole masked window; smooth L1 to the outputs of an EMA copy of the whole encoder plus the squared error of the reconstructed hidden samples; the paper's term for missing samples is left out |
| `decjepa` | DecJEPA, ultrasound images | 2612.18609 | `ijepa` with a cosine loss, some frequencies of the context removed at random, and a decoder that reconstructs the window from the context; `pred` is the cosine distance |
| `strokejepa` | Stroke-JEPA, sketches; its model with one level | 2612.18513 | a causal encoder and predictor predict the embedding of the next patch in an EMA copy that reads the whole window in both directions; a floor on the spread of the embeddings |
| `tdcare` | temporal discrimination and CARE, its model for video without actions | 2612.16728 | `lewm` with two auxiliary classifiers: are two patches neighbours or far apart, and is the prediction of a patch among the worst of the batch |

**What is run.** The protocol above: all five TSB-AD lists (1070 series, seed 42) and the small benchmarks with 5
seeds, each version trained and with zero epochs. `tdcare` starts from the network of `lewm` (a unit test checks
it), so its zero-epoch control is the stored one of `lewm`: 7 runs per list (35 on TSB-AD) and 7 on the small
benchmarks. `glimpse` and `decjepa` hide patches with the detector's masks; on the small benchmarks they are run
with both mask modes, as the versions before them, and only `block` is tested. The code that runs is the library of
this branch with the two modules of commit 95f305e added; for a fixed seed the four versions return the same scores
there as in the library (checked on one series, on the CPU). Before the queue, every version is run on one series
of each tuning list, trained and with zero epochs, to see that it runs on a GPU; the scores are written and no
measure is computed. A series that fails is run again; one that fails twice is left out and named.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series. Three
families, each with its own Holm correction.

* **TSB-AD, VUS-PR, on each of the five lists** (60 tests, as for the versions before):
  (A) each of the four, trained, against the default version `lejepa`, trained (20 tests);
  (B) each of the four, trained, against its zero-epoch control (20 tests);
  (C) each of the four, trained, against the plain version of what it does, trained (20 tests): `glimpse` and
  `decjepa` against `ijepa` (hidden patches, EMA target), `strokejepa` and `tdcare` against `lewm` (the next patch
  from the patches before it). C asks whether what the paper adds does anything in this detector.
* **TSB-AD, VUS-PR, on the two pooled sets**, all 200 multivariate and all 870 univariate series (16 tests, the
  form of `results/tsb_seeds_plan.md`): (A) and (B) for each of the four. With each the 95 % interval that resamples
  the source datasets and then the series within each (10 000 draws); a difference is "robust to sources" when the
  interval excludes zero. These 16 use the same runs as the 60, so they are a second reading of them and not a
  confirmation.
* **Small benchmarks, ROC-AUC of `block[pred]`** in the three groups (synthetic, SKAB, NAB): (A), (B) and (C),
  4 x 3 x 3 = 36 tests.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the place of each version among the 41; a view
per source dataset; the comparison with the references of the earlier sections; fitting time and GPU memory.

**Not done.** No tuning: every constant, also those marked "Ours" in the code, stays as committed with this
addendum, and anything varied after results are read is exploratory and labelled so. One seed on TSB-AD: the seeds
0 and 1, which the other 37 versions have, are not run here. The default version and the default score stay as they
are whatever the outcome.

## Addendum, 2026-12-18: `intact-4od-jepa`, INTACT carried over to series without actions

Written after the version was implemented, its unit tests passed and it was committed in the library (commit
26a862f, on top of version 0.10.0), and before any benchmark run.

**The version** (`jepa_od/_recipes6.py`, `jepa_od/_variant_nets6.py`; the docstring says what is the paper's and
what is ours). INTACT (arXiv:2607.26056) is a world model for robot control. To the two terms of LeWorldModel it adds
one operator that reads the embedding of a frame, an intent (the move in latent space to the next frame, or to the
last frame of the clip) and the previous action, and gives a Gaussian law of the action that was taken. Everything
it adds is trained on recorded actions, and a series has none: with the action parts taken out, as for the other
versions that come from control, the model would be `lewm`. So this version is not the paper's model with parts left
out. The change of the series from one patch to the next is put in the place of the action, which is our choice and
which the paper did not test; the version has a name of its own for that reason. It is read in two ways:

| key in the tables | `variant_params` | the `pred` score |
|---|---|---|
| `intact-4od-jepa` | none (the default of the version) | the next-embedding error, as for `lewm` |
| `intact-4od-jepa [action]` | `pred_score='action'` | the negative log-likelihood of the observed change under the operator, called with the move that the predictor expects |

The two are the same network after the same training; only the score differs. Nothing here tests INTACT.

**What was seen before.** As a check that the code runs and trains, the version with both scores and `lewm` were
fitted on one series from PyOD's `generate_ts_data` (three channels, `random_state=1`, 1500 training and 600 test
timestamps, both anomaly types; windows of 40 with patches of 5; zero and three epochs), and the ROC-AUC of `pred`
was printed: `lewm` 0.611 and 0.806, the version 0.611 and 0.871, with the score `action` 0.912 and 0.973 (zero and
three epochs). The unit tests use the same series. That is the generator of the synthetic group of the small
benchmarks, at other settings, so the synthetic group is not unseen for this version. Nothing was changed after
these numbers were seen. TSB-AD, SKAB and NAB were not touched.

**What is run.** The protocol above, all five TSB-AD lists (1070 series), with the seeds 42, 0 and 1 in one queue
(`benchmarks/run_tsb.sh` with `QUEUE=intact`): for each seed and list the version trained, the version trained with
the score `action`, and the version with zero epochs and the score `action`: 45 runs. With its default score the
version starts from the network of `lewm` and returns the scores of `lewm` before training (a unit test checks
it), so that zero-epoch control is the stored one of `lewm` with the same seed. The runs of `lejepa` and `lewm`
with the three seeds are the stored ones. The small benchmarks with 5 seeds (`SET=intact` of
`benchmarks/run_ts_versions.sh`): trained, trained with the score `action`, zero epochs with the score `action`. The
code that runs is the library of this branch with the two modules of commit 26a862f added; for a fixed seed the
version returns the same scores there as in the library (checked on one series, on the CPU, with both scores). The
two benchmark scripts now take a `variant_params` value that is not a number; no other run is affected. Before the
queue, the version is run on one series of each tuning list, with both scores, trained and with zero epochs, to see
that it runs on a GPU; the scores are written and no measure is computed. A series that fails is run again; one
that fails twice is left out and named.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series. The
comparisons, for each of the two readings where it applies:

  (A) trained, against the default version `lejepa`, trained;
  (B) trained, against its zero-epoch control (`lewm` with zero epochs for the default score; its own for `action`);
  (C) trained, against `lewm`, trained: does what INTACT adds to the training do anything in this detector;
  (D) the score `action` against the default score of the version, both trained: is the operator a better read-out
  than the error in latent space.

* **TSB-AD, VUS-PR, seed 42, on each of the five lists**: (A), (B) and (C) for both readings and (D), 7 x 5 = 35
  tests, one Holm correction.
* **TSB-AD, VUS-PR, seed 42, on the two pooled sets**, all 200 multivariate and all 870 univariate series: the same
  seven comparisons, 14 tests, one Holm correction. With each the 95 % interval that resamples the source datasets
  and then the series within each (10 000 draws); a difference is "robust to sources" when the interval excludes
  zero. These use the same runs as the 35, so they are a second reading of them and not a confirmation.
* **TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets**, in the form of `results/tsb_seeds_plan.md`: the
  value of a series is its mean over the two seeds, the opponent has the same seeds. (A2) 4 tests, (B2) 4 tests,
  (C2) 4 tests, (D2) 2 tests; each a family of its own with its own Holm correction, and the same interval. These
  are the tests that the comparison with the other versions rests on, as for them.
* **Small benchmarks, ROC-AUC of `block[pred]`** in the three groups (synthetic, SKAB, NAB): the seven
  comparisons, 21 tests, one Holm correction.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the means with each seed and over the three; how
many readings of seed 42 on the pooled sets are repeated with the seeds 0 and 1; the place of each reading among
the 41 versions before it; a view per source dataset; fitting time and GPU memory.

**Not done.** No tuning: every constant, also those marked "Ours" in the code, and the choice of what stands in for
the action stay as committed with this addendum, and anything varied after results are read is exploratory and
labelled so. The default version and the default score of the detector stay as they are whatever the outcome, and
so does the default score of this version.

### Exploratory, 2026-12-18, after the results of `intact-4od-jepa` were read: the score `action` made finite

The run records of the planned runs showed that with the score `action` the `pred` score is not a number at many
timestamps of 11 multivariate series (six of OPPORTUNITY, five of Exathlon), in every run, trained or not. The
values of these series leave the range of their training part by many orders of magnitude; the product of an
embedding and a move then overflows in the operator. The evaluation sets such a score to the median of the finite
scores of the series, as it does for every run of the study, so the planned tests have a measure for these series
and stand as they are. The library was changed afterwards (commit 06d3788): the score of such a patch is a large
finite value, so that it counts as most surprising. Scores that were finite are unchanged.

To see what the change does to the measures, the 12 multivariate runs with the score `action` (M-Eva and M-Tuning,
the seeds 42, 0 and 1, trained and with zero epochs) are repeated with the changed code (`QUEUE=intactfinite`, runs
ending in `_action_finite`). Nothing is tested. Reported: the means on the 200 multivariate series and on the 11
series, next to those of the planned runs, and the number of series whose measure changes. The univariate lists
have no such series and are not run again.


## Addendum, 2026-12-18: `adajepa`, a version that keeps learning from the series it scores

Written after the version was implemented, its unit tests passed and it was committed in the library (commit
7f5a275, on top of `intact-4od-jepa`), and before any benchmark run.

**The version** (`jepa_od/_recipes7.py`, `jepa_od/_variant_nets7.py`; the docstring says what is the paper's, what
was read from its released code and what is ours). AdaJEPA (arXiv:2606.32026) is a latent world model for control
that adapts while it is used: after every step of the controller, one gradient step on the prediction loss of the
five most recent transitions updates the last block of the predictor and the last stage of the encoder, and every
episode starts from the trained model again. The model that the paper adapts is that of temporal straightening,
which is `straight` here. So this version is trained exactly like `straight` and has its weights after the fit; it
changes what happens while a series is scored. The windows of the series are read in the order of time, each is
scored with the weights of the moment, and after every new patch the newest window gives one update (one step of a
newly made Adam, rates 5e-4 for the end of the predictor and 1e-5 for the per-patch encoder). The fitted weights
come back when the series is done. The statistics that the scores are standardised with are those of the fitted
network, without adaptation.

It is not the paper's model: there are no actions and no planner, a series stands for an episode and a patch for a
frame, and an episode of the paper has at most 30 steps where a series has thousands of patches, with nothing that
limits how far the weights go within one. Nothing here tests AdaJEPA.

For a detector the adaptation can go either way, and this is said before any result: a model that follows the
series follows a slow drift of it, which would lower the scores of normal data that have moved away from the
training part; it also learns from an anomaly while the anomaly lasts, which would lower the scores inside a long
one. Comparison (C) below measures which of the two weighs more.

| key in the tables | the run | what it is |
|---|---|---|
| `adajepa` | 10 epochs, adaptation while scoring | the version |
| `adajepa [e0]` | zero epochs, adaptation while scoring | the untrained network of `lewm`, which only learns while it scores |
| `straight` | 10 epochs, no adaptation (stored) | the same fitted weights, frozen |
| `lewm [e0]` | zero epochs, no adaptation (stored) | the same untrained network, frozen |

**What was seen before.** No measure of detection quality was computed for this version on any series. The unit
tests and the checks at the commit use one series of PyOD's `generate_ts_data` (the series of the addendum above);
what was looked at there: that the fitted weights are those of `straight`, that the version without updates
(`adapt_steps=0`) returns the scores of `straight`, that the scores with adaptation differ from them, are finite and
repeat, and how long scoring takes. That generator is the one of the synthetic group of the small benchmarks, at
other settings. On the server the time of an update was measured on a made-up series (sines with noise; 1, 38 and
248 channels): about 16 ms on a GPU and 2.9, 3.1 and 4.6 ms on one CPU core. The changed benchmark script was tried
on made-up files in the format of TSB-AD (scores only). On three series of each tuning list the version was run
without updates (`adapt_steps=0`) on a GPU, to see whether a fit on a GPU repeats: all six returned the stored
scores of `straight` (seed 42), every value identical. No measure was computed. So the stored runs of `straight`
are this version with the adaptation switched off, to the last digit, and (C) compares the two. Nothing was changed
after any of this was seen. SKAB and NAB were not touched.

**What is run.** The protocol above, all five TSB-AD lists (1070 series), with the seeds 42, 0 and 1 in one queue
(`benchmarks/run_tsb.sh` with `QUEUE=ada`): for each seed and list the version trained and the version with zero
epochs, both with adaptation: 30 runs. The runs of `lejepa` and `straight` (trained) and of `lewm` (zero epochs)
with the three seeds are the stored ones. The code is the library of this branch with the two modules of commit
7f5a275 and the frame of a scoring pass that this commit adds to `TSJEPAOD._score_series`; for a fixed seed the
version returns the same scores there as in the library (checked on one series, on the CPU: trained, with zero
epochs and without updates).

The runs differ from those of the other versions in three ways, all for the time they take: a series gives one
update per patch, 6.4 million for the five lists (with the training parts, which `fit` scores once for its
threshold), in each of the six combinations of seed and training.

* The network is fitted on a GPU as for every version, and for every pass that adapts it is moved to the CPU and
  back afterwards (`--adapt-device cpu --threads 1`). The scores of the class are those of one device; here the fit
  is that of the GPU and the updates are computed on a CPU core.
* The `pred` and the `embed` score of a series are read from one adapting pass, not from one pass each. On the CPU
  a second pass returns the same values (checked on the made-up files with `--check`, which also runs the class
  itself: identical scores).
* The three long lists are run in four parts each (`--shard`), which write into the folder of the run: 84
  processes. Checked on the made-up files: the parts write the same scores as one run of the list.

Before the queue, the version is run on one series of each tuning list, trained and with zero epochs, with
`--check`: the scores are written, the script compares the kept pass with a new one and with the class itself
(which adapts on the GPU), and no measure is computed. A series that fails is run again; one that fails twice is
left out and named. Scores that are not finite are counted in the run records and reported; the evaluation sets
them to the median of the finite scores of the series, as for every run of the study.

The small benchmarks with 5 seeds (`SET=ada` of `benchmarks/run_ts_versions.sh`): trained and with zero epochs, on
the CPU with the class as it is (it adapts in the scores of the training part and in each of the three scores of
the test part). The stored runs of `lejepa`, `straight` and `lewm` are the opponents.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series. The
comparisons:

  (A) `adajepa` against the default version `lejepa`, both trained;
  (B) `adajepa` against `adajepa [e0]`: does training still matter for a network that learns while it scores;
  (C) `adajepa` against `straight`, the same fitted weights: does the adaptation make the detector better;
  (D) `adajepa [e0]` against `lewm [e0]`, the same untrained weights: what the adaptation does on its own.

* **TSB-AD, VUS-PR, seed 42, on each of the five lists**: the four comparisons, 20 tests, one Holm correction.
* **TSB-AD, VUS-PR, seed 42, on the two pooled sets**, all 200 multivariate and all 870 univariate series: the four
  comparisons, 8 tests, one Holm correction. With each the 95 % interval that resamples the source datasets and
  then the series within each (10 000 draws); a difference is "robust to sources" when the interval excludes zero.
  These use the same runs as the 20, so they are a second reading of them and not a confirmation.
* **TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets**, in the form of `results/tsb_seeds_plan.md`: the
  value of a series is its mean over the two seeds, the opponent has the same seeds. (A2), (B2), (C2) and (D2), 2
  tests each; each a family of its own with its own Holm correction, and the same interval. These are the tests
  that the comparison with the other versions rests on, as for them.
* **Small benchmarks, ROC-AUC of `block[pred]`** in the three groups (synthetic, SKAB, NAB): the four comparisons,
  12 tests, one Holm correction.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the means with each seed and over the three; how
many readings of seed 42 on the pooled sets are repeated with the seeds 0 and 1; the place of the version among
the 42 before it; a view per source dataset of (C); (C) by the length of the series and by the share of anomalous
timestamps, in three groups of equal size each, as a view of where the adaptation helps or hurts; the series with
scores that are not finite; fitting and scoring time.

**Not done.** No tuning: the two rates, the number of steps, the size of the buffer, what is adapted and how often
stay as committed, and anything varied after results are read is exploratory and labelled so. The default version
and the default score of the detector stay as they are whatever the outcome.

## Addendum, 2026-12-24: four versions from papers of the second half of December 2026

Written after the four versions were implemented, their unit tests passed and they were committed in the library
(commits 89b9f20 and 75b2d72 on the branch `feature/four-variants-late-dec-2026`, on top of version 0.11.0), and
before any benchmark run.

**The versions** (`jepa_od/_recipes8.py`, `jepa_od/_variant_nets8.py`, and the terms at the end of
`jepa_od/_regs.py`; the docstrings say for each what is left out of the paper and what is ours). None hides patches.

| key in the tables | paper | arXiv | what it does |
|---|---|---|---|
| `rewm` | ReWorldModel, without its action input and its planner | 2612.34388 | `lewm` whose predictor also learns the opposite task: it reads the window in reversed order and predicts the previous patch; two learned direction embeddings tell the tasks apart; SIGReg at weight 0.18 |
| `migreg` | MIGReg, without the action input | 2612.32733 | `lewm` with SIGReg replaced: the embedding space is cut into subspaces of 8 dimensions that do not overlap, and in each the Gaussian test runs along four orthonormal bases that are turned at random at every step; weight 0.09 |
| `apjepa` | AP-JEPA with PairSIGReg, trained from scratch | 2612.24874 | a per-patch encoder and no predictor network: every coordinate is predicted from the same coordinate of the patch before it, with a coefficient in closed form; PairSIGReg at weight 0.01 |
| `phasejepa` | PhaseJEPA, a JEPA for multivariate time series | 2612.26644 | one encoder for all channels gives complex latents; the predictor is a rotation by learned frequencies; `pred` is the prediction error over the gaps up to 32 timestamps |
| `phasejepa [paper]` | the same network and training | | `variant_params` `pred_score='paper'`: the `pred` score is the paper's own anomaly score, the prediction error plus the squared norm of the latent, both standardised on the training windows (how the paper puts the two together is not said) |

`phasejepa` and `phasejepa [paper]` are the same network after the same training; only the score differs.

**What was seen before.** More than for the versions before, and for two of the four it changed the code. All of
it was on series from PyOD's `generate_ts_data` (three channels, `random_state=1`, both anomaly types), the
generator of the synthetic group of the small benchmarks at other settings, or on made-up series without labels.
TSB-AD, SKAB and NAB were not touched.

1. As a check that the code runs, each of the four and `lewm` was fitted on one such series (1500 training and 600
   test timestamps; windows of 40 with patches of 5; three epochs) and the ROC-AUC of `pred` was printed: `lewm`
   0.806, `rewm` 0.793, `migreg` 0.801, `apjepa` 0.974, `phasejepa` 0.599. The unit tests use the same series.
2. `apjepa` was then fitted on a longer series of the generator (3000 and 1000 timestamps) at the class defaults
   with 0, 10 and 30 epochs, and the standard deviation of the coordinates of its embeddings was printed with the
   ROC-AUC of `pred`. With the loss of the predictor summed over the coordinates, as the paper's Eq. 7 prints it and
   as it was first written, the standard deviation fell from 0.15 to 0.03 and 0.01: the embeddings shrank towards
   zero (ROC-AUC 0.829, 0.950, 0.956). Seven other settings were then printed the same way: the loss averaged over
   the coordinates at the paper's weight with 10 and 30 epochs (ROC-AUC 0.927 and 0.966), with `d_model` 16 and 32
   (0.876, 0.826), at the weights 0.03 and 0.1 (0.901, 0.886), and the sum at weight 1 (0.923). **The loss was
   changed to the mean over the coordinates at the paper's weight**, because the embeddings then keep their scale
   at the default size and because the paper writes a mean squared error elsewhere. That setting did not have the
   highest ROC-AUC of those printed at ten epochs; the summed loss it replaces had.
3. `phasejepa` was fitted on the same series at the class defaults with 0, 10 and 30 epochs, with its SIGReg term
   as for the other versions (multiplied by the size of the sample). Printed: the loss, the spread of the latents
   and the ROC-AUC of `pred` (0.746, 0.495, 0.865; with the paper's score 0.758, 0.483, 0.890), of the other four
   scores at ten epochs (`embed` 0.957, `combined` 0.851, `window` 0.693, `multiscale` 0.838) and of `lejepa`
   (0.954) and `lewm` (0.912). To see whether the network learns what the paper says it learns, it was then fitted
   on made-up series of pure tones, which have no labels, and the error of its predictor was compared with that of
   predicting a latent by an unrelated one. It stayed near that level, also with 2,700 updates, with a higher
   learning rate, without gradient clipping, and with batch normalisation in the encoder. Without the factor it
   fell to about a sixth of it for most modes with 720 updates and to about a twentieth with 2,700. **The SIGReg
   term of `phasejepa` was changed so that it is not multiplied by the size of the sample.** No ROC-AUC of
   `phasejepa` was printed on a labelled series after that change.
4. The four were timed at the class defaults on made-up series of sinusoids with 1, 25 and 60 channels; only the
   run times and whether the scores are finite were looked at. After that, `phasejepa` was changed to score the
   windows of a series a few at a time (commit 75b2d72), so that a series with many channels does not need many
   gigabytes; a unit test checks that the scores are the same.

So the synthetic group is not unseen for these versions, and for `apjepa` and `phasejepa` the form of the loss was
fixed after output that also showed ROC-AUC on that generator. Their results on the synthetic group are to be read
with that in mind; SKAB, NAB and TSB-AD carry the comparison.

**What is run.** The protocol above, all five TSB-AD lists (1070 series), with the seeds 42, 0 and 1 in one queue
(`benchmarks/run_tsb.sh` with `QUEUE=late`): for each seed and list the four versions trained, `apjepa` and
`phasejepa` with zero epochs, and `phasejepa` with the paper's score trained and with zero epochs: 8 runs, 120 in
all. `rewm` and `migreg` start from the network of `lewm` and return its scores before training (a unit test
checks it), so their zero-epoch control is the stored one of `lewm` with the same seed. The runs of `lejepa`,
`lewm` and `subjepa` with the three seeds are the stored ones. The small benchmarks with 5 seeds (`SET=late` of
`benchmarks/run_ts_versions.sh`): the same eight runs. The code that runs is the library of this branch with the
two modules of commit 75b2d72 and the terms they use added; for a fixed seed the five readings return the same
scores there as in the library (checked on one series, on the CPU, trained and with zero epochs, for `pred` and
`embed`: largest difference 0). Before the queue, every reading is run on one series of each tuning list, trained
and with zero epochs, to see that it runs on a GPU; the scores are written and no measure is computed. A series
that fails is run again; one that fails twice is left out and named.

**Tests fixed in advance.** Default score `pred`, two-sided Wilcoxon signed-rank test, paired by series. The
comparisons:

  (A) each of the five readings, trained, against the default version `lejepa`, trained;
  (B) each of the five, trained, against its zero-epoch control (`lewm` with zero epochs for `rewm` and `migreg`);
  (C) each of the five, trained, against `lewm`, trained. For `rewm` and `migreg` this asks whether what the paper
  adds to or changes in `lewm` does anything in this detector; for `apjepa` and `phasejepa` `lewm` is the plain
  version of what they do, the next patch from the patches before it;
  (C') `migreg` against `subjepa`, trained: the version with random subspaces that overlap, which the paper sets out
  to improve;
  (D) `phasejepa [paper]` against `phasejepa`, both trained: does the norm of the latent add to the error.

That is 17 comparisons.

* **TSB-AD, VUS-PR, seed 42, on each of the five lists**: 17 x 5 = 85 tests, one Holm correction.
* **TSB-AD, VUS-PR, seed 42, on the two pooled sets**, all 200 multivariate and all 870 univariate series: the same
  17 comparisons, 34 tests, one Holm correction. With each the 95 % interval that resamples the source datasets
  and then the series within each (10 000 draws); a difference is "robust to sources" when the interval excludes
  zero. These use the same runs as the 85, so they are a second reading of them and not a confirmation.
* **TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets**, in the form of `results/tsb_seeds_plan.md`: the
  value of a series is its mean over the two seeds, the opponent has the same seeds. (A2) 10 tests, (B2) 10 tests,
  (C2) with (C'2) 12 tests, (D2) 2 tests; each a family of its own with its own Holm correction, and the same
  interval. These are the tests that the comparison with the other versions rests on, as for them.
* **Small benchmarks, ROC-AUC of `block[pred]`** in the three groups (synthetic, SKAB, NAB): the 17 comparisons,
  51 tests, one Holm correction.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the means with each seed and over the three; how
many readings of seed 42 on the pooled sets are repeated with the seeds 0 and 1; the place of each reading among
the 43 versions before it; a view per source dataset; fitting time and GPU memory. For `phasejepa [paper]` the
mean VUS-PR on the 200 multivariate series next to the 0.167 that its paper reports there; the two are not
comparable as numbers (the paper trains longer, on stretches of 16 timestamps, with its own encoder).

**Not done.** No tuning: every constant, also those marked "Ours" in the code, stays as committed with this
addendum, and anything varied after results are read is exploratory and labelled so. The default version and the
default score of the detector stay as they are whatever the outcome, and so does the default score of `phasejepa`.

## Addendum, 2026-12-31: four versions from papers of the end of December 2026 and of September 2026

Written after the four versions were implemented, their unit tests passed and they were committed in the library
(commit 82083b6 on the branch `feature/four-variants-end-dec-2026`, on top of version 0.13.1), and before any
benchmark run.

**The versions** (`jepa_od/_recipes9.py`, `jepa_od/_variant_nets9.py`, and the terms at the end of
`jepa_od/_regs.py`; the docstrings say for each what is left out of the paper and what is ours). `pireg` hides
patches as `lejepa` does; the other three hide none.

| key in the tables | paper | arXiv | what it does |
|---|---|---|---|
| `pireg` | "On JEPA Isotropy" (predictive isotropy) | 2612.47036 | `lejepa` with the test for a standard Gaussian moved from the embeddings to the predictions of the hidden patches, along the coordinate axes and fixed random directions, plus a term on the mean and the covariance of the predictions; weight 2.4 |
| `atlas` | ATLAS, without the action input | 2609.36333 | `lewm` with SIGReg replaced by WEMReg at weight 3 (the sorted projections of the embeddings are compared with the quantiles of a standard Gaussian) and a relational term at weight 0.1 that pulls the scaled pairwise distances of the embeddings to those of the hidden layer of the per-patch encoder |
| `atlas [wem]` | the same, without the relational term | | `variant_params` `relational_weight=0`: `lewm` with WEMReg in place of SIGReg and nothing else changed |
| `l2wm` | L2WM, the Locally Linear World Model, without the action input | 2612.39633 | a per-patch encoder and a predictor without a Transformer: the next embedding is the present one plus an update of rank 12 whose directions two small networks choose from the last 3 states; trained on rollouts of up to 5 steps with WEMReg at weight 3; `pred` is the error of the rollouts that reach a patch |
| `ananke` | Ananke-WM, without the action input | 2612.43483 | the embedding of a patch is 16 points on hyperboloids with a log radius each; a causal Transformer gives every point a rotation and a boost that move it in closed form; one-step loss and a rollout over the last 4 patches; `pred` is the paper's loss of the one-step prediction |

`atlas [wem]` is a second network, trained without the relational term. It is here because ATLAS changes two
things in `lewm` at once and because `l2wm` uses WEMReg as well: with it the two changes can be told apart.

**What was seen before.** As for the four versions before these, more than a check that the code runs, and for
two of the four it changed the code. All of it was on series from PyOD's `generate_ts_data` (three channels, both
anomaly types, 5 % contamination), the generator of the synthetic group of the small benchmarks at other settings.
TSB-AD, SKAB and NAB were not touched.

1. As a check that the code runs, each of the four, `lejepa` and `lewm` was fitted at the class defaults on one such
   series (3000 training and 1500 test timestamps, `random_state=1` of the generator) and the ROC-AUC of `pred` and
   of `multiscale` was printed: `lejepa` 0.969 and 0.978, `pireg` (at the weight 0.08 it then had) 0.919 and 0.978,
   `lewm` 0.959 and 0.981, `atlas` 0.967 and 0.982, `l2wm` (as first written) 0.456 and 0.982, `ananke` 0.962 and
   0.977. Of `atlas` and `ananke` nothing else was printed on labelled series.
2. `l2wm`. In the paper a network turns the action into the matrix that mixes the features read from the state.
   As first written, without an action, that matrix was a plain matrix of weights, with the paper's factor. Its
   `pred` score was at chance, and the predictor had not left the identity: its one-step error was 0.99 of that of
   a predictor that returns the present state. The following was then printed on the series with `random_state` 1
   and 2, and for one question 3: the ROC-AUC of `pred`, the one-step error relative to the identity, and the size
   of the mixing matrix,
   - with 0, 10 and 40 epochs as first written (0.820, 0.456, 0.663) and with rollouts of one step (0.887, 0.489,
     0.940);
   - for three forms of the mixing matrix with 10 and 30 epochs: the plain matrix with the paper's factor (0.456 and
     0.326; 0.535 and 0.438), the plain matrix without the factor (0.524 and 0.355; 0.843 and 0.621), and the output
     of a layer on a learned vector of `d_model` numbers (0.524 and 0.349; 0.854 and 0.619);
   - for that learned vector with 64, 256 and 1024 numbers (10 epochs: 0.524 and 0.349, 0.610 and 0.410, 0.643 and
     0.472; 30 epochs: 0.854 and 0.619, 0.862 and 0.675, 0.851 and 0.710), next to `lewm` (0.959 and 0.852; 0.984
     and 0.932);
   - for three choices of the rollout steps that enter the `pred` score, on three series: all steps (10 epochs:
     0.524, 0.349, 0.452; 30 epochs: 0.854, 0.619, 0.636), the first step alone (0.485, 0.416, 0.482; 0.794, 0.597,
     0.551) and the first two (0.571, 0.398, 0.451; 0.848, 0.610, 0.616).

   **The mixing matrix was changed to the output of a layer on a learned vector of `d_model` numbers**, because
   that is the paper's network with its input removed and because a plain matrix did not learn within the budget.
   The width was not chosen by the numbers above: 1024 had the higher ROC-AUC with 10 epochs. The score stayed as
   first written (all steps). After the change, with 0, 10 and 30 epochs: 0.820, 0.524, 0.847 on the first series
   and 0.543, 0.351, 0.619 on the second (`multiscale` with 10 epochs: 0.982 and 0.846). So before any benchmark it
   is known that at the class's budget of ten epochs the predictor of `l2wm` has moved little from the identity
   (one-step error about 0.9 of the identity's, against about 0.25 for `lewm`) and that its `pred` score on this
   generator is no better than chance. It is run at that budget like every other version.
   In a check with a value of 1e6 in a test series (no measure computed) the rollouts of `l2wm` overflowed and the
   `pred` score was not finite. **The coordinates of a predicted state are now kept within +-1e15.**
3. `pireg`. The paper picks the weight of its regulariser per dataset by validation, on images from the grid 0.08,
   0.24, 0.8, 2.4, 8, 24; the configuration files of its released code have 0.08, and that was the first value
   here. On the series with `random_state=2` the following was printed for the weights 0.08, 0 and 0.8 and for 0.08
   without the covariance term: the ROC-AUC of `pred` (0.618, 0.616, 0.624, 0.618; `lejepa` 0.813), the standard
   deviation of the embeddings and of the predictions, and the value of the regulariser. At 0.08 the regulariser
   changed almost nothing. Then, on the series with `random_state` 1, 2 and 3, the same for the weights 0.08, 0.8,
   2.4, 8 and 24: ROC-AUC of `pred` 0.919, 0.922, 0.929, 0.913, 0.890 on the first (`lejepa` 0.969), 0.618, 0.624,
   0.635, 0.613, 0.601 on the second (`lejepa` 0.813) and 0.751, 0.777, 0.788, 0.753, 0.713 on the third (`lejepa`
   0.917); `multiscale` between 0.846 and 0.978 and within 0.01 of each other on each series. **The weight was
   changed to 2.4**, by the rule that it be the value of the paper's grid nearest to the strength that SIGReg has
   in `lejepa` at the class defaults (0.05 / 0.95 times the batch of 64, which is 3.4). That rule was settled on
   before the five weights were run and recorded only afterwards, here and in the docstring; the output of the five
   was seen before the weight was committed, and 2.4 also had the highest ROC-AUC of `pred` of the five on each of
   the three series. On these series `pireg` was below `lejepa` with `pred` at every weight.
4. The unit tests fit the four on a series of the same generator (`random_state=1`, 1500 and 600 timestamps) and
   print no measure. A check that the copy of the code on this branch returns the scores of the library used
   another such series (`random_state=7`) and compared scores only.

So the synthetic group is not unseen for these versions. For `l2wm` the form of the predictor and for `pireg` the
weight of the regulariser were fixed after output that showed ROC-AUC on that generator, and for `pireg` the value
chosen was also the one with the highest ROC-AUC there. Their results on the synthetic group are to be read with
that in mind; SKAB, NAB and TSB-AD carry the comparison.

**What is run.** The protocol above, all five TSB-AD lists (1070 series), with the seeds 42, 0 and 1 in one queue
(`benchmarks/run_tsb.sh` with `QUEUE=enddec`): for each seed and list the four versions trained, `atlas` without
its relational term trained, and `l2wm` and `ananke` with zero epochs: 7 runs, 105 in all. `pireg` starts from the
network of `lejepa` and `atlas` from that of `lewm`, and each returns the scores of that version before training (a
unit test checks it), so their zero-epoch controls are the stored ones of `lejepa` and `lewm` with the same seed.
The runs of `lejepa` and `lewm` with the three seeds are the stored ones. The small benchmarks with 5 seeds
(`SET=enddec` of `benchmarks/run_ts_versions.sh`): the same seven runs. The code that runs is the library of this
branch with the two modules of commit 82083b6 and the terms they use added; for a fixed seed the five readings
return the same scores there as in the library (checked on one series, on the CPU, trained and with zero epochs,
for `pred` and `embed`: largest difference 0). Before the queue, every reading is run on one series of each tuning
list, trained and with zero epochs, to see that it runs on a GPU; the scores are written and no measure is
computed. A series that fails is run again; one that fails twice is left out and named.

**Tests fixed in advance.** Score `pred`, as for every version of the study, two-sided Wilcoxon signed-rank test,
paired by series. The comparisons:

  (A) each of the five readings, trained, against the default version `lejepa`, trained. For `pireg` this is also
  the comparison with the version it changes: it asks whether moving the Gaussian test to the predictions does
  anything in this detector;
  (B) each of the five, trained, against its zero-epoch control (`lejepa` with zero epochs for `pireg`, `lewm` with
  zero epochs for `atlas` and `atlas [wem]`);
  (C) `atlas`, `atlas [wem]`, `l2wm` and `ananke`, trained, against `lewm`, trained. For the two readings of
  `atlas` this asks whether what the paper changes in `lewm` does anything in this detector; for `l2wm` and
  `ananke` `lewm` is the plain version of what they do, the next patch from the patches before it with a
  Transformer and Euclidean latents;
  (D) `atlas` against `atlas [wem]`, both trained: does the relational term add to WEMReg.

That is 15 comparisons.

* **TSB-AD, VUS-PR, seed 42, on each of the five lists**: 15 x 5 = 75 tests, one Holm correction.
* **TSB-AD, VUS-PR, seed 42, on the two pooled sets**, all 200 multivariate and all 870 univariate series: the same
  15 comparisons, 30 tests, one Holm correction. With each the 95 % interval that resamples the source datasets
  and then the series within each (10 000 draws); a difference is "robust to sources" when the interval excludes
  zero. These use the same runs as the 75, so they are a second reading of them and not a confirmation.
* **TSB-AD, VUS-PR, the seeds 0 and 1, on the two pooled sets**, in the form of `results/tsb_seeds_plan.md`: the
  value of a series is its mean over the two seeds, the opponent has the same seeds. (A2) 10 tests, (B2) 10 tests,
  (C2) 8 tests, (D2) 2 tests; each a family of its own with its own Holm correction, and the same interval. These
  are the tests that the comparison with the other versions rests on, as for them.
* **Small benchmarks, ROC-AUC of `block[pred]`** in the three groups (synthetic, SKAB, NAB): the 15 comparisons,
  45 tests, one Holm correction.

**Reading.** As in the addendum of 2026-12-06: ahead (behind) when the test is significant after the correction
and the mean difference is positive (negative); mixed when a significant test has a mean difference and signed
ranks of opposite sign; otherwise not separated.

**Reported without a test.** The `embed` and `combined` scores; the means with each seed and over the three; how
many readings of seed 42 on the pooled sets are repeated with the seeds 0 and 1; the place of each reading among
the 47 versions before it; a view per source dataset; fitting time and GPU memory.

**Not done.** No tuning: every constant, also those marked "Ours" in the code, stays as committed with this
addendum, and anything varied after results are read is exploratory and labelled so. In particular `l2wm` is not
run with more epochs than the other versions as part of this plan, although its predictor is known to need them.
The class's score since version 0.12.0, `multiscale`, and the score `window` are not part of this plan: the study
compares the versions by `pred`, the score that the recipe of a version acts on most directly. The default version
and the default score of the detector stay as they are whatever the outcome.
