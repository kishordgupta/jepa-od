# JEPA-OD: Joint-Embedding Predictive Architectures for Outlier Detection

> **This branch, `study`, holds the benchmark study** as it stood at version 0.7.0 of the library: this
> report, `REPORT.md`, `LEADERBOARD.md`, the scripts in `benchmarks/`, the results in `results/`, and the
> code of the library that produced them. The library itself continues on the branch
> [`main`](https://github.com/kishordgupta/jepa-od). The two branches are not merged into each other.
> Seventeen versions that the library got after version 0.7.0 were benchmarked here as they were added: `midjepa`,
> `dpc` and `scorejepa` on 10 December 2026 (Section 4.3.8), `glimpse`, `decjepa`, `strokejepa` and `tdcare` on
> 15 December, `intact-4od-jepa` and `adajepa` on 18 December (Section 4.3.10), `rewm`, `migreg`, `apjepa`
> and `phasejepa` on 25 December (Section 4.3.12), and `pireg`, `atlas`, `l2wm` and `ananke` on 31 December
> (Section 4.3.15). Since 31 December 2026 every table of this page that lists the versions holds all 51,
> as `LEADERBOARD.md` does; Section 4.3.11 has all 51 with three seeds. On 25 December the default version
> and the four versions of that day were also run on two real datasets outside TSB-AD, ASD and HAI
> (Section 4.3.13), and a setting for channels that are constant in the training data was added and tested
> (Section 4.3.14). Version 0.12.0 of the library, of the same day, has those four versions and scores with
> `multiscale` by default; the code of this branch scores with `pred` by default, and where this page says
> "the default score" it means `pred`. Version 0.14.0, of 31 December, has the four newest versions.

**Final report of the study and documentation of the library, version 0.7.0.**

JEPA-OD is a family of PyOD-compatible outlier detectors that use a Joint-Embedding Predictive
Architecture (JEPA) as the anomaly model, for tabular rows and for time series, together with the study
that asked whether such a detector is worth having. This page reports the study as one experiment: what
was built, how it was tested, the full results, and what they do and do not support.

```bash
pip install jepa-od
```

| | |
|---|---|
| detectors | `JEPAOD` (tabular rows), `TJEPAOD` (tabular rows, T-JEPA recipe), `TSJEPAOD` (uni- and multivariate time series) |
| JEPA versions of `TSJEPAOD` | 51, selected with `variant=...` |
| anomaly scores | `pred`, `embed`, `combined`, and for time series `window` and `multiscale` |
| benchmarks | ADBench (47 tabular datasets); synthetic series, SKAB and NAB; TSB-AD (1070 series); ASD and HAI (21 series, six versions) |
| compared with | 12 tabular and 14 time-series detectors of PyOD, the numbers TSB-AD publishes, the same networks without training, and no network at all |
| evaluation | `jepa_od.metrics`: the nine measures of TSB-AD |
| interface | PyOD's: `fit`, `decision_function`, `predict`, `predict_proba`; deterministic, picklable, works with `sklearn.clone` |

Three files hold what does not fit on this page. [`REPORT.md`](https://github.com/kishordgupta/jepa-od/blob/study/REPORT.md) is the
laboratory notebook: every run in the order it was made, with the literature study, the design rationale,
the pilot runs and the readings that later runs revised. [`LEADERBOARD.md`](https://github.com/kishordgupta/jepa-od/blob/study/LEADERBOARD.md)
has all 51 versions on TSB-AD with nine measures and with three seeds. [`results/`](https://github.com/kishordgupta/jepa-od/tree/study/results) has the per-series
numbers behind every table. The files and folders this text names are on
[this branch](https://github.com/kishordgupta/jepa-od/tree/study) of the repository; the package on PyPI holds the
detectors and `jepa_od.metrics` only.

## Contents

* [1. Summary of findings](#1-summary-of-findings)
* [2. Method](#2-method)
  * [2.1 The idea](#21-the-idea)
  * [2.2 Three detectors](#22-three-detectors)
  * [2.3 Fifty-one JEPA versions of the time-series detector](#23-fifty-one-jepa-versions-of-the-time-series-detector)
  * [2.4 Five scores](#24-five-scores)
* [3. Experimental design](#3-experimental-design)
  * [3.1 Benchmarks](#31-benchmarks)
  * [3.2 Protocol](#32-protocol)
  * [3.3 Controls and baselines](#33-controls-and-baselines)
  * [3.4 Planned tests and exploratory analyses](#34-planned-tests-and-exploratory-analyses)
  * [3.5 Where the numbers come from](#35-where-the-numbers-come-from)
* [4. Results](#4-results)
  * [4.1 Tabular data: ADBench, 47 datasets](#41-tabular-data-adbench-47-datasets)
  * [4.2 Time series: synthetic series, SKAB and NAB](#42-time-series-synthetic-series-skab-and-nab)
  * [4.3 Time series: TSB-AD, 1070 series](#43-time-series-tsb-ad-1070-series)
  * [4.4 Why: six analyses](#44-why-six-analyses)
  * [4.5 Cost](#45-cost)
* [5. Which configuration for which data](#5-which-configuration-for-which-data)
* [6. Limitations](#6-limitations)
* [7. Using the library](#7-using-the-library)
  * [Install](#install)
  * [Usage](#usage)
  * [Options](#options)
  * [Evaluation measures (`jepa_od.metrics`)](#evaluation-measures-jepa_odmetrics)
* [8. Reproducing the results](#8-reproducing-the-results)
* [9. Repository, tests, releases and the PyOD port](#9-repository-tests-releases-and-the-pyod-port)
* [License](#license)

## 1. Summary of findings

**Question.** A JEPA learns by predicting the *representation* of a hidden part of an input from the
visible part. Can that be turned into an unsupervised outlier detector with the PyOD interface, for
tabular rows and for time series, and is it better than the detectors PyOD already has?

**Answer.** It can be built and it works. The time-series detector is strong where anomalies break
temporal structure and, with scores of whole windows, on the 1070 series of TSB-AD. It is not better than
PyOD's detectors in general, and JEPA training explains its strength for one kind of anomaly only.

**Where it does well**

1. **Anomalies that break temporal structure** (Section 4.2). At its defaults `TSJEPAOD` has a ROC-AUC of
   0.941 on the synthetic series, ahead of PyOD's windowed `KNN` and `AutoEncoder` (0.767 and 0.771).
   Training is what does it there: the same network without training has 0.798.
2. **TSB-AD with scores of whole windows** (Section 4.3.3). `score='window'` and `score='multiscale'`
   give a mean VUS-PR of 0.472 and 0.461 on the 200 multivariate series and of 0.459 and 0.478 on the 870
   univariate ones. That is ahead of the default score on both sets, ahead of PyOD's windowed `KNN` and
   `AutoEncoder` on the univariate series (0.404 and 0.408) and at their level on the multivariate ones
   (0.452 and 0.440). On SKAB the same scores are ahead of the default score too (0.874 and 0.850 against
   0.825). What the network adds to this is small (item 7).
3. **Above the numbers TSB-AD publishes for its multivariate list** (Section 4.3.5). With the default
   score the detector has 0.351 on the multivariate evaluation list, above all 23 published means (best
   0.313), and is seventh of 33 on the univariate list. The published numbers come from another protocol,
   and PyOD's own classes are above them as well (item 6).
4. **Several JEPA versions improve on the default** (Sections 4.3.1 and 4.3.2). `vicreg`, `lambdajepa` and
   `lewm` are ahead of it on the 530 series where this was first seen and again on 540 held-out series.
   `kerjepa` is level with it at about half the fitting time. `straight` and `hepa` have the highest
   multivariate means (0.429 and 0.421), through particular source datasets. Of seven versions from
   papers of November 2026 (Section 4.3.7), `sadl`, `madjepa`, `lindjepa` and `svreg` are ahead of the
   default on two to four of the five TSB-AD lists; three of them change `lewm`, and none is first on
   any list. Three more from papers of late November and early December (Section 4.3.8), `midjepa`,
   `dpc` and `scorejepa`, are ahead of the default on the 472 further univariate series and on no other
   list. With two more seeds for these 37 versions (Section 4.3.9), 45 of the 48 leads and deficits against
   the default are repeated and none is reversed; the lead of `dpc` on the univariate series is the one
   lead that is gone. Six more versions followed in the middle of December 2026 (Section 4.3.10), 43 in
   all. `tdcare` and `intact-4od-jepa` are ahead of the default on both sets with three seeds, and most of
   that is the lead of `lewm`, which both extend. `adajepa`, which keeps learning from a series while it
   scores it, has the highest univariate mean of these 43 with the default score (0.357), through one source
   dataset, and loses to `straight`, whose fitted weights it has, on the multivariate set through another.
   `strokejepa` is ahead on the univariate set only, `glimpse` is not separated from the default and
   `decjepa` is behind it on the multivariate set. Four more followed in late December (Section 4.3.12),
   47 in all. `migreg` cannot be told from `lewm`, and `rewm` is slightly behind it. `apjepa` has the
   highest univariate mean of all versions with seed 42 (0.373), through two source datasets and mostly
   without training. `phasejepa`, the one recipe of the four made for time series, scores like its own
   untrained network. On 21 further real series outside TSB-AD (Section 4.3.13) no version is separated from
   the default; `phasejepa` and `apjepa` lead on the nine recordings of an industrial testbed, where
   `phasejepa` does gain from training, and trail on the twelve servers. Four more followed at the end of
   December (Section 4.3.15), 51 in all. `atlas` cannot be told from `lewm`, with or without the term that
   its paper adds. `pireg` is behind the default on the univariate set. `l2wm` and `ananke` are ahead of the
   default there through YAHOO, and for `ananke` WSD, and not when the source datasets are resampled; the
   untrained network of `l2wm` scores higher on the univariate set than the trained one, and `ananke` is
   behind `lewm` on the multivariate set.
5. **A library, not only a result.** Three detectors with the PyOD interface, 51 JEPA versions behind
   one option, five scores, and `jepa_od.metrics`, which computes the nine measures of TSB-AD to within
   3e-15 of TSB-AD's own code in a fraction of its time.

**Where it does not lead**

6. **The default score on TSB-AD** (Section 4.3.4). With `pred` the detector has 0.352 and 0.267, in the
   middle of fourteen time-series detectors of PyOD run with the same protocol: ahead of five, behind
   five, not separated from four, on each set. PyOD's sliding-window wrapper with `KNN`, `AutoEncoder` or
   `LOF` is ahead on both. The default version is 26th of the 51 on the multivariate set and 29th on the
   univariate set, and `scjepa`, the one
   recipe its authors built for anomalies in multivariate series, is the weakest.
7. **A control without any network is hard to beat** (Sections 4.2 and 4.3.3). A Gaussian on raw windows
   (0.465 and 0.471) is not separated from `score='window'`, and training adds 0.01 to 0.03 to that
   score. A Gaussian on raw patches has the highest VUS-PR of all rows on the 870 univariate series
   (0.508) and is above the default detector on the synthetic series (0.956) and on SKAB (0.862). On the
   two real datasets of Section 4.3.13 a Gaussian on raw windows has twice the mean of the best JEPA version
   (0.338 against 0.171).
8. **Point anomalies with the window scores** (Section 4.2). `window` and `multiscale` lose on point
   anomalies (0.823 and 0.913 against 0.941 on the synthetic series), so `pred` stays the default and the
   right score depends on how long the anomalies are.
9. **Real series in another regime** (Section 4.2). On SKAB and NAB training adds nothing to the default
   score (0.825 against 0.831, 0.628 against 0.671), PyOD's windowed `KNN` reaches 0.994 on SKAB, and the
   versions that normalise their prediction targets fail there. Six of the seven versions of November
   2026 are behind the default on SKAB as well (Section 4.3.7), and so are the three of Section 4.3.8
   and the six of Section 4.3.10. Of the four of Section 4.3.12 none is behind it there: `phasejepa` read
   with the score of its paper is ahead, and `apjepa` and `phasejepa` have two of the three highest SKAB
   means of all versions; the same three readings are behind the default on the synthetic series. Of the
   four of Section 4.3.15, `pireg` is ahead of the default on SKAB (0.846 against 0.825), `l2wm` and
   `ananke` are behind it there, and `l2wm` is behind it on the synthetic series as well.
10. **Tabular data** (Section 4.1). `JEPAOD` and `TJEPAOD` are mid-table on the 47 datasets of ADBench
    (mean ROC-AUC 0.736 and 0.732, 9th and 11th of 16 columns). `IForest` (0.763) is significantly ahead,
    and the same networks with zero training epochs score at least as well (0.751 and 0.768).

**Verdict.** The time-series detector is the part worth using: at its defaults for anomalies that break
temporal structure, and with the window scores for anomalies that last, where it is competitive with
PyOD's leading windowed detectors on TSB-AD. Two cautions go with that: a Gaussian without a network does
as well as the window scores, and outside the synthetic series training adds little. The results do not
support adding the tabular detector to PyOD on performance grounds. Section 5 says which configuration
fits which data, Section 6 what the study leaves open.

## 2. Method

### 2.1 The idea

A JEPA hides part of an input, encodes the visible part, and trains a small predictor to
output the *representation* of the hidden part (not its raw values). Normal samples have
dependencies the predictor can model: a row's masked features are predictable from the others,
a time window's masked patches are predictable from the surrounding patches. An outlier breaks
those dependencies, so its **latent prediction error** is high. Because the error is measured
in representation space, unpredictable noise in the raw values is not penalised (unlike
AutoEncoder reconstruction error). Representation collapse, the classic JEPA failure mode, is
prevented with **SIGReg** from LeJEPA (Balestriero & LeCun, 2025): random 1-D projections of the
embeddings are pushed to N(0, 1). This also makes the embedding distribution of normal data a
known isotropic Gaussian, which yields a second score, the **Mahalanobis distance of each token
embedding** to the training Gaussian, usable alone (`score='embed'`) or fused (`score='combined'`).

For time series two further scores look at a whole window instead of one token (`window` and
`multiscale`, Section 2.4).

### 2.2 Three detectors

| | `JEPAOD` | `TJEPAOD` | `TSJEPAOD` |
|---|---|---|---|
| data | tabular rows; a feature is a token | tabular rows; a feature is a token | uni- and multivariate series; a patch of `patch_len` timestamps is a token |
| PyOD base class | `pyod.models.base_dl.BaseDeepLearningDetector` | `jepa_od.JEPAOD` | `pyod.models.base.BaseDetector` (PyOD time-series API) |
| origin | this project, built on I-JEPA and LeJEPA | training recipe of T-JEPA (Thimonier et al., ICLR 2025, [arXiv 2410.05016](https://arxiv.org/abs/2410.05016)) | this project; fifty-one selectable JEPA versions (Section 2.3) |
| collapse prevention | SIGReg, one shared encoder | EMA target encoder and a [REG] token | SIGReg by default; the mechanism of the chosen version otherwise |
| context / targets | 70 % of the tokens visible, one mask per row | 20-40 % visible, four target subsets per row | block or causal patch masks |
| encoder output | not normalised | LayerNorm'ed | not normalised by default; normalised in the versions whose recipe says so |
| scores | `pred`, `embed`, `combined` | the same, inherited | the same per timestamp, and `window`, `multiscale` |
| file | `jepa_od/jepa.py` | `jepa_od/tjepa.py` | `jepa_od/ts_jepa.py` |

The network is a small token Transformer with an I-JEPA style predictor (`REPORT.md`, Section 4).

`TJEPAOD` is a re-implementation written from the T-JEPA paper and the defaults of its
[released code](https://github.com/jose-melo/t-jepa). It is not the authors' code, and T-JEPA itself
has no outlier score: the paper evaluates supervised models on the embeddings. The scores are the
ones of `JEPAOD`. τ-JEPA, a working paper on fraud detection, is cited in `REPORT.md` and is not
implemented, because its text could not be read (login required).

Two design lessons came out of building the detectors:

* The SIGReg-trained encoder must not end in a LayerNorm. Extreme inputs then saturate to one direction
  that is trivially predictable, and outliers score as more normal than inliers: on a two-feature toy
  problem the mean ROC-AUC is 0.29 with the LayerNorm and 0.87 without it. The T-JEPA recipe normalises
  its encoder output and does not show the failure.
* A pooled (mean) row embedding is a poor density score, because the token embeddings of an outlier are
  incoherent and average out towards the origin. The `embed` score is therefore computed per token.

### 2.3 Fifty-one JEPA versions of the time-series detector

`TSJEPAOD(variant=...)` selects which JEPA trains the time-series network. The scores, the model sizes,
the training budget and the PyOD interface are the same for all versions, so the benchmarks compare
training recipes inside one detector. The versions fall into four groups:

* **S**: one shared encoder and a regulariser against collapse, hidden patches as targets;
* **E**: targets from an EMA copy or a frozen teacher, hidden patches as targets;
* **N**: prediction of the next patches or, for `'midjepa'`, of the patches between two others; no hidden
  patches;
* **C**: predictions as distributions over a codebook.

| `variant` | group | what trains the network | source |
|---|---|---|---|
| `'lejepa'` (default) | S | per-patch linear tokenizer, learned positions, encoder without a final norm; SIGReg; squared error | [LeJEPA](https://arxiv.org/abs/2511.08544) |
| `'vicreg'` | S | `'lejepa'` with VICReg variance and covariance terms in place of SIGReg | [EB-JEPA](https://arxiv.org/abs/2602.03604) |
| `'kerjepa'` | S | a closed-form kernel discrepancy in place of SIGReg, standardised targets | [KerJEPA](https://arxiv.org/abs/2512.19605) |
| `'lpjepa'` | S | non-negative embeddings matched to a rectified Laplace distribution | [Rectified LpJEPA](https://arxiv.org/abs/2602.01456) |
| `'lambdajepa'` | S | a Gaussian divergence (SACReg) in place of SIGReg | [lambda-JEPA](https://arxiv.org/abs/2609.35288) |
| `'pireg'` | S | `'lejepa'` with the test for a standard Gaussian moved from the embeddings to the predictions: the characteristic function of the predictions of the hidden patches is compared with a Gaussian's along the coordinate axes and random directions that stay fixed, and their mean and covariance are pushed to zero and the identity; weight 2.4 | [On JEPA Isotropy](https://arxiv.org/abs/2612.47036) (theory of a linear JEPA, tested on images) |
| `'ijepa'` | E | the network of `'lejepa'`; EMA target encoder, normalised targets; squared error | I-JEPA |
| `'tsjepa'` | E | convolutional patch tokenizer, sinusoidal positions, encoder with a final LayerNorm; EMA copy of the whole encoder, normalised targets; absolute error | [TS-JEPA](https://arxiv.org/abs/2509.25449) |
| `'tjepa'` | E | linear tokenizer, sinusoidal positions, [REG] token, post-norm encoder with a normalised output; EMA copy of the whole encoder; squared error | [T-JEPA](https://arxiv.org/abs/2410.05016), a tabular method applied to patch tokens |
| `'vjepa'` | E | `'ijepa'` with an absolute-error loss | [V-JEPA](https://arxiv.org/abs/2404.08471) |
| `'vjepa21'` | E | also predicts the visible patches, at several encoder depths | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) |
| `'cjepa'` | E | `'ijepa'` plus VICReg terms on the context embeddings | [C-JEPA](https://arxiv.org/abs/2410.19560) |
| `'sjepa'` | E | `'ijepa'` with a Gaussian latent for the predictor and a KL term | [stochastic-latent JEPA](https://arxiv.org/abs/2611.09302) |
| `'salt'` | E | a teacher trained by masked reconstruction, then frozen, provides the targets | [SALT](https://arxiv.org/abs/2509.24317) |
| `'njepa'` | E | `'ijepa'` with a second predictor whose mask tokens carry Gaussian noise | [N-JEPA](https://arxiv.org/abs/2507.15216) |
| `'gmmjepa'` | E | `'ijepa'` plus a cluster head trained on the soft posteriors of a frozen Gaussian mixture of the patches | [GMM-anchored JEPA](https://arxiv.org/abs/2602.09040) (speech) |
| `'variational'` | E | the predictor returns a Gaussian; `pred` is a negative log-likelihood | [VJEPA](https://arxiv.org/abs/2601.14354) |
| `'phijepa'` | E | two prediction stages, towards a corrupted and then the clean view; cosine distance | [PhiJEPA](https://arxiv.org/abs/2611.27516) |
| `'ststjepa'` | E | the targets come from an EMA copy of the tokenizer, not of the encoder, and are not normalised; a reconstruction term on the predictions | [STST-JEPA](https://arxiv.org/abs/2607.06629) (EEG) |
| `'harjepa'` | E | an EMA target that is not normalised; VICReg terms and a norm term on the predictions | [HAR-JEPA](https://arxiv.org/abs/2607.16350) (wearable sensors) |
| `'hitsjepa'` | E | Huber loss between layer-normalised predictions and targets, a spectral term on the embeddings, VICReg terms on the online embeddings | [JEPA-HITS](https://arxiv.org/abs/2611.02489) (industrial sensor series) |
| `'rejepa'` | E | the network of `'vjepa21'` plus two decoders that reconstruct the Fourier amplitudes and phases of the hidden patches | [Re-JEPA](https://arxiv.org/abs/2611.27299) (surface EMG) |
| `'madjepa'` | E | three stages: `'ijepa'` with a smooth L1 loss, a student distilled from the frozen target encoder, a classifier of pseudo-abnormal windows; `pred` is the weighted sum of the three parts | [MADJEPA](https://arxiv.org/abs/2611.25194) (anomaly detection in medical images) |
| `'glimpse'` | E | the samples of the hidden patches are replaced by a learned value before the tokenizer and the encoder reads the whole masked window; a cross-attention predictor of the outputs of an EMA copy of the whole encoder (smooth L1) and a decoder of the hidden samples; the paper's term for missing samples is left out | [GLIMPSE](https://arxiv.org/abs/2612.22218) (gaze and pupil series) |
| `'decjepa'` | E | `'ijepa'` with a cosine loss; some frequencies of the context are removed at random (low-pass or bands), and a decoder reconstructs the clean window from the context embeddings; `pred` is the cosine distance | [DecJEPA](https://arxiv.org/abs/2612.18609) (ultrasound images) |
| `'lenepa'` | N | a causal Transformer predicts the embedding of the next patch; SIGReg per window | [LeNEPA](https://arxiv.org/abs/2607.00958) |
| `'lewm'` | N | next-patch embedding prediction with SIGReg per patch position; the paper's action input is removed | [LeWorldModel](https://arxiv.org/abs/2603.19312) |
| `'subjepa'` | N | `'lewm'` with SIGReg in frozen random subspaces | [Sub-JEPA](https://arxiv.org/abs/2605.09241) |
| `'straight'` | N | next-patch prediction with a stop-gradient and a curvature term on the embedding path | [temporal straightening](https://arxiv.org/abs/2603.12231) |
| `'motionjepa'` | N | `'lewm'` plus an embedding of the difference of consecutive patches (DISReg) | [MotionJEPA](https://arxiv.org/abs/2609.23881) |
| `'hepa'` | N | a causal encoder and a horizon-conditioned predictor predict the embedding of the next 1, 2, 4, ... patches; SIGReg on the predictions | [HEPA](https://arxiv.org/abs/2605.11130) (event prediction in time series) |
| `'cfjepa'` | N | crops as context, forward prediction of three zones, convolutional encoder | [CF-JEPA](https://arxiv.org/abs/2606.07031) |
| `'logcosh'` | N | `'lewm'` with `log cosh` of the prediction error in place of its square | [ReJEPA](https://arxiv.org/abs/2611.31910) |
| `'lindjepa'` | N | `'lewm'` with a quarter of the embedding following one learned linear map and the rest an additive update from the Transformer | [LiND-JEPA](https://arxiv.org/abs/2611.40543) |
| `'svreg'` | N | a floor on the spread of the embeddings along random directions in place of SIGReg, slow channels and a gated residual predictor | [Slow SVReg](https://arxiv.org/abs/2611.35007) |
| `'sadl'` | N | `'lewm'` with a projector, and a penalty when the encoder output supplies less than the projected embedding demands | [SADL](https://arxiv.org/abs/2611.21596) |
| `'midjepa'` | N | the embedding of the middle patch of an interval is predicted from those of its two ends, recursively down to neighbouring patches; SIGReg; the paper's action heads are removed | [Mid-JEPA](https://arxiv.org/abs/2612.03235) |
| `'dpc'` | N | a denoiser estimates the latent of a patch from a noised copy and the clean latents of the patches before it; the encoder learns through the clean context only, with no regulariser; `pred` is the error of the estimate from pure noise | [Denoising Predictive Coding](https://arxiv.org/abs/2612.07941), its forecasting case |
| `'scorejepa'` | N | the predictor is a conditional denoiser of the target representation of the next patches; EMA targets and a variance hinge; `pred` is the paper's energy of the observed next patch; the paper's action and language inputs are removed | the S-JEPA of [Planning as Likelihood Evaluation](https://arxiv.org/abs/2611.39990); not `'sjepa'` |
| `'strokejepa'` | N | a causal encoder and a causal predictor, told the place of the next patch, predict its embedding in an EMA copy of the encoder that reads the whole window in both directions; smooth L1 and a floor on the spread of the embeddings; the paper's coarse level over parts of a sketch is left out | [Stroke-JEPA](https://arxiv.org/abs/2612.18513) (sketches) |
| `'tdcare'` | N | `'lewm'` with two auxiliary classifiers: whether two patches of a window are neighbours or far apart (temporal discrimination), and whether the prediction of a patch is among the worst 30 % of the batch (CARE) | [temporal discrimination and difficulty prediction](https://arxiv.org/abs/2612.16728) |
| `'intact-4od-jepa'` | N | `'lewm'` with SIGReg at weight 0.02 and the intent-to-action operator of a world model for robot control: from the embedding of a patch, a move in latent space (to the next patch, or to the last patch of the window) and the previous action, one shared network gives a Gaussian law of the action. A series has no actions: the change of the series from one patch to the next stands in for them, which is this library's choice and not the paper's | [INTACT](https://arxiv.org/abs/2607.26056), carried over to series without actions; not the paper's model |
| `'adajepa'` | N | trained like `'straight'`. While a series is scored the network keeps learning from it: after every new patch, one step of Adam on the prediction loss of the newest window (its last 5 transitions, stop-gradient on the target) updates the last block of the predictor and the per-patch encoder. Every series starts from the fitted weights; the paper's action input and planner are removed | [AdaJEPA](https://arxiv.org/abs/2606.32026) (a world model for control that adapts at test time) |
| `'rewm'` | N | `'lewm'` whose predictor also learns the opposite task: it reads the window in reversed order and predicts the embedding of the previous patch from the patches after it; two learned direction embeddings tell the two tasks apart; SIGReg at weight 0.18; the paper's action input and planner are removed | [ReWorldModel](https://arxiv.org/abs/2612.34388) (planning with a world model learned from images) |
| `'migreg'` | N | `'lewm'` with MIGReg in place of SIGReg: the embedding space is cut into subspaces of 8 dimensions that do not overlap, each is pushed towards an isotropic Gaussian, and in each the test runs along four orthonormal bases that are turned at random at every step; no action input | [MIGReg](https://arxiv.org/abs/2612.32733) (world models learned from images) |
| `'apjepa'` | N | a per-patch encoder and no predictor network: every coordinate of the embedding of a patch is predicted from the same coordinate of the patch before it, with the regression coefficient of the batch in closed form; PairSIGReg holds the scale of the embeddings; the loss of the predictor is averaged over the coordinates | [AP-JEPA with PairSIGReg](https://arxiv.org/abs/2612.24874) (images) |
| `'phasejepa'` | N | one encoder, shared by all channels, maps a patch of one channel to complex latents; the predictor has no network: the latent some timestamps later is the earlier one with every mode turned by its learned frequency; SIGReg; `pred` is the prediction error over the gaps up to 32 timestamps; the paper's second loss is left out and the layers of the encoder are ours | [PhaseJEPA](https://arxiv.org/abs/2612.26644) (multivariate time series) |
| `'atlas'` | N | `'lewm'` with SIGReg replaced by WEMReg at weight 3: the sorted projections of the embeddings on random directions are compared with the quantiles of a standard Gaussian (a Wasserstein distance). A relational term at weight 0.1 pulls the scaled pairwise distances of the embeddings to those of the hidden layer of the per-patch encoder; the paper's action input is removed | [ATLAS](https://arxiv.org/abs/2609.36333) (planning with a world model learned from images) |
| `'l2wm'` | N | a per-patch encoder and a predictor without a Transformer: the next embedding is the present one plus an update of low rank (12 at the default size), whose directions two small networks choose from the last 3 states. Trained on rollouts of up to 5 steps with WEMReg at weight 3; `pred` is the error of the rollouts that reach a patch; the paper's action input is removed | [L2WM](https://arxiv.org/abs/2612.39633), the Locally Linear World Model (planning with a world model learned from images) |
| `'ananke'` | N | the embedding of a patch is a set of points on hyperboloids, one for every four numbers, each with a log radius. A causal Transformer gives every point a rotation and a boost, which move it in closed form, and the log radii decay at learned rates. One-step loss and a rollout over the last 4 patches, SIGReg on the logarithms of the points; `pred` is the paper's loss of the one-step prediction; the paper's action input is removed | [Ananke-WM](https://arxiv.org/abs/2612.43483) (planning with a world model learned from images) |
| `'scjepa'` | C | the first half of a window predicts the second half, one variable at a time, as distributions over the prototypes of a soft codebook; EMA copies of the encoder and the codebook give the targets; a decoder reconstructs the first half | [SC-JEPA](https://arxiv.org/abs/2602.04643), first published as MTS-JEPA |

* Every version is written from its paper. For TS-JEPA and T-JEPA the defaults of the released code were
  used as well ([TS_JEPA](https://github.com/Sennadir/TS_JEPA), [t-jepa](https://github.com/jose-melo/t-jepa)).
  None is the authors' code.
* A version contributes its network, target mechanism and loss. The masking is the detector's own
  (`mask_mode`, `mask_ratio`); TS-JEPA's paper masks 70 % of the patches at random, which is
  `mask_mode='random', mask_ratio=0.7`. The twenty-five versions of group N do not hide patches, so the two
  options do not apply to them.
* With two exceptions, none of the papers defines an unsupervised anomaly score; the scores are this
  project's. One exception is MADJEPA, built for anomalies in medical images: `'madjepa'` uses its
  weighted sum of three parts, with pseudo-abnormal windows of our own making in place of the paper's
  generated images. The other is PhaseJEPA, whose score is the prediction error plus the squared norm of the
  latent: `pred` of `'phasejepa'` is the first term, and `variant_params={'pred_score': 'paper'}` adds the
  second, both standardised on the training windows (how the paper puts them together is not said).
  `'scorejepa'` takes the energy that its paper defines for planning as its `pred`
  score; the `pred` score of `'dpc'`, the error of its estimate from pure noise, is ours. SC-JEPA, the
  one JEPA here that its authors built for anomalies in multivariate series, trains a classifier on labels
  instead. Its objective and all its constants are those of the paper's Appendix B.1; ours are the
  mapping of the paper's two consecutive windows onto the two halves of the detector's window, the
  tokenizer and decoder, and the scores.
* `'intact-4od-jepa'` is the one version that is not a paper's model with parts left out. Everything that
  INTACT adds to `'lewm'` is trained on recorded actions, and a series has none, so the change of the series
  from one patch to the next is taken as the action. The paper did not test this, and the version has a name
  of its own for that reason. With `variant_params={'pred_score': 'action'}` its `pred` score is read from
  the operator: how unlikely the observed change of the series is, given the move the predictor expects.
* `'adajepa'` is the one version that changes the scoring and not the training. After `fit` it has the
  weights of `'straight'`; while it scores a series it updates some of them after every patch, and the
  fitted weights come back when the series is done. `variant_params={'adapt_steps': 0}` is `'straight'`.
* `'rewm'`, `'migreg'`, `'apjepa'` and `'phasejepa'` are in the library from version
  0.12.0. `'rewm'` and `'migreg'` start from the network of `'lewm'`, so
  before training they return its scores. Two losses differ from what their papers print, and both were
  changed before the benchmark, after diagnostics on synthetic series: the loss of `'apjepa'` is averaged
  over the coordinates (with the sum, the embeddings shrank towards zero), and the SIGReg term of
  `'phasejepa'` is not multiplied by the size of the sample (with the factor, the network did not learn to
  predict a series of pure tones).
* The four newest, `'pireg'`, `'atlas'`, `'l2wm'` and `'ananke'`, are in the library from version 0.14.0.
  `'pireg'` starts from the network of `'lejepa'` and `'atlas'` from that of `'lewm'`, so before training
  they return the scores of those two. The untrained predictor of `'l2wm'` returns the present state, and
  that of `'ananke'` leaves every point where it is. Two constants were changed before the benchmark,
  after diagnostics on synthetic series: the matrix that mixes the features of `'l2wm'` comes from a
  learned vector (as first written, its predictor had not left the identity after ten epochs; it still
  learns slowly), and the weight of the regulariser of `'pireg'` is 2.4 (at the 0.08 of the paper's code
  the regulariser changed almost nothing). `'atlas'` can be run without its relational term, with
  `variant_params={'relational_weight': 0}`.
* Where a paper leaves a constant or a step open, it was fixed before the benchmark was run. `REPORT.md`
  Sections 4.8 to 4.18 name each such choice, paper by paper; `'variational'` has the most (its paper is
  a framework without fixed networks or constants), and `'hitsjepa'` and `'madjepa'` have many. `variant_params` overrides any constant, e.g.
  `TSJEPAOD(variant='vicreg', variant_params={'cov_weight': 40.0})`.
* [`JEPA_VERSIONS_SURVEY.md`](https://github.com/kishordgupta/jepa-od/blob/study/JEPA_VERSIONS_SURVEY.md) lists the further JEPA recipes that
  fit this family and the ones that do not.

### 2.4 Five scores

| `score` | what it measures | unit | default of |
|---|---|---|---|
| `pred` | latent prediction error: how far the predicted embedding of a hidden token is from its actual embedding | one token | `TSJEPAOD` |
| `embed` | Mahalanobis distance of a token embedding to the Gaussian of the training embeddings | one token | |
| `combined` | z-normalised sum of `pred` and `embed` | one token | `JEPAOD`, `TJEPAOD` |
| `window` | Mahalanobis distance of the concatenated token embeddings of a whole window to those of the training windows (at most 50,000 of them) | one window of `window_size` timestamps | time series only |
| `multiscale` | mean of `embed` and `window` after standardisation | token and window | time series only |

A token is a feature of a row, or a patch of `patch_len` timestamps (10 by default, in a window of 100).
The first three scores come from the same fit. A fit with `score='multiscale'` also fits the Gaussian of
whole windows, and all five scores can then be read by setting `clf.score`.

## 3. Experimental design

### 3.1 Benchmarks

| benchmark | data | size | how a detector is run | measure | seeds |
|---|---|---|---|---|---|
| [ADBench](https://github.com/Minqi824/ADBench), classical suite | tabular | 47 datasets, at most 20,000 rows each (a seeded subsample) | stratified 60/40 split per seed; fit without labels on the contaminated training split, score the test split | ROC-AUC, average precision | 5 |
| synthetic series (PyOD's `generate_ts_data`) | 1 channel with point anomalies, 1 channel with sub-sequence anomalies, 3 channels with both | 15 series (5 of each kind); 3,000 training and 1,500 test timestamps, 5 % anomalous | fit on the training series, score the test series; window 60, patch 5 | point-wise ROC-AUC | each series has its own seed |
| SKAB, valve1 | 8-channel industrial test bed | 16 files of about 1,150 timestamps, 35 % anomalous | fit on the anomaly-free recording, score each file; window 60, patch 5 | point-wise ROC-AUC | 5 |
| NAB, realKnownCause | real univariate series | 7 series of 1.9k to 22.7k timestamps | transductive: fit on the whole series and score it; window 100, patch 10 | point-wise ROC-AUC | 5 |
| [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) | multivariate and univariate series | 200 + 870 series in five lists: M-Eva (180), M-Tuning (20), U-Eva (350), U-Tuning (48), U-Rest (472) | fit on the training prefix of a series, score the whole series; window 100, patch 10 | VUS-PR, the measure TSB-AD ranks by, and eight further measures | 1 |
| ASD and HAI (Section 4.3.13) | real multivariate series outside TSB-AD: 12 servers with 19 metrics, and nine recordings of an industrial testbed with 79 or 86 channels | 21 series of 11,611 to 229,600 timestamps | as TSB-AD; the default version, `lewm` and the four versions of Section 4.3.12 only | as TSB-AD | 3 |

M-Eva and U-Eva are TSB-AD's evaluation lists (37.7 million timestamps together), M-Tuning and U-Tuning
its tuning lists, and U-Rest the 472 univariate series of TSB-AD that are in neither.

### 3.2 Protocol

* **Class defaults, no tuning**, for the JEPA detectors and for every baseline, on every benchmark.
  `TSJEPAOD` defaults: 10 epochs, at most 5,000 training windows, `d_model=64`, block masking, the score
  `pred`.
* **TSB-AD** is run with the protocol of TSB-AD's own script for semi-supervised detectors: fit on the
  training prefix whose length is in the file name, score the whole series, compute VUS-PR with TSB-AD's
  choice of window. The prefix ends before the first labelled anomaly in 160 of the 180 and in 316 of the
  350 series of the evaluation lists.
* **Measures.** The small benchmarks are read by point-wise ROC-AUC, TSB-AD by VUS-PR; all nine measures
  of TSB-AD are reported in Section 4.3.6.
* **Determinism.** Runs are deterministic for a fixed seed and thread count. A different thread count
  changes single results (by up to 0.08 ROC-AUC between one and three threads) and leaves the means over
  datasets within 0.002.

### 3.3 Controls and baselines

* **The same network without training.** Every detector and every version was also run with zero training
  epochs (`epochs=0`, `epoch_num=0`). This separates what the training contributes from what the
  architecture and the score contribute.
* **No network.** The same Gaussian score on raw standardised patches or windows, with no encoder at all.
* **PyOD's detectors at their class defaults**: twelve tabular ones (`IForest`, `AutoEncoder`, `COPOD`,
  `ECOD`, `PCA`, `HBOS`, `DIF`, `KNN`, `DeepSVDD`, `LUNAR`, `OCSVM`, `LOF`) and fourteen time-series ones
  of PyOD 3.6.9 (the sliding-window wrapper `TimeSeriesOD` with `KNN`, `AutoEncoder`, `LOF`, `COPOD`,
  `PCA`, `ECOD`, `HBOS` and `IForest`; `LSTMAD`, `AnomalyTransformer`, `KShape`, `SpectralResidual`,
  `SAND`, `MatrixProfile`).
* **The numbers TSB-AD publishes**: its per-series VUS-PR tables for 23 detectors on the multivariate
  and 32 on the univariate evaluation list, each tuned by TSB-AD's authors. They are taken as published;
  only PCA and Sub-PCA were re-run.

### 3.4 Planned tests and exploratory analyses

Comparisons are tested with a two-sided Wilcoxon signed-rank test, paired by series (by dataset for the
tabular benchmark), with a Holm correction inside each family of tests and a bootstrap interval for the
mean difference. Every family was fixed before its results were read; from the held-out confirmation on,
the plan was committed and pushed before the runs started or, for the ten further versions, before any of
their results was read; for the six versions of Section 4.3.10 it was committed before the runs and pushed
with their results. "Not separated" means not significant after the correction.

| question | benchmark | tests in the family | plan |
|---|---|---|---|
| the tabular detectors against PyOD's and against their untrained controls | ADBench | 17 | in `benchmarks/make_extended_tables.py` |
| four JEPA versions | synthetic series, SKAB, NAB | 18 | in the table script |
| twelve further versions | synthetic series, SKAB, NAB | 72 | in the table script |
| sixteen versions against their controls and against the default | TSB-AD evaluation lists (530 series) | 62 | in the table script |
| the same comparisons on series no run had used | TSB-AD held-out lists (540 series) | 18 | `results/tsb_confirm_plan.md` |
| ten further versions | all of TSB-AD; synthetic series, SKAB, NAB | 100; 60 | `results/tsb_more_plan.md` |
| `scjepa` | all of TSB-AD; synthetic series, SKAB, NAB | 10; 6 | addendum of `results/tsb_more_plan.md` |
| seven versions of November 2026 | all of TSB-AD; synthetic series, SKAB, NAB | 90; 54 | second addendum of `results/tsb_more_plan.md` |
| three versions of December 2026 | all of TSB-AD; synthetic series, SKAB, NAB | 45; 27 | third addendum of `results/tsb_more_plan.md` |
| the 37 versions of 10 December with two more seeds | all of TSB-AD | 72; 74 | `results/tsb_seeds_plan.md` |
| four versions of the middle of December 2026 | all of TSB-AD; synthetic series, SKAB, NAB | 60 and 16; 36 | fourth addendum of `results/tsb_more_plan.md` |
| the same four with two more seeds | all of TSB-AD | 8; 8 | addendum of `results/tsb_seeds_plan.md` |
| `intact-4od-jepa`, three seeds | all of TSB-AD; synthetic series, SKAB, NAB | 35, 14 and 14; 21 | fifth addendum of `results/tsb_more_plan.md` |
| `adajepa`, three seeds | all of TSB-AD; synthetic series, SKAB, NAB | 20, 8 and 8; 12 | sixth addendum of `results/tsb_more_plan.md` |
| four versions of late December 2026, three seeds | all of TSB-AD; synthetic series, SKAB, NAB | 85, 34 and 34; 51 | seventh addendum of `results/tsb_more_plan.md` |
| four versions of the end of December 2026 (`pireg`, `atlas` in two readings, `l2wm`, `ananke`), three seeds | all of TSB-AD; synthetic series, SKAB, NAB | 75, 30 and 30; 45 | eighth addendum of `results/tsb_more_plan.md` |
| the default version, `lewm` and the four versions of Section 4.3.12 on ASD and HAI, three seeds, two readings | 21 real series outside TSB-AD | 17 and 17 | `results/real_plan.md` |
| three rules for a channel that is constant in the training data, four versions, three seeds, the scores `pred` and `multiscale` | the 71 multivariate series of TSB-AD on which the rules can differ, and the 21 of ASD and HAI | 16 and 16 | `results/const_plan.md` |
| the default detector against PyOD's fourteen | all of TSB-AD | 28 | `results/tsb_pyod_plan.md` |
| the window scores | all of TSB-AD | 26 | `results/tsb_window_plan.md` |
| the window scores | synthetic series, SKAB | 26 | `results/ts_window_plan.md` |

Two things keep the reading honest:

* **Held-out series.** The comparison of versions was first read on TSB-AD's two evaluation lists. It was
  then tested on the 540 series that no run had used (Section 4.3.2).
* **Exploratory results are marked.** Per-dataset breakdowns, the diagnosis of the scoring unit in
  Section 4.4 and anything chosen after results were seen are not tests and are labelled where they
  appear. The window scores were chosen from that diagnosis and then tested with a plan on all series.

### 3.5 Where the numbers come from

The runs were made between 20 and 30 November 2026, while the library grew to its 27 versions and five
scores. What was added did not change the scores of what existed: a re-run of the default detector with
the final code reproduces the stored `pred` and `embed` results on all 1070 TSB-AD series (no series
differs in VUS-PR) and the stored results of the small benchmarks to the last digit (780 pairs of a
series and a seed). The other versions were not re-run. On TSB-AD the first sixteen versions ran as
`pyod.models.ts_jepa.TSJEPA`, the port of the same code to a PyOD branch (Section 9), which returns the
same scores as `TSJEPAOD`; the eleven other versions and the window scores ran as `TSJEPAOD`. The
releases since the last of these runs changed the packaging only. The seven versions of November 2026
were added and run on 6 December 2026 (version 0.7.0); they add modules and leave the existing versions
as they were. The three versions of Section 4.3.8 were added and run on 10 December 2026 in the same way
(two modules; the library has them from version 0.9.0), the six versions of Section 4.3.10 between 15
and 18 December 2026 (versions 0.10.0 and 0.11.0), the four versions of Section 4.3.12 on 24 and 25
December 2026 (version 0.12.0), and the four versions of Section 4.3.15 on 31 December 2026 (version
0.14.0).

Compute: the tabular and the small benchmarks ran on CPU cores of one machine (2.5 hours on 13 cores for
ADBench); TSB-AD ran on four shared H100 GPUs (38, 19 and 26 hours of fitting and scoring for the three
large batches of runs); PyOD's fourteen detectors took about seven hours on 108 CPU threads.

## 4. Results

### 4.1 Tabular data: ADBench, 47 datasets

Mean of 5 seeds over the 47 datasets, ranked by mean ROC-AUC. The bracket names the score; time is fit
plus scoring on one thread.

| detector | mean ROC-AUC | mean AP | avg rank | wins | datasets | mean time (s) |
|---|---|---|---|---|---|---|
| TJEPAOD-untrained[embed] | 0.768 | 0.371 | 6.46 | 1 | 47 | 15.5 |
| IForest | 0.763 | 0.384 | 6.46 | 5 | 47 | 0.1 |
| JEPAOD-untrained[combined] | 0.751 | 0.379 | 7.73 | 2 | 47 | 10.7 |
| AutoEncoder | 0.748 | 0.333 | 8.48 | 0 | 47 | 2.9 |
| COPOD | 0.746 | 0.346 | 7.89 | 4 | 47 | 0.1 |
| ECOD | 0.742 | 0.359 | 8.15 | 3 | 47 | 0.1 |
| PCA | 0.738 | 0.393 | 8.40 | 2 | 42 | 0.2 |
| HBOS | 0.737 | 0.341 | 8.39 | 4 | 47 | 0.1 |
| JEPAOD[combined] | 0.736 | 0.353 | 9.39 | 0 | 47 | 118.6 |
| DIF | 0.734 | 0.317 | 8.64 | 5 | 47 | 7.2 |
| TJEPAOD[combined] | 0.732 | 0.318 | 8.55 | 3 | 47 | 239.7 |
| KNN | 0.732 | 0.360 | 6.98 | 6 | 47 | 0.2 |
| DeepSVDD | 0.729 | 0.317 | 9.19 | 3 | 47 | 1.0 |
| LUNAR | 0.696 | 0.289 | 9.47 | 3 | 47 | 9.7 |
| OCSVM | 0.685 | 0.293 | 10.39 | 1 | 47 | 4.7 |
| LOF | 0.666 | 0.281 | 10.61 | 3 | 47 | 0.2 |

* The trained JEPA detectors are mid-table: 9th and 11th of the 16 columns. `JEPAOD` is significantly
  behind `IForest` (`IForest` is better on 35 of 47 datasets, corrected p = 0.010) and is not ahead of
  `AutoEncoder`. `TJEPAOD` and `JEPAOD` cannot be separated.
* A network with **zero training epochs** scores at least as well as the trained ones (for `JEPAOD` the
  untrained network is better on 32 of 47 datasets; not significant after correction). The benchmark
  gives no evidence that JEPA training helps on tabular data.
* The untrained score is level with `IForest` and more than a hundred times slower, so it is an
  observation, not a detector to recommend.
* Training is needed for one thing only, the prediction-error score of the T-JEPA network (0.702 trained
  against 0.479 untrained, second table below).

<details>
<summary>Every score of the JEPA family and of the untrained controls (mean ROC-AUC / AP)</summary>

`emb+KNN` is a nearest-neighbour score on the embeddings.

| variant | pred | embed | combined | emb+KNN | combined ROC-AUC by seed | fit time (s) |
|---|---|---|---|---|---|---|
| JEPAOD | 0.719 / 0.338 | 0.737 / 0.360 | 0.736 / 0.353 | 0.664 / 0.283 | 0.739 / 0.744 / 0.743 / 0.735 / 0.721 | 118.6 |
| JEPAOD-untrained | 0.722 / 0.374 | 0.741 / 0.357 | 0.751 / 0.379 | 0.726 / 0.330 | 0.748 / 0.757 / 0.757 / 0.746 / 0.746 | 10.7 |
| TJEPAOD | 0.702 / 0.308 | 0.726 / 0.317 | 0.732 / 0.318 | 0.640 / 0.274 | 0.740 / 0.745 / 0.723 / 0.740 / 0.715 | 239.7 |
| TJEPAOD-untrained | 0.479 / 0.183 | 0.768 / 0.371 | 0.645 / 0.282 | 0.660 / 0.284 | 0.626 / 0.629 / 0.653 / 0.701 / 0.618 | 15.5 |

</details>

<details>
<summary>ROC-AUC per dataset (47 datasets, mean of seeds)</summary>

| dataset | KNN | IForest | AutoEncoder | JEPAOD[combined] | JEPAOD-untrained[combined] | TJEPAOD[combined] | TJEPAOD-untrained[embed] |
|---|---|---|---|---|---|---|---|
| ALOI | **0.636** | 0.548 | 0.566 | 0.561 | 0.549 | 0.585 | 0.550 |
| annthyroid | 0.732 | 0.816 | 0.734 | 0.637 | **0.827** | 0.681 | 0.812 |
| backdoor | 0.754 | 0.727 | 0.870 | 0.843 | 0.818 | 0.878 | **0.898** |
| breastw | 0.975 | 0.986 | 0.955 | 0.945 | **0.986** | 0.977 | 0.984 |
| campaign | 0.721 | 0.707 | **0.763** | 0.666 | 0.734 | 0.701 | 0.711 |
| cardio | 0.740 | 0.929 | 0.811 | 0.887 | 0.936 | 0.942 | **0.943** |
| Cardiotocography | 0.619 | 0.681 | 0.559 | 0.610 | 0.714 | **0.757** | 0.675 |
| celeba | 0.617 | 0.681 | 0.707 | 0.657 | 0.731 | 0.539 | **0.779** |
| census | 0.647 | 0.626 | **0.673** | 0.606 | 0.671 | 0.641 | 0.654 |
| cover | 0.828 | 0.867 | 0.906 | 0.911 | 0.911 | 0.570 | **0.940** |
| donors | 0.800 | 0.773 | 0.824 | 0.664 | 0.816 | 0.708 | **0.838** |
| fault | **0.730** | 0.570 | 0.668 | 0.601 | 0.467 | 0.465 | 0.477 |
| fraud | 0.935 | 0.933 | 0.928 | 0.933 | **0.935** | 0.795 | 0.931 |
| glass | **0.868** | 0.777 | 0.790 | 0.749 | 0.764 | 0.764 | 0.825 |
| Hepatitis | 0.613 | 0.745 | 0.750 | 0.739 | 0.757 | 0.785 | **0.794** |
| http | 0.036 | **1.000** | 0.996 | 0.997 | 0.995 | 0.966 | 0.995 |
| InternetAds | **0.685** | 0.664 | 0.545 | 0.592 | 0.597 | 0.639 | 0.642 |
| Ionosphere | 0.914 | 0.822 | **0.919** | 0.799 | 0.809 | 0.770 | 0.804 |
| landsat | **0.586** | 0.473 | 0.470 | 0.442 | 0.357 | 0.487 | 0.387 |
| letter | **0.875** | 0.640 | 0.840 | 0.608 | 0.577 | 0.554 | 0.588 |
| Lymphography | 0.998 | **1.000** | 0.988 | 0.997 | 0.998 | 0.995 | 0.988 |
| magic.gamma | **0.811** | 0.721 | 0.736 | 0.682 | 0.704 | 0.671 | 0.718 |
| mammography | 0.845 | 0.864 | 0.870 | 0.823 | **0.880** | 0.570 | 0.851 |
| mnist | 0.813 | 0.790 | **0.856** | 0.763 | 0.809 | 0.732 | 0.854 |
| musk | 0.504 | 0.999 | 0.928 | 1.000 | **1.000** | 0.845 | 0.993 |
| optdigits | 0.432 | **0.737** | 0.499 | 0.630 | 0.506 | 0.597 | 0.599 |
| PageBlocks | 0.578 | 0.904 | 0.900 | 0.911 | 0.871 | **0.937** | 0.914 |
| pendigits | 0.721 | **0.953** | 0.794 | 0.791 | 0.922 | 0.793 | 0.924 |
| Pima | 0.632 | 0.676 | 0.648 | 0.661 | 0.660 | 0.670 | **0.680** |
| satellite | 0.687 | **0.714** | 0.633 | 0.642 | 0.600 | 0.644 | 0.624 |
| satimage-2 | 0.946 | 0.988 | 0.968 | **0.994** | 0.976 | 0.979 | 0.968 |
| shuttle | 0.749 | **0.998** | 0.993 | 0.873 | 0.996 | 0.749 | 0.995 |
| skin | 0.719 | 0.669 | 0.607 | 0.760 | 0.620 | **0.827** | 0.788 |
| smtp | 0.972 | 0.946 | 0.955 | 0.961 | **0.978** | 0.781 | 0.975 |
| SpamBase | **0.702** | 0.624 | 0.551 | 0.544 | 0.564 | 0.610 | 0.589 |
| speech | 0.485 | **0.494** | 0.476 | 0.470 | 0.471 | 0.483 | 0.486 |
| Stamps | 0.847 | 0.889 | 0.788 | 0.845 | 0.846 | **0.924** | 0.912 |
| thyroid | 0.955 | **0.979** | 0.930 | 0.885 | 0.935 | 0.933 | 0.970 |
| vertebral | 0.305 | 0.338 | 0.422 | 0.318 | 0.323 | **0.426** | 0.331 |
| vowels | **0.967** | 0.762 | 0.920 | 0.784 | 0.795 | 0.834 | 0.822 |
| Waveform | 0.758 | 0.725 | 0.638 | 0.614 | 0.687 | **0.885** | 0.701 |
| WBC | 0.994 | **0.994** | 0.965 | 0.992 | 0.992 | 0.981 | 0.973 |
| WDBC | **0.998** | 0.991 | 0.901 | 0.984 | 0.985 | 0.979 | 0.978 |
| Wilt | **0.699** | 0.463 | 0.529 | 0.646 | 0.624 | 0.695 | 0.533 |
| wine | **0.995** | 0.773 | 0.481 | 0.688 | 0.696 | 0.753 | 0.720 |
| WPBC | **0.568** | 0.516 | 0.484 | 0.493 | 0.508 | 0.508 | 0.544 |
| yeast | 0.406 | 0.401 | **0.421** | 0.415 | 0.397 | 0.419 | 0.415 |
| **mean** | 0.732 | 0.763 | 0.748 | 0.736 | 0.751 | 0.732 | 0.768 |

</details>

All sixteen columns per dataset, the average precision and the 17 tests are in
[`results/extended_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/extended_tables.md) and
`results/extended_results.csv`.

### 4.2 Time series: synthetic series, SKAB and NAB

#### All 51 versions

The tests of the twenty-four versions that were added in December 2026 are in Sections 4.3.7, 4.3.8, 4.3.10,
4.3.12 and 4.3.15.

Mean point-wise ROC-AUC, trained / zero-epoch control, 5 seeds, block masking for the versions that hide
patches. `pred` is the default score. `straight`, `subjepa`, `motionjepa`, `logcosh`, `tdcare`,
`intact-4od-jepa`, `rewm`, `migreg` and `atlas` have the network of `lewm` and share its control, and
`pireg` has the network of the default version and shares its control. `adajepa` has the
fitted weights of `straight`; its control is the untrained network of `lewm` that learns while it scores.

| version | group | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | S | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| `vicreg` | S | 0.935 / 0.798 | 0.928 / 0.932 | 0.933 / 0.877 | 0.829 / 0.831 | 0.830 / 0.828 | 0.829 / 0.829 | 0.576 / 0.671 | 0.587 / 0.619 | 0.590 / 0.658 |
| `kerjepa` | S | 0.950 / 0.798 | 0.927 / 0.932 | 0.941 / 0.877 | 0.829 / 0.831 | 0.824 / 0.828 | 0.826 / 0.829 | 0.633 / 0.671 | 0.630 / 0.619 | 0.632 / 0.658 |
| `lpjepa` | S | 0.898 / 0.792 | 0.904 / 0.892 | 0.901 / 0.856 | 0.828 / 0.825 | 0.825 / 0.819 | 0.827 / 0.821 | 0.600 / 0.678 | 0.598 / 0.635 | 0.598 / 0.667 |
| `lambdajepa` | S | 0.932 / 0.798 | 0.912 / 0.932 | 0.923 / 0.877 | 0.828 / 0.831 | 0.830 / 0.828 | 0.829 / 0.829 | 0.592 / 0.671 | 0.620 / 0.619 | 0.603 / 0.658 |
| `pireg` | S | 0.873 / 0.798 | 0.930 / 0.932 | 0.904 / 0.877 | 0.846 / 0.831 | 0.823 / 0.828 | 0.831 / 0.829 | 0.710 / 0.671 | 0.633 / 0.619 | 0.668 / 0.658 |
| `ijepa` | E | 0.885 / 0.519 | 0.904 / 0.891 | 0.901 / 0.879 | 0.431 / 0.422 | 0.530 / 0.749 | 0.472 / 0.710 | 0.614 / 0.521 | 0.589 / 0.552 | 0.609 / 0.536 |
| `tsjepa` | E | 0.931 / 0.485 | 0.923 / 0.925 | 0.935 / 0.907 | 0.442 / 0.561 | 0.689 / 0.736 | 0.646 / 0.738 | 0.585 / 0.483 | 0.711 / 0.720 | 0.677 / 0.721 |
| `tjepa` | E | 0.928 / 0.488 | 0.925 / 0.938 | 0.935 / 0.928 | 0.671 / 0.426 | 0.659 / 0.617 | 0.677 / 0.566 | 0.684 / 0.530 | 0.604 / 0.564 | 0.658 / 0.552 |
| `vjepa` | E | 0.874 / 0.519 | 0.898 / 0.891 | 0.894 / 0.879 | 0.459 / 0.422 | 0.575 / 0.749 | 0.504 / 0.710 | 0.614 / 0.521 | 0.580 / 0.552 | 0.603 / 0.536 |
| `vjepa21` | E | 0.860 / 0.455 | 0.891 / 0.891 | 0.885 / 0.878 | 0.619 / 0.458 | 0.581 / 0.749 | 0.653 / 0.667 | 0.600 / 0.479 | 0.573 / 0.552 | 0.593 / 0.524 |
| `cjepa` | E | 0.888 / 0.519 | 0.906 / 0.891 | 0.903 / 0.879 | 0.419 / 0.422 | 0.533 / 0.749 | 0.469 / 0.710 | 0.612 / 0.521 | 0.591 / 0.552 | 0.610 / 0.536 |
| `sjepa` | E | 0.885 / 0.493 | 0.905 / 0.891 | 0.902 / 0.880 | 0.436 / 0.396 | 0.545 / 0.749 | 0.483 / 0.686 | 0.612 / 0.547 | 0.589 / 0.552 | 0.608 / 0.541 |
| `salt` | E | 0.919 / 0.531 | 0.928 / 0.932 | 0.959 / 0.911 | 0.605 / 0.421 | 0.823 / 0.828 | 0.823 / 0.828 | 0.676 / 0.488 | 0.633 / 0.619 | 0.669 / 0.621 |
| `njepa` | E | 0.879 / 0.519 | 0.932 / 0.891 | 0.951 / 0.879 | 0.464 / 0.422 | 0.738 / 0.749 | 0.609 / 0.710 | 0.674 / 0.521 | 0.628 / 0.552 | 0.667 / 0.536 |
| `gmmjepa` | E | 0.896 / 0.519 | 0.900 / 0.891 | 0.905 / 0.879 | 0.673 / 0.422 | 0.771 / 0.749 | 0.798 / 0.710 | 0.664 / 0.521 | 0.582 / 0.552 | 0.630 / 0.536 |
| `variational` | E | 0.885 / 0.483 | 0.895 / 0.891 | 0.895 / 0.885 | 0.728 / 0.449 | 0.718 / 0.749 | 0.740 / 0.698 | 0.616 / 0.513 | 0.581 / 0.552 | 0.606 / 0.541 |
| `phijepa` | E | 0.885 / 0.527 | 0.904 / 0.891 | 0.899 / 0.877 | 0.603 / 0.570 | 0.560 / 0.749 | 0.589 / 0.750 | 0.589 / 0.473 | 0.592 / 0.552 | 0.604 / 0.531 |
| `ststjepa` | E | 0.907 / 0.795 | 0.921 / 0.932 | 0.916 / 0.874 | 0.829 / 0.831 | 0.822 / 0.828 | 0.825 / 0.829 | 0.700 / 0.683 | 0.633 / 0.619 | 0.661 / 0.660 |
| `harjepa` | E | 0.814 / 0.798 | 0.931 / 0.932 | 0.882 / 0.877 | 0.833 / 0.831 | 0.830 / 0.828 | 0.830 / 0.829 | 0.695 / 0.671 | 0.621 / 0.619 | 0.660 / 0.658 |
| `hitsjepa` | E | 0.859 / 0.507 | 0.881 / 0.891 | 0.880 / 0.876 | 0.618 / 0.398 | 0.352 / 0.749 | 0.510 / 0.703 | 0.607 / 0.552 | 0.635 / 0.552 | 0.635 / 0.539 |
| `rejepa` | E | 0.816 / 0.455 | 0.892 / 0.891 | 0.906 / 0.878 | 0.584 / 0.458 | 0.568 / 0.749 | 0.638 / 0.667 | 0.616 / 0.479 | 0.578 / 0.552 | 0.607 / 0.524 |
| `madjepa` | E | 0.930 / 0.802 | 0.896 / 0.891 | 0.920 / 0.942 | 0.840 / 0.839 | 0.610 / 0.749 | 0.840 / 0.839 | 0.650 / 0.653 | 0.571 / 0.552 | 0.624 / 0.630 |
| `glimpse` | E | 0.895 / 0.493 | 0.933 / 0.937 | 0.925 / 0.837 | 0.669 / 0.622 | 0.909 / 0.881 | 0.909 / 0.881 | 0.582 / 0.517 | 0.722 / 0.700 | 0.679 / 0.669 |
| `decjepa` | E | 0.869 / 0.507 | 0.895 / 0.891 | 0.889 / 0.876 | 0.610 / 0.398 | 0.698 / 0.749 | 0.671 / 0.703 | 0.606 / 0.552 | 0.584 / 0.552 | 0.604 / 0.538 |
| `lenepa` | N | 0.758 / 0.809 | 0.939 / 0.934 | 0.911 / 0.907 | 0.496 / 0.467 | 0.849 / 0.885 | 0.843 / 0.879 | 0.434 / 0.589 | 0.657 / 0.590 | 0.554 / 0.606 |
| `lewm` | N | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| `subjepa` | N | 0.946 / 0.799 | 0.942 / 0.943 | 0.951 / 0.888 | 0.762 / 0.810 | 0.852 / 0.873 | 0.835 / 0.868 | 0.640 / 0.661 | 0.643 / 0.642 | 0.658 / 0.662 |
| `straight` | N | 0.894 / 0.799 | 0.938 / 0.943 | 0.936 / 0.888 | 0.632 / 0.810 | 0.756 / 0.873 | 0.701 / 0.868 | 0.622 / 0.661 | 0.646 / 0.642 | 0.665 / 0.662 |
| `motionjepa` | N | 0.936 / 0.799 | 0.940 / 0.943 | 0.949 / 0.888 | 0.795 / 0.810 | 0.881 / 0.873 | 0.853 / 0.868 | 0.627 / 0.661 | 0.642 / 0.642 | 0.656 / 0.662 |
| `hepa` | N | 0.838 / 0.658 | 0.940 / 0.940 | 0.922 / 0.863 | 0.780 / 0.874 | 0.864 / 0.876 | 0.858 / 0.871 | 0.668 / 0.689 | 0.640 / 0.658 | 0.671 / 0.709 |
| `cfjepa` | N | 0.816 / 0.602 | 0.853 / 0.880 | 0.859 / 0.850 | 0.206 / 0.475 | 0.853 / 0.833 | 0.827 / 0.824 | 0.689 / 0.503 | 0.797 / 0.792 | 0.761 / 0.725 |
| `logcosh` | N | 0.934 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.714 / 0.810 | 0.863 / 0.873 | 0.834 / 0.868 | 0.619 / 0.661 | 0.642 / 0.642 | 0.655 / 0.662 |
| `lindjepa` | N | 0.930 / 0.845 | 0.940 / 0.943 | 0.946 / 0.914 | 0.663 / 0.754 | 0.876 / 0.873 | 0.864 / 0.867 | 0.623 / 0.550 | 0.643 / 0.642 | 0.655 / 0.591 |
| `svreg` | N | 0.920 / 0.870 | 0.941 / 0.943 | 0.946 / 0.918 | 0.481 / 0.545 | 0.915 / 0.873 | 0.909 / 0.867 | 0.620 / 0.557 | 0.637 / 0.642 | 0.653 / 0.616 |
| `sadl` | N | 0.915 / 0.578 | 0.937 / 0.934 | 0.944 / 0.852 | 0.295 / 0.734 | 0.575 / 0.813 | 0.500 / 0.807 | 0.590 / 0.603 | 0.644 / 0.649 | 0.637 / 0.639 |
| `midjepa` | N | 0.768 / 0.738 | 0.940 / 0.943 | 0.896 / 0.925 | 0.520 / 0.490 | 0.861 / 0.873 | 0.848 / 0.861 | 0.600 / 0.667 | 0.642 / 0.642 | 0.666 / 0.683 |
| `dpc` | N | 0.912 / 0.500 | 0.955 / 0.952 | 0.948 / 0.924 | 0.280 / 0.503 | 0.484 / 0.650 | 0.394 / 0.642 | 0.552 / 0.545 | 0.623 / 0.584 | 0.609 / 0.623 |
| `scorejepa` | N | 0.839 / 0.761 | 0.942 / 0.943 | 0.897 / 0.863 | 0.764 / 0.809 | 0.879 / 0.873 | 0.850 / 0.867 | 0.618 / 0.593 | 0.643 / 0.642 | 0.644 / 0.621 |
| `strokejepa` | N | 0.920 / 0.486 | 0.936 / 0.937 | 0.938 / 0.910 | 0.542 / 0.574 | 0.682 / 0.632 | 0.660 / 0.655 | 0.622 / 0.513 | 0.585 / 0.588 | 0.615 / 0.605 |
| `tdcare` | N | 0.927 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.659 / 0.810 | 0.769 / 0.873 | 0.735 / 0.868 | 0.620 / 0.661 | 0.642 / 0.642 | 0.649 / 0.662 |
| `intact-4od-jepa` | N | 0.931 / 0.799 | 0.941 / 0.943 | 0.948 / 0.888 | 0.670 / 0.810 | 0.890 / 0.873 | 0.855 / 0.868 | 0.617 / 0.661 | 0.640 / 0.642 | 0.653 / 0.662 |
| `adajepa` | N | 0.864 / 0.830 | 0.938 / 0.939 | 0.926 / 0.905 | 0.368 / 0.318 | 0.793 / 0.887 | 0.624 / 0.753 | 0.676 / 0.586 | 0.659 / 0.670 | 0.691 / 0.664 |
| `rewm` | N | 0.928 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.762 / 0.810 | 0.877 / 0.873 | 0.856 / 0.868 | 0.605 / 0.661 | 0.642 / 0.642 | 0.651 / 0.662 |
| `migreg` | N | 0.937 / 0.799 | 0.941 / 0.943 | 0.950 / 0.888 | 0.743 / 0.810 | 0.854 / 0.873 | 0.838 / 0.868 | 0.625 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| `apjepa` | N | 0.922 / 0.890 | 0.943 / 0.943 | 0.936 / 0.923 | 0.867 / 0.789 | 0.865 / 0.873 | 0.869 / 0.864 | 0.589 / 0.607 | 0.643 / 0.642 | 0.629 / 0.639 |
| `phasejepa` | N | 0.845 / 0.804 | 0.947 / 0.945 | 0.918 / 0.887 | 0.845 / 0.841 | 0.819 / 0.828 | 0.814 / 0.826 | 0.621 / 0.686 | 0.649 / 0.648 | 0.669 / 0.678 |
| `atlas` | N | 0.939 / 0.799 | 0.940 / 0.943 | 0.950 / 0.888 | 0.767 / 0.810 | 0.885 / 0.873 | 0.842 / 0.868 | 0.594 / 0.661 | 0.641 / 0.642 | 0.647 / 0.662 |
| `l2wm` | N | 0.849 / 0.795 | 0.941 / 0.943 | 0.897 / 0.884 | 0.765 / 0.490 | 0.873 / 0.873 | 0.765 / 0.867 | 0.593 / 0.577 | 0.642 / 0.642 | 0.648 / 0.636 |
| `ananke` | N | 0.934 / 0.872 | 0.932 / 0.939 | 0.939 / 0.918 | 0.607 / 0.591 | 0.624 / 0.569 | 0.608 / 0.594 | 0.602 / 0.556 | 0.640 / 0.644 | 0.636 / 0.618 |
| `scjepa` | C | 0.916 / 0.556 | 0.942 / 0.945 | 0.945 / 0.899 | 0.482 / 0.472 | 0.475 / 0.501 | 0.482 / 0.497 | 0.576 / 0.489 | 0.530 / 0.527 | 0.545 / 0.523 |

* **Training is what makes the default score work on the synthetic series** (0.941 against 0.798, better
  on all 15 series), where the anomalies break temporal structure. On SKAB and NAB it adds nothing
  measurable.
* **No version is clearly better than the default.** `kerjepa` is level with it on all three benchmarks
  and fits in about half the time. `kerjepa`, `ststjepa` and `madjepa` are significantly ahead on SKAB, by
  0.015 at most; no version is ahead with significance on the synthetic series or on NAB, where several are
  numerically ahead on seven series (`pireg` 0.710, `ststjepa` 0.700, `harjepa` 0.695, `cfjepa` 0.689).
  `apjepa`, `pireg` and `phasejepa` have the highest SKAB means of the table (0.867, 0.846 and 0.845).
  `apjepa` and `phasejepa` are not separated from the default there after the correction of their planned
  tests, and both are behind it on the synthetic series (Section 4.3.12). `pireg` is ahead of the default
  on SKAB, on 14 of the 16 files, and its lower mean on the synthetic series (0.873) is not separated from
  the default's after the correction (Section 4.3.15).
* **On SKAB the split follows the normalisation of the prediction target, not the regulariser and not
  the EMA teacher.** The test recordings are in a different operating regime than the training recording.
  Of the 24 versions that hide patches, the seven whose targets are not normalised have 0.825 to 0.833
  there, and sixteen of the seventeen others 0.42 to 0.73; the seventeenth, `madjepa`, adds two further
  parts to its score and has 0.840. `tjepa` with `encoder_norm=False` recovers (0.836, checked
  on SKAB only).
* **The versions that predict the next patch** (`lewm`, `subjepa`, `motionjepa`, `straight`, `hepa`) are
  below the default on SKAB with `pred` (0.632 to 0.795 against 0.825), and their `embed` score is not
  (0.756 to 0.881). The eleven versions of group N that were added up to the middle of December are below
  it too (0.280 to 0.764); the lowest is `adajepa` (0.368), whose anomalous stretches end up with lower
  scores than the rest (Section 4.3.10). Of the four of Section 4.3.12, `rewm` and `migreg`, which are
  `lewm` with one change, are below it as well (0.762 and 0.743), and `apjepa` and `phasejepa`, which have
  no Transformer over the patches, are not (0.867 and 0.845). The three of Section 4.3.15 that predict the
  next patch, `atlas`, `l2wm` and `ananke`, are below it (0.767, 0.765 and 0.607), although `l2wm` has no
  Transformer either.
* **The prediction-error score of `lenepa` and `cfjepa` does not work in this detector; their `embed`
  score does** (0.939 / 0.849 / 0.657 and 0.853 / 0.853 / 0.797). The `embed` score of the `cfjepa`
  network has the highest NAB score of any version, 0.797 trained and 0.792 untrained.
* **`scjepa` is at chance on SKAB** (0.482), and at 0.782 with its normalisation switched off
  (Section 4.4).
* The EMA versions fit about two to four times faster than `lejepa` on the synthetic series (indicative
  timings).

#### The five scores, PyOD's detectors and the controls without a network

Default version, mean point-wise ROC-AUC, trained / untrained, 5 seeds. The default patch gives 12 tokens
a window on the synthetic series and SKAB and 10 on NAB.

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

* On the synthetic series `window` and `multiscale` are behind `pred`, most on point anomalies (`window`
  0.742 against 0.954). On SKAB they are ahead. NAB has seven series and decides nothing; `window` is at
  0.94 to 0.99 on two of them and below 0.5 on three.
* The rule for reading this run was fixed before it: a score that is behind `pred` on the synthetic
  series or on SKAB does not become the default. `score='pred'` stays the default.
* Against PyOD: the default score is ahead of windowed `KNN` and `AutoEncoder` on the synthetic series,
  behind `KNN` on SKAB, behind both on NAB.
* Outside the plan: a Gaussian on raw patches, without any network, is the best row on the synthetic
  series and is above the default detector on all 16 SKAB files.

<details>
<summary>The synthetic series by kind of anomaly (not in the tests)</summary>

Mean ROC-AUC of the trained detector, five series of each kind.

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

</details>

The tests, the average precision and the NAB series one by one are in
[`results/ts_window_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/ts_window_tables.md); the tests of the versions in
[`results/ts_versions_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/ts_versions_tables.md) and
[`results/tsb_more_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_more_tables.md).

### 4.3 Time series: TSB-AD, 1070 series

[TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (Liu and Paparrizos, NeurIPS 2024) is the largest
benchmark of the study: 200 multivariate and 870 univariate series, the longest with 900,000 timestamps.
Everything below is at the class defaults, untuned, with one seed (42); the default version also ran with
two more seeds on the evaluation lists and `straight` with two more on all lists. Section 4.3.9 repeats
the comparison of the first 37 versions with two more seeds for all of them, Section 4.3.10 has the six
versions that followed, Section 4.3.11 lists all 51 with three seeds, and Section 4.3.12 has four of late
December. Section 4.3.13 leaves TSB-AD for two further real datasets, Section 4.3.14 tests three rules
for channels that are constant in the training data, and Section 4.3.15 has the four newest versions.

#### 4.3.1 All 51 versions with the default score

Mean over all 200 multivariate series, trained versions unless a row says otherwise, sorted by VUS-PR;
the highest value of a column is bold.

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `straight` | 1 | **0.429** | **0.798** | **0.395** | **0.767** | **0.459** | 0.728 | **0.629** | 0.377 | 0.854 |
| `hepa` | 2 | 0.421 | 0.771 | 0.392 | 0.750 | 0.436 | 0.603 | 0.520 | **0.411** | 0.832 |
| `lindjepa` | 3 | 0.401 | 0.777 | 0.360 | 0.742 | 0.417 | 0.672 | 0.566 | 0.328 | 0.840 |
| `adajepa` | 4 | 0.394 | 0.788 | 0.353 | 0.760 | 0.396 | 0.738 | 0.566 | 0.305 | 0.842 |
| `intact-4od-jepa` | 5 | 0.393 | 0.755 | 0.360 | 0.725 | 0.409 | 0.634 | 0.557 | 0.354 | 0.837 |
| `atlas` | 6 | 0.393 | 0.767 | 0.363 | 0.739 | 0.416 | 0.632 | 0.552 | 0.362 | 0.837 |
| `sadl` | 7 | 0.393 | 0.760 | 0.361 | 0.728 | 0.412 | 0.614 | 0.551 | 0.340 | 0.831 |
| `lewm` | 8 | 0.392 | 0.761 | 0.362 | 0.734 | 0.414 | 0.632 | 0.554 | 0.359 | 0.838 |
| `migreg` | 9 | 0.392 | 0.761 | 0.362 | 0.734 | 0.415 | 0.630 | 0.555 | 0.359 | 0.837 |
| `midjepa` | 10 | 0.391 | 0.772 | 0.348 | 0.745 | 0.399 | 0.678 | 0.544 | 0.309 | 0.829 |
| `tdcare` | 11 | 0.390 | 0.773 | 0.359 | 0.744 | 0.411 | 0.677 | 0.559 | 0.355 | 0.835 |
| `motionjepa` | 12 | 0.389 | 0.762 | 0.358 | 0.733 | 0.411 | 0.637 | 0.554 | 0.356 | 0.837 |
| `l2wm` | 13 | 0.388 | 0.784 | 0.340 | 0.758 | 0.417 | 0.586 | 0.473 | 0.331 | 0.809 |
| `logcosh` | 14 | 0.388 | 0.762 | 0.356 | 0.733 | 0.411 | 0.634 | 0.546 | 0.351 | 0.837 |
| `rewm` | 15 | 0.385 | 0.755 | 0.355 | 0.727 | 0.409 | 0.627 | 0.552 | 0.356 | 0.836 |
| `svreg` | 16 | 0.385 | 0.756 | 0.339 | 0.717 | 0.393 | 0.642 | 0.544 | 0.293 | 0.832 |
| `subjepa` | 17 | 0.385 | 0.758 | 0.357 | 0.729 | 0.411 | 0.634 | 0.552 | 0.356 | 0.836 |
| `phasejepa` | 18 | 0.382 | 0.727 | 0.346 | 0.695 | 0.398 | 0.638 | 0.518 | 0.328 | 0.819 |
| `apjepa` | 19 | 0.371 | 0.741 | 0.339 | 0.710 | 0.393 | 0.671 | 0.546 | 0.332 | 0.827 |
| `madjepa` | 20 | 0.365 | 0.756 | 0.339 | 0.731 | 0.389 | 0.615 | 0.530 | 0.351 | 0.830 |
| `vicreg` | 21 | 0.363 | 0.748 | 0.338 | 0.721 | 0.388 | 0.619 | 0.534 | 0.350 | 0.831 |
| `scorejepa` | 22 | 0.363 | 0.744 | 0.335 | 0.713 | 0.387 | 0.617 | 0.539 | 0.344 | 0.827 |
| `ststjepa` | 23 | 0.358 | 0.747 | 0.332 | 0.720 | 0.383 | 0.620 | 0.527 | 0.346 | 0.831 |
| `lambdajepa` | 24 | 0.357 | 0.745 | 0.331 | 0.718 | 0.382 | 0.620 | 0.533 | 0.353 | 0.832 |
| `lpjepa` | 25 | 0.356 | 0.725 | 0.332 | 0.695 | 0.383 | 0.615 | 0.537 | 0.366 | 0.835 |
| `lejepa` (default) | 26 | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| `kerjepa` | 27 | 0.351 | 0.741 | 0.325 | 0.713 | 0.377 | 0.615 | 0.518 | 0.342 | 0.827 |
| `pireg` | 28 | 0.351 | 0.742 | 0.324 | 0.715 | 0.376 | 0.607 | 0.515 | 0.344 | 0.824 |
| `glimpse` | 29 | 0.350 | 0.774 | 0.311 | 0.741 | 0.368 | 0.715 | 0.574 | 0.372 | 0.850 |
| `lenepa` | 30 | 0.348 | 0.713 | 0.300 | 0.669 | 0.359 | 0.654 | 0.507 | 0.270 | 0.824 |
| `lejepa`, untrained | 31 | 0.347 | 0.728 | 0.322 | 0.700 | 0.371 | 0.603 | 0.507 | 0.337 | 0.821 |
| `harjepa` | 32 | 0.347 | 0.727 | 0.321 | 0.699 | 0.370 | 0.600 | 0.506 | 0.338 | 0.819 |
| `tsjepa` | 33 | 0.334 | 0.754 | 0.299 | 0.724 | 0.352 | 0.691 | 0.570 | 0.368 | **0.855** |
| `ananke` | 34 | 0.316 | 0.745 | 0.277 | 0.709 | 0.347 | 0.641 | 0.521 | 0.315 | 0.822 |
| `tjepa` | 35 | 0.311 | 0.762 | 0.265 | 0.735 | 0.335 | 0.690 | 0.500 | 0.318 | 0.840 |
| `salt` | 36 | 0.310 | 0.751 | 0.264 | 0.719 | 0.333 | 0.669 | 0.490 | 0.307 | 0.830 |
| TSB-AD's PCA (window 1), re-run | 37 | 0.309 | 0.731 | 0.308 | 0.694 | 0.369 | **0.791** | 0.614 | 0.300 | 0.854 |
| `phijepa` | 38 | 0.308 | 0.759 | 0.264 | 0.734 | 0.329 | 0.676 | 0.512 | 0.319 | 0.844 |
| `variational` | 39 | 0.305 | 0.759 | 0.262 | 0.725 | 0.332 | 0.671 | 0.515 | 0.329 | 0.844 |
| `sjepa` | 40 | 0.302 | 0.754 | 0.258 | 0.722 | 0.320 | 0.665 | 0.503 | 0.314 | 0.837 |
| `cjepa` | 41 | 0.301 | 0.752 | 0.259 | 0.720 | 0.322 | 0.670 | 0.500 | 0.310 | 0.838 |
| `vjepa21` | 42 | 0.297 | 0.756 | 0.249 | 0.719 | 0.318 | 0.657 | 0.481 | 0.286 | 0.830 |
| `ijepa` | 43 | 0.295 | 0.749 | 0.252 | 0.717 | 0.316 | 0.673 | 0.499 | 0.302 | 0.835 |
| `hitsjepa` | 44 | 0.289 | 0.737 | 0.249 | 0.702 | 0.313 | 0.690 | 0.518 | 0.306 | 0.831 |
| `rejepa` | 45 | 0.286 | 0.738 | 0.238 | 0.701 | 0.311 | 0.658 | 0.460 | 0.295 | 0.823 |
| `vjepa` | 46 | 0.286 | 0.747 | 0.243 | 0.714 | 0.310 | 0.674 | 0.482 | 0.298 | 0.826 |
| `gmmjepa` | 47 | 0.279 | 0.739 | 0.231 | 0.701 | 0.301 | 0.647 | 0.446 | 0.284 | 0.815 |
| `njepa` | 48 | 0.274 | 0.729 | 0.231 | 0.692 | 0.297 | 0.660 | 0.452 | 0.300 | 0.820 |
| `decjepa` | 49 | 0.267 | 0.733 | 0.220 | 0.697 | 0.295 | 0.657 | 0.437 | 0.287 | 0.819 |
| `strokejepa` | 50 | 0.265 | 0.755 | 0.212 | 0.709 | 0.305 | 0.716 | 0.488 | 0.275 | 0.824 |
| `cfjepa` | 51 | 0.265 | 0.708 | 0.210 | 0.672 | 0.285 | 0.622 | 0.462 | 0.290 | 0.827 |
| `dpc` | 52 | 0.218 | 0.708 | 0.169 | 0.664 | 0.253 | 0.668 | 0.433 | 0.247 | 0.810 |
| `scjepa` | 53 | 0.128 | 0.602 | 0.079 | 0.543 | 0.138 | 0.711 | 0.273 | 0.204 | 0.752 |

The same for all 870 univariate series:

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `apjepa` | 1 | **0.373** | 0.801 | **0.320** | 0.756 | **0.361** | 0.580 | 0.483 | 0.371 | 0.856 |
| `adajepa` | 2 | 0.357 | **0.838** | 0.315 | **0.799** | 0.353 | 0.602 | 0.477 | 0.381 | 0.858 |
| `ananke` | 3 | 0.353 | 0.818 | 0.268 | 0.769 | 0.329 | 0.568 | 0.456 | 0.339 | 0.853 |
| `lenepa` | 4 | 0.348 | 0.808 | 0.248 | 0.739 | 0.309 | 0.577 | 0.458 | 0.322 | **0.864** |
| `lindjepa` | 5 | 0.338 | 0.829 | 0.241 | 0.772 | 0.311 | 0.567 | 0.461 | 0.319 | 0.863 |
| `midjepa` | 6 | 0.335 | 0.800 | 0.309 | 0.748 | 0.341 | 0.560 | 0.449 | 0.358 | 0.837 |
| `svreg` | 7 | 0.330 | 0.827 | 0.235 | 0.767 | 0.299 | 0.563 | 0.441 | 0.295 | 0.860 |
| `vicreg` | 8 | 0.322 | 0.817 | 0.311 | 0.777 | 0.349 | 0.551 | 0.461 | **0.387** | 0.846 |
| `intact-4od-jepa` | 9 | 0.314 | 0.825 | 0.287 | 0.782 | 0.333 | 0.569 | 0.477 | 0.362 | 0.851 |
| `l2wm` | 10 | 0.310 | 0.796 | 0.277 | 0.733 | 0.325 | 0.456 | 0.386 | 0.299 | 0.821 |
| `scorejepa` | 11 | 0.309 | 0.792 | 0.302 | 0.741 | 0.339 | 0.551 | 0.459 | 0.367 | 0.836 |
| `straight` | 12 | 0.308 | 0.821 | 0.281 | 0.779 | 0.328 | 0.552 | 0.456 | 0.352 | 0.844 |
| `dpc` | 13 | 0.304 | 0.818 | 0.273 | 0.772 | 0.330 | **0.606** | 0.471 | 0.353 | 0.843 |
| `sadl` | 14 | 0.303 | 0.814 | 0.289 | 0.753 | 0.339 | 0.582 | **0.491** | 0.360 | 0.846 |
| `lewm` | 15 | 0.296 | 0.818 | 0.272 | 0.772 | 0.320 | 0.557 | 0.464 | 0.347 | 0.844 |
| `madjepa` | 16 | 0.296 | 0.805 | 0.290 | 0.761 | 0.328 | 0.532 | 0.436 | 0.362 | 0.834 |
| `lambdajepa` | 17 | 0.295 | 0.792 | 0.286 | 0.745 | 0.323 | 0.520 | 0.429 | 0.366 | 0.833 |
| `migreg` | 18 | 0.295 | 0.817 | 0.272 | 0.770 | 0.321 | 0.560 | 0.467 | 0.347 | 0.845 |
| `atlas` | 19 | 0.294 | 0.818 | 0.274 | 0.772 | 0.321 | 0.556 | 0.464 | 0.349 | 0.846 |
| `subjepa` | 20 | 0.292 | 0.812 | 0.271 | 0.765 | 0.316 | 0.554 | 0.458 | 0.345 | 0.843 |
| `logcosh` | 21 | 0.288 | 0.815 | 0.264 | 0.768 | 0.311 | 0.549 | 0.454 | 0.338 | 0.841 |
| `rewm` | 22 | 0.287 | 0.807 | 0.263 | 0.759 | 0.310 | 0.546 | 0.451 | 0.340 | 0.839 |
| `glimpse` | 23 | 0.287 | 0.803 | 0.271 | 0.754 | 0.317 | 0.540 | 0.435 | 0.350 | 0.834 |
| `strokejepa` | 24 | 0.287 | 0.831 | 0.239 | 0.792 | 0.310 | 0.597 | 0.451 | 0.338 | 0.842 |
| `motionjepa` | 25 | 0.287 | 0.815 | 0.265 | 0.768 | 0.313 | 0.550 | 0.454 | 0.340 | 0.841 |
| `tdcare` | 26 | 0.274 | 0.809 | 0.257 | 0.759 | 0.303 | 0.539 | 0.444 | 0.332 | 0.837 |
| `ststjepa` | 27 | 0.268 | 0.795 | 0.256 | 0.744 | 0.299 | 0.510 | 0.409 | 0.345 | 0.826 |
| `kerjepa` | 28 | 0.267 | 0.791 | 0.259 | 0.745 | 0.299 | 0.495 | 0.396 | 0.341 | 0.822 |
| `lejepa` (default) | 29 | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| TSB-AD's Sub-PCA, re-run | 30 | 0.265 | 0.684 | 0.225 | 0.642 | 0.265 | 0.377 | 0.322 | 0.297 | 0.807 |
| `lpjepa` | 31 | 0.262 | 0.771 | 0.251 | 0.724 | 0.293 | 0.497 | 0.405 | 0.346 | 0.825 |
| `hepa` | 32 | 0.260 | 0.767 | 0.241 | 0.726 | 0.279 | 0.446 | 0.360 | 0.345 | 0.819 |
| `tjepa` | 33 | 0.254 | 0.795 | 0.245 | 0.744 | 0.300 | 0.525 | 0.419 | 0.338 | 0.824 |
| `tsjepa` | 34 | 0.254 | 0.785 | 0.239 | 0.731 | 0.284 | 0.500 | 0.398 | 0.316 | 0.813 |
| `pireg` | 35 | 0.249 | 0.785 | 0.232 | 0.736 | 0.271 | 0.472 | 0.370 | 0.316 | 0.814 |
| `variational` | 36 | 0.249 | 0.826 | 0.224 | 0.791 | 0.292 | 0.539 | 0.418 | 0.340 | 0.837 |
| `cfjepa` | 37 | 0.241 | 0.755 | 0.208 | 0.700 | 0.251 | 0.435 | 0.342 | 0.287 | 0.808 |
| `hitsjepa` | 38 | 0.240 | 0.795 | 0.222 | 0.741 | 0.271 | 0.500 | 0.389 | 0.291 | 0.822 |
| `harjepa` | 39 | 0.238 | 0.749 | 0.220 | 0.695 | 0.257 | 0.434 | 0.341 | 0.297 | 0.804 |
| `lejepa`, untrained | 40 | 0.235 | 0.740 | 0.217 | 0.683 | 0.255 | 0.429 | 0.339 | 0.294 | 0.803 |
| `salt` | 41 | 0.233 | 0.797 | 0.218 | 0.741 | 0.274 | 0.507 | 0.380 | 0.293 | 0.815 |
| `phasejepa` | 42 | 0.231 | 0.736 | 0.217 | 0.675 | 0.253 | 0.454 | 0.353 | 0.302 | 0.810 |
| `phijepa` | 43 | 0.228 | 0.817 | 0.203 | 0.777 | 0.261 | 0.497 | 0.373 | 0.299 | 0.822 |
| `cjepa` | 44 | 0.224 | 0.800 | 0.201 | 0.760 | 0.257 | 0.500 | 0.377 | 0.295 | 0.824 |
| `ijepa` | 45 | 0.222 | 0.797 | 0.199 | 0.756 | 0.254 | 0.496 | 0.373 | 0.291 | 0.823 |
| `gmmjepa` | 46 | 0.220 | 0.797 | 0.203 | 0.749 | 0.259 | 0.498 | 0.370 | 0.278 | 0.812 |
| `sjepa` | 47 | 0.219 | 0.794 | 0.198 | 0.752 | 0.253 | 0.493 | 0.369 | 0.290 | 0.821 |
| `vjepa` | 48 | 0.212 | 0.797 | 0.189 | 0.754 | 0.244 | 0.481 | 0.357 | 0.283 | 0.818 |
| `decjepa` | 49 | 0.212 | 0.799 | 0.191 | 0.753 | 0.245 | 0.486 | 0.365 | 0.278 | 0.817 |
| `vjepa21` | 50 | 0.208 | 0.806 | 0.183 | 0.762 | 0.243 | 0.488 | 0.360 | 0.273 | 0.815 |
| `njepa` | 51 | 0.206 | 0.732 | 0.196 | 0.672 | 0.241 | 0.452 | 0.347 | 0.278 | 0.790 |
| `rejepa` | 52 | 0.168 | 0.756 | 0.145 | 0.690 | 0.202 | 0.428 | 0.289 | 0.228 | 0.767 |
| `scjepa` | 53 | 0.140 | 0.748 | 0.114 | 0.664 | 0.169 | 0.494 | 0.284 | 0.222 | 0.778 |

* **The default version is 26th of 51 by VUS-PR on the multivariate set and 29th on the univariate set.**
  The differences between neighbouring rows are mostly not significant.
* **`vicreg`, `lambdajepa` and `lewm` are significantly ahead of the default on both evaluation lists**,
  and again on the held-out lists (Section 4.3.2); `kerjepa` is level with it.
* **The ten versions `ststjepa`, `hepa`, `subjepa`, `straight`, `motionjepa`, `njepa`, `gmmjepa`,
  `variational`, `phijepa` and `harjepa`** were each tested against the default on each of the five lists:
  11 of the 50 tests ahead, 9 behind, 30 not separated. Training helps in 36 of their 50 tests against
  the untrained control and hurts in none.
* **The twenty-four versions that were added in December 2026** have their tests in Sections 4.3.7, 4.3.8,
  4.3.10, 4.3.12 and 4.3.15. Seven of them are among the first ten on the multivariate set (`lindjepa`,
  `adajepa`, `intact-4od-jepa`, `atlas`, `sadl`, `migreg`, `midjepa`) and eight on the univariate set
  (`apjepa`, `adajepa`, `ananke`, `lindjepa`, `midjepa`, `svreg`, `intact-4od-jepa`, `l2wm`). `apjepa` has
  the highest mean of the univariate set (0.373) and is first on the univariate tuning list, with its 48
  series (0.413; `vicreg` 0.410); none of the twenty-four is first on any of the four other lists.
* **`straight` is ahead of the default on all five lists, with each of three seeds, through one source
  dataset.** On the 25 GHL series it has 0.348, `strokejepa` 0.216 and every other version 0.045 or less;
  without them it has 0.441 and `lewm`, whose network it has, 0.446 (Section 4.4).
* **`hepa` is ahead on both evaluation lists and behind on U-Rest.** It gains on the ECG sets and SMAP and
  loses on YAHOO, WSD, IOPS, Stock and TAO.
* **`apjepa`, `adajepa`, `ananke` and `lenepa` lead the univariate table through U-Rest** (0.340, 0.337,
  0.330 and 0.342 there against 0.177 for the default; 0.413, 0.382, 0.382 and 0.356 against 0.378 on the
  evaluation list). The lead of `apjepa` is two source datasets, YAHOO and WSD, and most of it is there
  without training (Section 4.3.12); that of `ananke` is the same two, and is there without training as
  well (Section 4.3.15); that of `adajepa` is YAHOO (Section 4.3.10).
* **Versions with an EMA or frozen-teacher target and normalised targets need training and still end
  below the default.** The untrained `pred` score of the first eight of them is 0.09 to 0.23 on the
  evaluation lists, and trained they mostly end below the untrained default.
* **`scjepa` is the weakest of the 51 with the default score** (0.128 and 0.140) and behind the default
  on all five lists. Training helps it a little (0.015 to 0.075 on four lists). Its `embed` score has the
  highest value of any version on U-Rest (0.529) and is low on the other lists.
* **Training the default helps a little**: +0.004 on the multivariate and +0.032 on the univariate
  evaluation list, both significant.

<details>
<summary>Every version on each of the five lists (mean VUS-PR of <code>pred</code>, trained / untrained)</summary>

| version | group | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) | all multivariate (200) | all univariate (870) |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | S | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| `vicreg` | S | 0.360 / 0.347 | 0.390 / 0.353 | 0.417 / 0.346 | 0.410 / 0.304 | 0.242 / 0.146 | 0.363 / 0.347 | 0.322 / 0.235 |
| `kerjepa` | S | 0.350 / 0.347 | 0.363 / 0.353 | 0.379 / 0.346 | 0.336 / 0.304 | 0.177 / 0.146 | 0.351 / 0.347 | 0.267 / 0.235 |
| `lpjepa` | S | 0.353 / 0.347 | 0.378 / 0.353 | 0.367 / 0.345 | 0.317 / 0.300 | 0.179 / 0.143 | 0.356 / 0.348 | 0.262 / 0.233 |
| `lambdajepa` | S | 0.355 / 0.347 | 0.372 / 0.353 | 0.392 / 0.346 | 0.367 / 0.304 | 0.216 / 0.146 | 0.357 / 0.347 | 0.295 / 0.235 |
| `pireg` | S | 0.351 / 0.347 | 0.354 / 0.353 | 0.364 / 0.346 | 0.323 / 0.304 | 0.157 / 0.146 | 0.351 / 0.347 | 0.249 / 0.235 |
| `ijepa` | E | 0.288 / 0.135 | 0.359 / 0.159 | 0.315 / 0.141 | 0.305 / 0.127 | 0.144 / 0.048 | 0.295 / 0.137 | 0.222 / 0.090 |
| `tsjepa` | E | 0.333 / 0.174 | 0.343 / 0.236 | 0.354 / 0.128 | 0.329 / 0.134 | 0.171 / 0.043 | 0.334 / 0.180 | 0.254 / 0.082 |
| `tjepa` | E | 0.306 / 0.177 | 0.357 / 0.171 | 0.369 / 0.191 | 0.345 / 0.121 | 0.160 / 0.055 | 0.311 / 0.176 | 0.254 / 0.113 |
| `vjepa` | E | 0.279 / 0.135 | 0.349 / 0.159 | 0.305 / 0.141 | 0.295 / 0.127 | 0.135 / 0.048 | 0.286 / 0.137 | 0.212 / 0.090 |
| `vjepa21` | E | 0.292 / 0.144 | 0.345 / 0.182 | 0.295 / 0.226 | 0.306 / 0.141 | 0.133 / 0.063 | 0.297 / 0.148 | 0.208 / 0.133 |
| `cjepa` | E | 0.294 / 0.135 | 0.371 / 0.159 | 0.317 / 0.141 | 0.301 / 0.127 | 0.147 / 0.048 | 0.301 / 0.137 | 0.224 / 0.090 |
| `sjepa` | E | 0.293 / 0.135 | 0.376 / 0.164 | 0.313 / 0.149 | 0.302 / 0.134 | 0.141 / 0.048 | 0.302 / 0.138 | 0.219 / 0.093 |
| `salt` | E | 0.308 / 0.137 | 0.335 / 0.166 | 0.337 / 0.088 | 0.332 / 0.078 | 0.146 / 0.040 | 0.310 / 0.140 | 0.233 / 0.061 |
| `njepa` | E | 0.272 / 0.135 | 0.296 / 0.159 | 0.326 / 0.141 | 0.302 / 0.127 | 0.108 / 0.048 | 0.274 / 0.137 | 0.206 / 0.090 |
| `gmmjepa` | E | 0.271 / 0.135 | 0.350 / 0.159 | 0.324 / 0.141 | 0.318 / 0.127 | 0.133 / 0.048 | 0.279 / 0.137 | 0.220 / 0.090 |
| `variational` | E | 0.297 / 0.171 | 0.372 / 0.198 | 0.323 / 0.119 | 0.317 / 0.122 | 0.186 / 0.047 | 0.305 / 0.173 | 0.249 / 0.080 |
| `phijepa` | E | 0.299 / 0.120 | 0.383 / 0.169 | 0.316 / 0.082 | 0.315 / 0.084 | 0.154 / 0.036 | 0.308 / 0.124 | 0.228 / 0.057 |
| `ststjepa` | E | 0.356 / 0.347 | 0.370 / 0.353 | 0.386 / 0.346 | 0.346 / 0.306 | 0.172 / 0.148 | 0.358 / 0.348 | 0.268 / 0.236 |
| `harjepa` | E | 0.346 / 0.347 | 0.349 / 0.353 | 0.348 / 0.346 | 0.306 / 0.304 | 0.149 / 0.146 | 0.347 / 0.347 | 0.238 / 0.235 |
| `hitsjepa` | E | 0.285 / 0.123 | 0.325 / 0.155 | 0.360 / 0.226 | 0.329 / 0.172 | 0.143 / 0.053 | 0.289 / 0.126 | 0.240 / 0.129 |
| `rejepa` | E | 0.283 / 0.144 | 0.312 / 0.182 | 0.269 / 0.226 | 0.217 / 0.141 | 0.089 / 0.063 | 0.286 / 0.148 | 0.168 / 0.133 |
| `madjepa` | E | 0.362 / 0.348 | 0.396 / 0.352 | 0.401 / 0.348 | 0.373 / 0.305 | 0.210 / 0.152 | 0.365 / 0.349 | 0.296 / 0.239 |
| `glimpse` | E | 0.345 / 0.163 | 0.391 / 0.230 | 0.361 / 0.081 | 0.373 / 0.084 | 0.223 / 0.039 | 0.350 / 0.170 | 0.287 / 0.059 |
| `decjepa` | E | 0.257 / 0.123 | 0.356 / 0.155 | 0.305 / 0.226 | 0.306 / 0.172 | 0.133 / 0.053 | 0.267 / 0.126 | 0.212 / 0.129 |
| `lenepa` | N | 0.346 / 0.351 | 0.365 / 0.368 | 0.356 / 0.320 | 0.342 / 0.272 | 0.342 / 0.213 | 0.348 / 0.353 | 0.348 / 0.259 |
| `lewm` | N | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| `subjepa` | N | 0.380 / 0.369 | 0.426 / 0.391 | 0.397 / 0.309 | 0.401 / 0.304 | 0.203 / 0.143 | 0.385 / 0.371 | 0.292 / 0.219 |
| `straight` | N | 0.427 / 0.369 | 0.444 / 0.391 | 0.398 / 0.309 | 0.396 / 0.304 | 0.232 / 0.143 | 0.429 / 0.371 | 0.308 / 0.219 |
| `motionjepa` | N | 0.384 / 0.369 | 0.434 / 0.391 | 0.388 / 0.309 | 0.393 / 0.304 | 0.201 / 0.143 | 0.389 / 0.371 | 0.287 / 0.219 |
| `hepa` | N | 0.414 / 0.396 | 0.481 / 0.433 | 0.418 / 0.373 | 0.338 / 0.293 | 0.134 / 0.097 | 0.421 / 0.399 | 0.260 / 0.219 |
| `cfjepa` | N | 0.255 / 0.211 | 0.348 / 0.248 | 0.335 / 0.193 | 0.328 / 0.204 | 0.163 / 0.095 | 0.265 / 0.214 | 0.241 / 0.140 |
| `logcosh` | N | 0.383 / 0.369 | 0.426 / 0.391 | 0.387 / 0.309 | 0.400 / 0.304 | 0.203 / 0.143 | 0.388 / 0.371 | 0.288 / 0.219 |
| `lindjepa` | N | 0.395 / 0.366 | 0.453 / 0.385 | 0.390 / 0.357 | 0.362 / 0.331 | 0.297 / 0.279 | 0.401 / 0.368 | 0.338 / 0.313 |
| `svreg` | N | 0.379 / 0.352 | 0.437 / 0.380 | 0.372 / 0.345 | 0.340 / 0.339 | 0.298 / 0.306 | 0.385 / 0.355 | 0.330 / 0.323 |
| `sadl` | N | 0.386 / 0.348 | 0.448 / 0.384 | 0.408 / 0.230 | 0.367 / 0.201 | 0.219 / 0.114 | 0.393 / 0.352 | 0.303 / 0.166 |
| `midjepa` | N | 0.390 / 0.384 | 0.396 / 0.402 | 0.375 / 0.327 | 0.392 / 0.309 | 0.299 / 0.239 | 0.391 / 0.386 | 0.335 / 0.278 |
| `dpc` | N | 0.208 / 0.148 | 0.309 / 0.183 | 0.291 / 0.207 | 0.283 / 0.166 | 0.316 / 0.097 | 0.218 / 0.151 | 0.304 / 0.145 |
| `scorejepa` | N | 0.360 / 0.344 | 0.386 / 0.363 | 0.388 / 0.323 | 0.402 / 0.312 | 0.241 / 0.179 | 0.363 / 0.346 | 0.309 / 0.244 |
| `strokejepa` | N | 0.254 / 0.162 | 0.371 / 0.214 | 0.290 / 0.201 | 0.271 / 0.143 | 0.286 / 0.082 | 0.265 / 0.167 | 0.287 / 0.133 |
| `tdcare` | N | 0.385 / 0.369 | 0.431 / 0.391 | 0.373 / 0.309 | 0.382 / 0.304 | 0.190 / 0.143 | 0.390 / 0.371 | 0.274 / 0.219 |
| `intact-4od-jepa` | N | 0.388 / 0.369 | 0.435 / 0.391 | 0.407 / 0.309 | 0.406 / 0.304 | 0.236 / 0.143 | 0.393 / 0.371 | 0.314 / 0.219 |
| `adajepa` | N | 0.395 / 0.371 | 0.390 / 0.377 | 0.382 / 0.291 | 0.378 / 0.283 | 0.337 / 0.182 | 0.394 / 0.372 | 0.357 / 0.232 |
| `rewm` | N | 0.380 / 0.369 | 0.430 / 0.391 | 0.383 / 0.309 | 0.392 / 0.304 | 0.205 / 0.143 | 0.385 / 0.371 | 0.287 / 0.219 |
| `migreg` | N | 0.386 / 0.369 | 0.442 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.211 / 0.143 | 0.392 / 0.371 | 0.295 / 0.219 |
| `apjepa` | N | 0.370 / 0.367 | 0.382 / 0.368 | 0.413 / 0.383 | 0.413 / 0.377 | 0.340 / 0.320 | 0.371 / 0.367 | 0.373 / 0.348 |
| `phasejepa` | N | 0.376 / 0.377 | 0.444 / 0.410 | 0.360 / 0.361 | 0.314 / 0.310 | 0.127 / 0.118 | 0.382 / 0.381 | 0.231 / 0.226 |
| `atlas` | N | 0.388 / 0.369 | 0.441 / 0.391 | 0.396 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 | 0.393 / 0.371 | 0.294 / 0.219 |
| `l2wm` | N | 0.382 / 0.384 | 0.443 / 0.427 | 0.383 / 0.359 | 0.353 / 0.359 | 0.250 / 0.302 | 0.388 / 0.388 | 0.310 / 0.328 |
| `ananke` | N | 0.310 / 0.341 | 0.375 / 0.361 | 0.382 / 0.364 | 0.374 / 0.360 | 0.330 / 0.305 | 0.316 / 0.343 | 0.353 / 0.332 |
| `scjepa` | C | 0.122 / 0.107 | 0.184 / 0.164 | 0.150 / 0.116 | 0.150 / 0.118 | 0.132 / 0.056 | 0.128 / 0.112 | 0.140 / 0.084 |

</details>

<details>
<summary>The score <code>embed</code>: all versions, nine measures, multivariate and univariate</summary>

All 200 multivariate series:

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `cfjepa` | 1 | **0.444** | **0.784** | **0.415** | **0.763** | **0.462** | 0.569 | 0.517 | **0.439** | 0.833 |
| `glimpse` | 2 | 0.398 | 0.780 | 0.370 | 0.755 | 0.417 | 0.614 | 0.538 | 0.373 | 0.831 |
| `lenepa` | 3 | 0.382 | 0.762 | 0.354 | 0.728 | 0.408 | 0.664 | 0.559 | 0.357 | 0.832 |
| `hepa` | 4 | 0.382 | 0.762 | 0.351 | 0.731 | 0.405 | 0.630 | 0.540 | 0.356 | 0.827 |
| `rewm` | 5 | 0.369 | 0.744 | 0.343 | 0.714 | 0.398 | 0.620 | 0.541 | 0.364 | 0.833 |
| `lewm` | 6 | 0.369 | 0.744 | 0.343 | 0.713 | 0.397 | 0.620 | 0.541 | 0.360 | 0.833 |
| `lindjepa` | 7 | 0.369 | 0.743 | 0.342 | 0.713 | 0.397 | 0.618 | 0.536 | 0.361 | 0.832 |
| `midjepa` | 8 | 0.369 | 0.743 | 0.342 | 0.712 | 0.397 | 0.621 | 0.541 | 0.356 | 0.833 |
| `sadl` | 9 | 0.369 | 0.746 | 0.345 | 0.718 | 0.399 | 0.619 | 0.540 | 0.363 | 0.834 |
| `intact-4od-jepa` | 10 | 0.368 | 0.738 | 0.342 | 0.708 | 0.395 | 0.623 | 0.540 | 0.352 | 0.829 |
| `logcosh` | 11 | 0.368 | 0.742 | 0.342 | 0.711 | 0.396 | 0.620 | 0.538 | 0.356 | 0.832 |
| `tdcare` | 12 | 0.368 | 0.748 | 0.342 | 0.717 | 0.397 | 0.631 | 0.541 | 0.354 | 0.832 |
| `motionjepa` | 13 | 0.368 | 0.741 | 0.341 | 0.711 | 0.396 | 0.622 | 0.538 | 0.355 | 0.831 |
| `migreg` | 14 | 0.367 | 0.741 | 0.341 | 0.711 | 0.395 | 0.620 | 0.539 | 0.358 | 0.834 |
| `atlas` | 15 | 0.367 | 0.743 | 0.341 | 0.713 | 0.396 | 0.621 | 0.538 | 0.359 | 0.833 |
| `l2wm` | 16 | 0.367 | 0.743 | 0.341 | 0.713 | 0.397 | 0.617 | 0.539 | 0.365 | 0.834 |
| `subjepa` | 17 | 0.367 | 0.741 | 0.342 | 0.711 | 0.396 | 0.619 | 0.537 | 0.356 | 0.832 |
| `straight` | 18 | 0.366 | 0.744 | 0.341 | 0.714 | 0.393 | 0.621 | 0.541 | 0.357 | 0.830 |
| `svreg` | 19 | 0.365 | 0.739 | 0.339 | 0.710 | 0.392 | 0.617 | 0.533 | 0.362 | 0.830 |
| `apjepa` | 20 | 0.365 | 0.741 | 0.339 | 0.712 | 0.394 | 0.617 | 0.539 | 0.361 | 0.833 |
| `phasejepa` | 21 | 0.364 | 0.736 | 0.339 | 0.705 | 0.394 | 0.645 | 0.527 | 0.338 | 0.825 |
| `scorejepa` | 22 | 0.364 | 0.742 | 0.337 | 0.712 | 0.392 | 0.618 | 0.538 | 0.357 | 0.833 |
| `vicreg` | 23 | 0.362 | 0.738 | 0.337 | 0.710 | 0.388 | 0.620 | 0.534 | 0.353 | 0.832 |
| `lpjepa` | 24 | 0.360 | 0.733 | 0.334 | 0.703 | 0.386 | 0.616 | 0.538 | 0.369 | 0.836 |
| `adajepa` | 25 | 0.359 | 0.746 | 0.333 | 0.718 | 0.386 | 0.608 | 0.526 | 0.348 | 0.829 |
| `lejepa` (default) | 26 | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| `salt` | 27 | 0.355 | 0.738 | 0.329 | 0.711 | 0.380 | 0.618 | 0.526 | 0.347 | 0.827 |
| `ststjepa` | 28 | 0.355 | 0.737 | 0.329 | 0.710 | 0.380 | 0.617 | 0.527 | 0.348 | 0.826 |
| `harjepa` | 29 | 0.355 | 0.736 | 0.329 | 0.708 | 0.380 | 0.618 | 0.527 | 0.345 | 0.826 |
| `lejepa`, untrained | 30 | 0.355 | 0.737 | 0.329 | 0.710 | 0.380 | 0.618 | 0.527 | 0.347 | 0.826 |
| `kerjepa` | 31 | 0.354 | 0.735 | 0.329 | 0.706 | 0.380 | 0.618 | 0.525 | 0.350 | 0.829 |
| `pireg` | 32 | 0.354 | 0.734 | 0.328 | 0.707 | 0.379 | 0.616 | 0.525 | 0.348 | 0.827 |
| `ananke` | 33 | 0.354 | 0.736 | 0.327 | 0.707 | 0.383 | 0.655 | **0.570** | 0.393 | **0.849** |
| `lambdajepa` | 34 | 0.354 | 0.728 | 0.328 | 0.699 | 0.380 | 0.616 | 0.528 | 0.355 | 0.829 |
| no network (raw patches) | 35 | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| `tsjepa` | 36 | 0.347 | 0.772 | 0.310 | 0.744 | 0.369 | 0.676 | 0.561 | 0.374 | 0.847 |
| `njepa` | 37 | 0.298 | 0.738 | 0.261 | 0.705 | 0.324 | 0.687 | 0.505 | 0.326 | 0.831 |
| `variational` | 38 | 0.294 | 0.739 | 0.252 | 0.707 | 0.318 | 0.663 | 0.478 | 0.311 | 0.824 |
| `ijepa` | 39 | 0.292 | 0.732 | 0.252 | 0.700 | 0.319 | 0.674 | 0.478 | 0.304 | 0.823 |
| `rejepa` | 40 | 0.291 | 0.734 | 0.251 | 0.701 | 0.316 | 0.665 | 0.477 | 0.312 | 0.824 |
| `sjepa` | 41 | 0.290 | 0.735 | 0.251 | 0.704 | 0.317 | 0.675 | 0.476 | 0.301 | 0.822 |
| `cjepa` | 42 | 0.290 | 0.738 | 0.251 | 0.706 | 0.318 | 0.666 | 0.479 | 0.301 | 0.824 |
| `madjepa` | 43 | 0.290 | 0.730 | 0.250 | 0.698 | 0.316 | 0.671 | 0.472 | 0.300 | 0.824 |
| `hitsjepa` | 44 | 0.290 | 0.735 | 0.245 | 0.701 | 0.312 | 0.638 | 0.434 | 0.280 | 0.818 |
| `phijepa` | 45 | 0.288 | 0.734 | 0.248 | 0.703 | 0.320 | 0.671 | 0.479 | 0.298 | 0.825 |
| `tjepa` | 46 | 0.285 | 0.750 | 0.235 | 0.720 | 0.317 | 0.650 | 0.440 | 0.278 | 0.821 |
| `vjepa` | 47 | 0.284 | 0.734 | 0.244 | 0.702 | 0.313 | 0.669 | 0.473 | 0.300 | 0.821 |
| `gmmjepa` | 48 | 0.283 | 0.729 | 0.241 | 0.696 | 0.312 | 0.661 | 0.466 | 0.297 | 0.823 |
| `vjepa21` | 49 | 0.280 | 0.726 | 0.239 | 0.694 | 0.312 | 0.666 | 0.452 | 0.300 | 0.819 |
| `strokejepa` | 50 | 0.275 | 0.749 | 0.233 | 0.714 | 0.306 | 0.639 | 0.440 | 0.301 | 0.823 |
| `decjepa` | 51 | 0.267 | 0.727 | 0.227 | 0.694 | 0.306 | 0.656 | 0.463 | 0.282 | 0.818 |
| `dpc` | 52 | 0.220 | 0.694 | 0.174 | 0.654 | 0.262 | 0.613 | 0.410 | 0.269 | 0.804 |
| `scjepa` | 53 | 0.195 | 0.636 | 0.146 | 0.579 | 0.199 | **0.741** | 0.345 | 0.205 | 0.786 |

All 870 univariate series:

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| no network (raw patches) | 1 | **0.508** | 0.841 | 0.446 | 0.802 | **0.486** | 0.703 | 0.611 | 0.504 | 0.908 |
| `tsjepa` | 2 | 0.495 | 0.859 | 0.435 | 0.832 | 0.473 | 0.657 | 0.578 | 0.486 | 0.904 |
| `hepa` | 3 | 0.476 | 0.864 | 0.445 | 0.837 | 0.480 | 0.694 | 0.613 | 0.509 | 0.902 |
| `glimpse` | 4 | 0.472 | 0.872 | **0.448** | **0.853** | 0.473 | 0.671 | 0.583 | **0.511** | 0.895 |
| `dpc` | 5 | 0.471 | 0.845 | 0.414 | 0.810 | 0.462 | 0.701 | 0.608 | 0.485 | **0.909** |
| `lenepa` | 6 | 0.467 | 0.861 | 0.435 | 0.833 | 0.473 | 0.700 | **0.622** | 0.504 | 0.905 |
| `strokejepa` | 7 | 0.466 | **0.874** | 0.412 | 0.850 | 0.457 | 0.692 | 0.604 | 0.492 | 0.905 |
| `apjepa` | 8 | 0.455 | 0.834 | 0.427 | 0.800 | 0.465 | 0.690 | 0.611 | 0.493 | 0.902 |
| `ananke` | 9 | 0.452 | 0.833 | 0.424 | 0.800 | 0.461 | 0.682 | 0.607 | 0.492 | 0.902 |
| `straight` | 10 | 0.452 | 0.833 | 0.423 | 0.799 | 0.461 | 0.683 | 0.604 | 0.490 | 0.901 |
| `intact-4od-jepa` | 11 | 0.451 | 0.832 | 0.422 | 0.798 | 0.460 | 0.679 | 0.603 | 0.489 | 0.900 |
| `l2wm` | 12 | 0.451 | 0.832 | 0.422 | 0.798 | 0.459 | 0.680 | 0.602 | 0.488 | 0.899 |
| `salt` | 13 | 0.449 | 0.844 | 0.421 | 0.816 | 0.454 | 0.661 | 0.574 | 0.484 | 0.888 |
| `lejepa`, untrained | 14 | 0.449 | 0.839 | 0.421 | 0.809 | 0.454 | 0.662 | 0.575 | 0.487 | 0.888 |
| `pireg` | 15 | 0.449 | 0.844 | 0.421 | 0.815 | 0.454 | 0.661 | 0.575 | 0.484 | 0.888 |
| `subjepa` | 16 | 0.449 | 0.831 | 0.420 | 0.797 | 0.457 | 0.677 | 0.600 | 0.488 | 0.900 |
| `lindjepa` | 17 | 0.449 | 0.832 | 0.421 | 0.798 | 0.458 | 0.677 | 0.601 | 0.488 | 0.901 |
| `ststjepa` | 18 | 0.449 | 0.843 | 0.421 | 0.814 | 0.454 | 0.661 | 0.576 | 0.485 | 0.888 |
| `atlas` | 19 | 0.449 | 0.832 | 0.421 | 0.798 | 0.458 | 0.678 | 0.601 | 0.489 | 0.899 |
| `harjepa` | 20 | 0.448 | 0.839 | 0.420 | 0.809 | 0.453 | 0.661 | 0.575 | 0.487 | 0.888 |
| `migreg` | 21 | 0.448 | 0.831 | 0.421 | 0.797 | 0.457 | 0.677 | 0.601 | 0.488 | 0.900 |
| `rewm` | 22 | 0.448 | 0.832 | 0.420 | 0.798 | 0.457 | 0.676 | 0.599 | 0.488 | 0.900 |
| `tdcare` | 23 | 0.448 | 0.832 | 0.420 | 0.797 | 0.457 | 0.676 | 0.600 | 0.488 | 0.899 |
| `lewm` | 24 | 0.447 | 0.832 | 0.419 | 0.797 | 0.456 | 0.675 | 0.599 | 0.488 | 0.900 |
| `motionjepa` | 25 | 0.447 | 0.831 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.487 | 0.900 |
| `midjepa` | 26 | 0.447 | 0.832 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.488 | 0.900 |
| `logcosh` | 27 | 0.447 | 0.831 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.487 | 0.900 |
| `scorejepa` | 28 | 0.446 | 0.831 | 0.418 | 0.797 | 0.455 | 0.674 | 0.600 | 0.487 | 0.900 |
| `svreg` | 29 | 0.446 | 0.831 | 0.416 | 0.797 | 0.452 | 0.673 | 0.594 | 0.484 | 0.898 |
| `lejepa` (default) | 30 | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| `adajepa` | 31 | 0.443 | 0.838 | 0.414 | 0.805 | 0.450 | 0.662 | 0.576 | 0.478 | 0.898 |
| `vicreg` | 32 | 0.443 | 0.848 | 0.417 | 0.820 | 0.449 | 0.651 | 0.567 | 0.478 | 0.886 |
| `kerjepa` | 33 | 0.442 | 0.837 | 0.414 | 0.808 | 0.446 | 0.648 | 0.560 | 0.477 | 0.884 |
| `tjepa` | 34 | 0.439 | 0.835 | 0.350 | 0.794 | 0.398 | 0.639 | 0.520 | 0.437 | 0.891 |
| `scjepa` | 35 | 0.435 | 0.831 | 0.353 | 0.790 | 0.399 | **0.713** | 0.558 | 0.460 | 0.892 |
| `sadl` | 36 | 0.423 | 0.833 | 0.398 | 0.800 | 0.437 | 0.663 | 0.579 | 0.473 | 0.891 |
| `cfjepa` | 37 | 0.422 | 0.840 | 0.371 | 0.820 | 0.410 | 0.548 | 0.479 | 0.444 | 0.871 |
| `lambdajepa` | 38 | 0.407 | 0.802 | 0.383 | 0.768 | 0.414 | 0.604 | 0.522 | 0.451 | 0.868 |
| `lpjepa` | 39 | 0.401 | 0.815 | 0.382 | 0.784 | 0.415 | 0.622 | 0.544 | 0.451 | 0.872 |
| `phasejepa` | 40 | 0.388 | 0.823 | 0.364 | 0.789 | 0.402 | 0.637 | 0.548 | 0.437 | 0.878 |
| `hitsjepa` | 41 | 0.382 | 0.831 | 0.323 | 0.796 | 0.377 | 0.615 | 0.494 | 0.408 | 0.863 |
| `njepa` | 42 | 0.377 | 0.831 | 0.318 | 0.795 | 0.372 | 0.620 | 0.499 | 0.408 | 0.870 |
| `gmmjepa` | 43 | 0.360 | 0.824 | 0.299 | 0.787 | 0.354 | 0.610 | 0.477 | 0.393 | 0.862 |
| `decjepa` | 44 | 0.359 | 0.822 | 0.300 | 0.785 | 0.354 | 0.607 | 0.482 | 0.394 | 0.865 |
| `variational` | 45 | 0.357 | 0.826 | 0.298 | 0.789 | 0.353 | 0.618 | 0.485 | 0.396 | 0.866 |
| `ijepa` | 46 | 0.355 | 0.826 | 0.295 | 0.789 | 0.350 | 0.612 | 0.480 | 0.391 | 0.864 |
| `sjepa` | 47 | 0.355 | 0.826 | 0.296 | 0.790 | 0.351 | 0.613 | 0.479 | 0.392 | 0.865 |
| `cjepa` | 48 | 0.355 | 0.827 | 0.295 | 0.790 | 0.350 | 0.612 | 0.480 | 0.391 | 0.864 |
| `rejepa` | 49 | 0.355 | 0.819 | 0.294 | 0.782 | 0.349 | 0.602 | 0.470 | 0.389 | 0.861 |
| `phijepa` | 50 | 0.355 | 0.828 | 0.295 | 0.791 | 0.351 | 0.613 | 0.476 | 0.391 | 0.863 |
| `vjepa` | 51 | 0.354 | 0.822 | 0.295 | 0.785 | 0.350 | 0.609 | 0.477 | 0.390 | 0.863 |
| `madjepa` | 52 | 0.351 | 0.819 | 0.293 | 0.782 | 0.347 | 0.603 | 0.470 | 0.388 | 0.861 |
| `vjepa21` | 53 | 0.350 | 0.819 | 0.291 | 0.782 | 0.346 | 0.601 | 0.467 | 0.387 | 0.860 |

</details>

<details>
<summary>The score <code>combined</code>: all versions, nine measures, multivariate and univariate</summary>

All 200 multivariate series:

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `cfjepa` | 1 | **0.440** | 0.775 | **0.412** | 0.754 | **0.460** | 0.572 | 0.517 | **0.437** | 0.832 |
| `hepa` | 2 | 0.412 | 0.777 | 0.381 | 0.753 | 0.427 | 0.628 | 0.540 | 0.362 | 0.830 |
| `glimpse` | 3 | 0.398 | 0.778 | 0.368 | 0.752 | 0.415 | 0.618 | 0.540 | 0.374 | 0.833 |
| `midjepa` | 4 | 0.397 | 0.768 | 0.363 | 0.745 | 0.415 | 0.626 | 0.546 | 0.361 | 0.833 |
| `lindjepa` | 5 | 0.394 | 0.763 | 0.364 | 0.732 | 0.419 | 0.630 | 0.554 | 0.367 | 0.841 |
| `sadl` | 6 | 0.391 | 0.764 | 0.366 | 0.736 | 0.417 | 0.623 | 0.552 | 0.368 | 0.836 |
| `phasejepa` | 7 | 0.391 | 0.752 | 0.361 | 0.724 | 0.414 | 0.644 | 0.522 | 0.347 | 0.823 |
| `lenepa` | 8 | 0.389 | 0.761 | 0.358 | 0.727 | 0.411 | 0.657 | 0.556 | 0.356 | 0.833 |
| `svreg` | 9 | 0.388 | 0.754 | 0.357 | 0.723 | 0.411 | 0.633 | 0.553 | 0.350 | 0.841 |
| `lewm` | 10 | 0.388 | 0.760 | 0.358 | 0.730 | 0.413 | 0.630 | 0.552 | 0.367 | 0.839 |
| `migreg` | 11 | 0.388 | 0.759 | 0.358 | 0.729 | 0.411 | 0.627 | 0.552 | 0.365 | 0.840 |
| `motionjepa` | 12 | 0.387 | 0.758 | 0.357 | 0.727 | 0.410 | 0.634 | 0.553 | 0.361 | 0.839 |
| `atlas` | 13 | 0.387 | 0.762 | 0.358 | 0.732 | 0.411 | 0.627 | 0.547 | 0.367 | 0.839 |
| `intact-4od-jepa` | 14 | 0.387 | 0.755 | 0.357 | 0.724 | 0.408 | 0.631 | 0.554 | 0.360 | 0.837 |
| `l2wm` | 15 | 0.386 | **0.784** | 0.339 | **0.756** | 0.416 | 0.585 | 0.473 | 0.321 | 0.809 |
| `rewm` | 16 | 0.385 | 0.756 | 0.356 | 0.726 | 0.411 | 0.626 | 0.549 | 0.368 | 0.839 |
| `tdcare` | 17 | 0.385 | 0.766 | 0.355 | 0.734 | 0.408 | 0.648 | 0.553 | 0.360 | 0.837 |
| `logcosh` | 18 | 0.385 | 0.758 | 0.355 | 0.727 | 0.409 | 0.633 | 0.549 | 0.360 | 0.840 |
| `straight` | 19 | 0.383 | 0.775 | 0.354 | 0.745 | 0.406 | 0.640 | 0.552 | 0.363 | 0.837 |
| `subjepa` | 20 | 0.383 | 0.756 | 0.356 | 0.725 | 0.409 | 0.629 | 0.548 | 0.362 | 0.840 |
| `adajepa` | 21 | 0.375 | 0.762 | 0.346 | 0.736 | 0.395 | 0.619 | 0.532 | 0.347 | 0.832 |
| `apjepa` | 22 | 0.373 | 0.745 | 0.346 | 0.716 | 0.400 | 0.619 | 0.540 | 0.355 | 0.832 |
| `scorejepa` | 23 | 0.368 | 0.747 | 0.341 | 0.718 | 0.395 | 0.624 | 0.546 | 0.357 | 0.835 |
| `vicreg` | 24 | 0.363 | 0.745 | 0.338 | 0.717 | 0.388 | 0.619 | 0.534 | 0.354 | 0.831 |
| `salt` | 25 | 0.362 | 0.753 | 0.335 | 0.728 | 0.386 | 0.623 | 0.532 | 0.347 | 0.831 |
| `madjepa` | 26 | 0.360 | 0.751 | 0.334 | 0.726 | 0.385 | 0.622 | 0.536 | 0.352 | 0.831 |
| `lpjepa` | 27 | 0.358 | 0.730 | 0.333 | 0.699 | 0.385 | 0.617 | 0.537 | 0.368 | 0.835 |
| `ststjepa` | 28 | 0.357 | 0.744 | 0.331 | 0.718 | 0.383 | 0.623 | 0.535 | 0.348 | 0.831 |
| `lambdajepa` | 29 | 0.356 | 0.738 | 0.330 | 0.710 | 0.381 | 0.618 | 0.531 | 0.353 | 0.830 |
| `lejepa` (default) | 30 | 0.354 | 0.738 | 0.328 | 0.710 | 0.380 | 0.620 | 0.528 | 0.346 | 0.829 |
| `kerjepa` | 31 | 0.354 | 0.739 | 0.328 | 0.711 | 0.379 | 0.619 | 0.527 | 0.349 | 0.829 |
| `pireg` | 32 | 0.354 | 0.741 | 0.327 | 0.714 | 0.378 | 0.614 | 0.528 | 0.348 | 0.827 |
| `harjepa` | 33 | 0.352 | 0.733 | 0.327 | 0.705 | 0.378 | 0.614 | 0.526 | 0.344 | 0.826 |
| `tsjepa` | 34 | 0.350 | 0.771 | 0.313 | 0.743 | 0.370 | 0.683 | **0.566** | 0.377 | **0.851** |
| `ananke` | 35 | 0.345 | 0.752 | 0.312 | 0.719 | 0.376 | 0.642 | 0.540 | 0.348 | 0.832 |
| `variational` | 36 | 0.317 | 0.758 | 0.276 | 0.726 | 0.342 | 0.687 | 0.527 | 0.328 | 0.843 |
| `tjepa` | 37 | 0.310 | 0.763 | 0.263 | 0.736 | 0.341 | 0.683 | 0.488 | 0.316 | 0.838 |
| `phijepa` | 38 | 0.308 | 0.753 | 0.270 | 0.727 | 0.337 | 0.686 | 0.510 | 0.316 | 0.840 |
| `cjepa` | 39 | 0.308 | 0.753 | 0.267 | 0.722 | 0.331 | 0.689 | 0.516 | 0.316 | 0.836 |
| `ijepa` | 40 | 0.306 | 0.747 | 0.268 | 0.718 | 0.330 | 0.683 | 0.518 | 0.315 | 0.834 |
| `sjepa` | 41 | 0.305 | 0.751 | 0.263 | 0.722 | 0.328 | 0.678 | 0.515 | 0.326 | 0.836 |
| `hitsjepa` | 42 | 0.304 | 0.748 | 0.261 | 0.716 | 0.324 | 0.666 | 0.480 | 0.301 | 0.828 |
| `vjepa` | 43 | 0.298 | 0.748 | 0.258 | 0.718 | 0.324 | 0.690 | 0.504 | 0.306 | 0.831 |
| `rejepa` | 44 | 0.297 | 0.738 | 0.254 | 0.706 | 0.320 | 0.667 | 0.483 | 0.316 | 0.828 |
| `njepa` | 45 | 0.295 | 0.735 | 0.254 | 0.701 | 0.317 | 0.687 | 0.518 | 0.326 | 0.831 |
| `vjepa21` | 46 | 0.294 | 0.742 | 0.252 | 0.711 | 0.319 | 0.668 | 0.485 | 0.300 | 0.826 |
| `gmmjepa` | 47 | 0.289 | 0.740 | 0.246 | 0.707 | 0.316 | 0.676 | 0.494 | 0.305 | 0.829 |
| `decjepa` | 48 | 0.277 | 0.738 | 0.235 | 0.705 | 0.311 | 0.675 | 0.490 | 0.291 | 0.826 |
| `strokejepa` | 49 | 0.272 | 0.756 | 0.228 | 0.719 | 0.302 | 0.656 | 0.448 | 0.305 | 0.826 |
| `dpc` | 50 | 0.232 | 0.706 | 0.185 | 0.662 | 0.272 | 0.648 | 0.428 | 0.277 | 0.806 |
| `scjepa` | 51 | 0.171 | 0.645 | 0.122 | 0.589 | 0.180 | **0.763** | 0.349 | 0.204 | 0.780 |

All 870 univariate series:

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `tsjepa` | 1 | **0.481** | 0.857 | 0.425 | 0.830 | 0.463 | 0.657 | 0.571 | 0.481 | 0.900 |
| `dpc` | 2 | 0.475 | 0.865 | 0.418 | 0.832 | 0.469 | 0.716 | 0.620 | 0.490 | **0.911** |
| `tjepa` | 3 | 0.474 | 0.873 | 0.397 | 0.840 | 0.449 | 0.691 | 0.578 | 0.477 | 0.904 |
| `hepa` | 4 | 0.472 | 0.861 | **0.448** | 0.836 | **0.482** | 0.678 | 0.607 | **0.517** | 0.897 |
| `lenepa` | 5 | 0.470 | 0.862 | 0.433 | 0.832 | 0.472 | 0.695 | 0.615 | 0.500 | 0.903 |
| `glimpse` | 6 | 0.465 | 0.865 | 0.439 | 0.844 | 0.466 | 0.665 | 0.577 | 0.508 | 0.893 |
| `intact-4od-jepa` | 7 | 0.462 | 0.862 | 0.435 | 0.830 | 0.475 | 0.706 | **0.628** | 0.504 | 0.905 |
| `strokejepa` | 8 | 0.462 | **0.877** | 0.409 | **0.853** | 0.457 | 0.701 | 0.610 | 0.496 | 0.908 |
| `lindjepa` | 9 | 0.462 | 0.860 | 0.431 | 0.827 | 0.472 | 0.705 | 0.622 | 0.502 | 0.906 |
| `migreg` | 10 | 0.461 | 0.863 | 0.433 | 0.831 | 0.472 | 0.706 | 0.623 | 0.500 | 0.905 |
| `straight` | 11 | 0.460 | 0.856 | 0.432 | 0.824 | 0.471 | 0.699 | 0.619 | 0.499 | 0.904 |
| `atlas` | 12 | 0.460 | 0.863 | 0.432 | 0.831 | 0.471 | 0.703 | 0.622 | 0.500 | 0.906 |
| `lewm` | 13 | 0.459 | 0.862 | 0.430 | 0.831 | 0.469 | 0.705 | 0.620 | 0.499 | 0.904 |
| `subjepa` | 14 | 0.457 | 0.859 | 0.430 | 0.826 | 0.469 | 0.701 | 0.617 | 0.497 | 0.904 |
| `motionjepa` | 15 | 0.457 | 0.861 | 0.428 | 0.829 | 0.467 | 0.702 | 0.617 | 0.497 | 0.904 |
| `ananke` | 16 | 0.457 | 0.851 | 0.427 | 0.819 | 0.464 | 0.684 | 0.602 | 0.489 | 0.897 |
| `svreg` | 17 | 0.457 | 0.859 | 0.424 | 0.826 | 0.465 | 0.699 | 0.611 | 0.495 | 0.902 |
| `logcosh` | 18 | 0.456 | 0.859 | 0.427 | 0.827 | 0.466 | 0.699 | 0.615 | 0.495 | 0.903 |
| `rewm` | 19 | 0.456 | 0.856 | 0.428 | 0.823 | 0.466 | 0.697 | 0.610 | 0.495 | 0.903 |
| `tdcare` | 20 | 0.455 | 0.858 | 0.429 | 0.825 | 0.466 | 0.695 | 0.611 | 0.496 | 0.901 |
| `apjepa` | 21 | 0.455 | 0.833 | 0.424 | 0.799 | 0.462 | 0.680 | 0.602 | 0.490 | 0.900 |
| `midjepa` | 22 | 0.454 | 0.848 | 0.423 | 0.818 | 0.455 | 0.667 | 0.587 | 0.484 | 0.895 |
| `salt` | 23 | 0.454 | 0.856 | 0.428 | 0.827 | 0.461 | 0.673 | 0.584 | 0.489 | 0.891 |
| `l2wm` | 24 | 0.451 | 0.847 | 0.409 | 0.812 | 0.457 | 0.593 | 0.533 | 0.436 | 0.881 |
| `adajepa` | 25 | 0.450 | 0.849 | 0.419 | 0.819 | 0.455 | 0.668 | 0.582 | 0.484 | 0.900 |
| `sadl` | 26 | 0.445 | 0.865 | 0.422 | 0.834 | 0.465 | 0.694 | 0.616 | 0.497 | 0.901 |
| `scorejepa` | 27 | 0.444 | 0.837 | 0.416 | 0.802 | 0.451 | 0.674 | 0.588 | 0.481 | 0.895 |
| `ststjepa` | 28 | 0.432 | 0.844 | 0.408 | 0.815 | 0.441 | 0.649 | 0.562 | 0.470 | 0.881 |
| `pireg` | 29 | 0.430 | 0.843 | 0.405 | 0.814 | 0.438 | 0.638 | 0.548 | 0.466 | 0.876 |
| `harjepa` | 30 | 0.427 | 0.828 | 0.402 | 0.797 | 0.434 | 0.631 | 0.544 | 0.462 | 0.875 |
| `vicreg` | 31 | 0.426 | 0.848 | 0.403 | 0.820 | 0.435 | 0.635 | 0.550 | 0.460 | 0.877 |
| `lejepa` (default) | 32 | 0.425 | 0.838 | 0.400 | 0.809 | 0.431 | 0.630 | 0.541 | 0.459 | 0.876 |
| `hitsjepa` | 33 | 0.424 | 0.855 | 0.360 | 0.824 | 0.412 | 0.652 | 0.539 | 0.438 | 0.881 |
| `kerjepa` | 34 | 0.423 | 0.838 | 0.397 | 0.809 | 0.427 | 0.625 | 0.536 | 0.454 | 0.874 |
| `scjepa` | 35 | 0.420 | 0.844 | 0.336 | 0.804 | 0.387 | **0.719** | 0.557 | 0.457 | 0.891 |
| `cfjepa` | 36 | 0.415 | 0.838 | 0.365 | 0.814 | 0.402 | 0.544 | 0.474 | 0.435 | 0.867 |
| `njepa` | 37 | 0.410 | 0.845 | 0.353 | 0.811 | 0.406 | 0.634 | 0.527 | 0.427 | 0.876 |
| `decjepa` | 38 | 0.403 | 0.857 | 0.342 | 0.827 | 0.396 | 0.653 | 0.538 | 0.429 | 0.880 |
| `gmmjepa` | 39 | 0.400 | 0.860 | 0.341 | 0.830 | 0.397 | 0.647 | 0.535 | 0.429 | 0.878 |
| `cjepa` | 40 | 0.396 | 0.862 | 0.339 | 0.832 | 0.395 | 0.654 | 0.545 | 0.431 | 0.884 |
| `phasejepa` | 41 | 0.396 | 0.827 | 0.371 | 0.793 | 0.409 | 0.631 | 0.548 | 0.448 | 0.876 |
| `sjepa` | 42 | 0.394 | 0.860 | 0.337 | 0.829 | 0.393 | 0.652 | 0.540 | 0.430 | 0.883 |
| `phijepa` | 43 | 0.394 | 0.861 | 0.335 | 0.832 | 0.391 | 0.648 | 0.528 | 0.426 | 0.879 |
| `lambdajepa` | 44 | 0.394 | 0.812 | 0.372 | 0.778 | 0.404 | 0.599 | 0.511 | 0.438 | 0.861 |
| `ijepa` | 45 | 0.394 | 0.860 | 0.337 | 0.830 | 0.393 | 0.652 | 0.540 | 0.430 | 0.882 |
| `vjepa` | 46 | 0.389 | 0.855 | 0.332 | 0.824 | 0.387 | 0.646 | 0.527 | 0.425 | 0.879 |
| `variational` | 47 | 0.387 | 0.855 | 0.337 | 0.824 | 0.394 | 0.657 | 0.539 | 0.429 | 0.881 |
| `madjepa` | 48 | 0.386 | 0.840 | 0.361 | 0.810 | 0.400 | 0.627 | 0.532 | 0.456 | 0.881 |
| `vjepa21` | 49 | 0.381 | 0.850 | 0.321 | 0.818 | 0.378 | 0.640 | 0.513 | 0.415 | 0.873 |
| `lpjepa` | 50 | 0.375 | 0.809 | 0.356 | 0.775 | 0.392 | 0.596 | 0.511 | 0.429 | 0.860 |
| `rejepa` | 51 | 0.373 | 0.838 | 0.314 | 0.802 | 0.371 | 0.624 | 0.499 | 0.407 | 0.868 |

</details>

Per source dataset and per series: [`results/tsb_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_tables.md),
[`results/tsb_more_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_more_tables.md),
[`results/tsb_scjepa_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_scjepa_tables.md) and `results/tsb/metrics/`.

#### 4.3.2 Confirmation on 540 held-out series

The comparison of the first sixteen versions was read on the two evaluation lists. It was then tested on
the rest of TSB-AD, with the lists, the 99 runs and the 18 tests committed before any run: the two tuning
lists, and the 472 univariate series that are in neither the evaluation nor the tuning list. Mean VUS-PR:

| | M-Tuning (20 series) | U-Tuning (48 series) | U-Rest (472 series) |
|---|---|---|---|
| reference of TSB-AD's own code, re-run: PCA / Sub-PCA | 0.323 | 0.326 | 0.146 |
| `'lejepa'`, the default, trained / untrained, score `pred` | 0.363 / 0.353 | 0.337 / 0.304 | 0.177 / 0.146 |
| the same, score `embed` | 0.373 / 0.375 | 0.449 / 0.459 | 0.432 / 0.435 |
| the same, score `combined` | 0.368 / 0.368 | 0.443 / 0.447 | 0.401 / 0.403 |
| no network: Mahalanobis distance of raw patches | 0.374 | 0.458 | 0.545 |
| `'vicreg'`, trained, `pred` | 0.390 | 0.410 | 0.242 |
| `'lambdajepa'`, trained, `pred` | 0.372 | 0.367 | 0.216 |
| `'lewm'`, trained, `pred` | 0.441 | 0.398 | 0.213 |
| `'cfjepa'`, trained / untrained, `embed` | 0.528 / 0.513 | 0.508 / 0.464 | 0.333 / 0.245 |

* Ten of the 18 tests hold after a Holm correction, seven have the expected sign without being
  significant (five of them on the 20 multivariate series), one is reversed.
* `vicreg`, `lambdajepa` and `lewm` are ahead of the default again on all three lists, by more than on
  the evaluation lists; `kerjepa` is level again. Training again adds 0.03 to the default score on
  univariate series.
* On univariate series the default score `pred` is 0.08 to 0.22 below `combined` on the evaluation list
  and on both held-out lists; on multivariate series the score types are level.
* `cfjepa` with the `embed` score, the best cell of the evaluation lists, is ahead of the default detector
  again and is not the best configuration in general (Section 4.4).
* U-Rest has four source datasets only (YAHOO, UCR, WSD, Stock), and Sub-PCA is not the strong published
  detector on them, so its numbers say little about the standing among published detectors.

#### 4.3.3 The five scores

The default version on all 1070 series. Three candidates and 26 tests were fixed and pushed before the
runs: `score='window'`, `score='multiscale'`, and `score='embed'` with `patch_len=50`.

| mean VUS-PR | multivariate (200) | univariate (870) |
|---|---|---|
| `TSJEPAOD(score='window')` | 0.472 | 0.459 |
| `TSJEPAOD(score='multiscale')` | 0.461 | 0.478 |
| `TSJEPAOD(patch_len=50, score='embed')` | 0.446 | 0.452 |
| `TSJEPAOD()`, the default (`pred`) | 0.352 | 0.267 |
| PyOD `TimeSeriesOD` + `KNN` | 0.452 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.440 | 0.408 |
| no network: Gaussian on raw windows of 100 timestamps | 0.465 | 0.471 |
| no network: Gaussian on raw patches of 10 timestamps | 0.348 | 0.508 |

* All three candidates are ahead of the default score on both sets (6 tests of 6).
* On the univariate series all three are ahead of PyOD's `KNN` and `AutoEncoder` (6 of 6). On the
  multivariate series `window` is ahead of `AutoEncoder` and not separated from `KNN`; `multiscale` is
  separated from neither; `patch_len=50` is behind `KNN` (same mean, fewer series won).
* The network is not what does it. `window` is not separated from the same Gaussian on raw windows with
  no network, and training adds 0.01 to 0.03.
* `multiscale` does not keep the point anomalies it was meant to keep: on YAHOO it has 0.332, `embed`
  0.601 and `window` 0.279.
* The candidates were chosen after the exploratory analysis of Section 4.4, which had seen these scores
  on 326 of the series. On the 653 univariate series outside that sample the results are the same; the 91
  multivariate series outside it do not show the multivariate gain on their own, which comes mostly from
  the ECG recordings.
* The cost is that of the default run: a few percent more to fit, about a fifth more to score.

<details>
<summary>Every score, trained and untrained, on each of the five lists</summary>

"defaults" is the class at its defaults (patches of 10 timestamps), the other block has `patch_len=50`.

| score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | all multivariate (200) | all univariate (870) |
|---|---|---|---|---|---|---|---|
| defaults, trained, `pred` | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 | 0.352 | 0.267 |
| defaults, trained, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 | 0.355 | 0.445 |
| defaults, trained, `combined` | 0.352 | 0.368 | 0.455 | 0.443 | 0.401 | 0.354 | 0.425 |
| defaults, trained, `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| defaults, trained, `multiscale` | 0.453 | 0.529 | 0.597 | 0.558 | 0.381 | 0.461 | 0.478 |
| defaults, untrained, `pred` | 0.347 | 0.353 | 0.346 | 0.304 | 0.146 | 0.347 | 0.235 |
| defaults, untrained, `embed` | 0.352 | 0.375 | 0.467 | 0.459 | 0.435 | 0.355 | 0.449 |
| defaults, untrained, `combined` | 0.351 | 0.368 | 0.458 | 0.447 | 0.403 | 0.353 | 0.427 |
| defaults, untrained, `window` | 0.458 | 0.523 | 0.553 | 0.503 | 0.333 | 0.464 | 0.431 |
| defaults, untrained, `multiscale` | 0.448 | 0.520 | 0.582 | 0.542 | 0.373 | 0.455 | 0.466 |
| `patch_len=50`, trained, `pred` | 0.429 | 0.477 | 0.443 | 0.385 | 0.146 | 0.434 | 0.278 |
| `patch_len=50`, trained, `embed` | 0.438 | 0.516 | 0.560 | 0.516 | 0.365 | 0.446 | 0.452 |
| `patch_len=50`, trained, `combined` | 0.436 | 0.508 | 0.548 | 0.506 | 0.361 | 0.444 | 0.444 |
| `patch_len=50`, trained, `window` | 0.462 | 0.541 | 0.595 | 0.546 | 0.352 | 0.470 | 0.460 |
| `patch_len=50`, trained, `multiscale` | 0.458 | 0.534 | 0.594 | 0.547 | 0.384 | 0.466 | 0.478 |
| `patch_len=50`, untrained, `pred` | 0.409 | 0.453 | 0.392 | 0.309 | 0.112 | 0.413 | 0.235 |
| `patch_len=50`, untrained, `embed` | 0.435 | 0.517 | 0.559 | 0.515 | 0.370 | 0.443 | 0.454 |
| `patch_len=50`, untrained, `combined` | 0.428 | 0.510 | 0.545 | 0.499 | 0.365 | 0.437 | 0.445 |
| `patch_len=50`, untrained, `window` | 0.459 | 0.549 | 0.590 | 0.551 | 0.350 | 0.468 | 0.457 |
| `patch_len=50`, untrained, `multiscale` | 0.455 | 0.537 | 0.589 | 0.544 | 0.389 | 0.463 | 0.478 |
| PyOD `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 | 0.440 | 0.408 |
| no network: raw patches of 10, Gaussian | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| no network: raw windows of 100, Gaussian | 0.458 | 0.532 | 0.545 | 0.512 | 0.412 | 0.465 | 0.471 |

</details>

The 26 tests and the breakdown by kind of series are in
[`results/tsb_window_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_window_tables.md).

#### 4.3.4 Against PyOD's own time-series detectors

Fourteen time-series detectors of PyOD 3.6.9 at their class defaults, on all 1070 series, with the
protocol of the JEPA runs. The 28 tests against the default JEPA detector were fixed and pushed before
the runs. 14,928 of the 14,980 runs gave a score; 52 were stopped after four hours for one series (50 of
`MatrixProfile`, 2 of `KShape`).

| mean VUS-PR | multivariate (200) | test | univariate (870) | test |
|---|---|---|---|---|
| `TimeSeriesOD` + `KNN` | 0.452 | JEPA behind | 0.404 | JEPA behind |
| `TimeSeriesOD` + `AutoEncoder` | 0.440 | JEPA behind | 0.408 | JEPA behind |
| `TimeSeriesOD` + `LOF` | 0.423 | JEPA behind | 0.372 | JEPA behind |
| `TimeSeriesOD` + `COPOD` | 0.413 | JEPA behind | 0.222 | JEPA ahead |
| `TimeSeriesOD` + `PCA` | 0.408 | JEPA behind | 0.245 | not separated |
| `TimeSeriesOD` + `ECOD` | 0.406 | not separated | 0.208 | JEPA ahead |
| `TimeSeriesOD` + `HBOS` | 0.361 | not separated | 0.199 | JEPA ahead |
| `TimeSeriesOD` + `IForest` | 0.353 | not separated | 0.217 | not separated |
| **`TSJEPAOD()`, the default** | **0.352** | | **0.267** | |
| `LSTMAD` | 0.329 | not separated | 0.389 | JEPA behind |
| `AnomalyTransformer` | 0.254 | JEPA ahead | 0.168 | JEPA ahead |
| `KShape` | 0.241 (198 series) | JEPA ahead | 0.224 | not separated |
| `SpectralResidual` | 0.237 | JEPA ahead | 0.366 | JEPA behind |
| `SAND` | 0.226 | JEPA ahead | 0.189 | JEPA ahead |
| `MatrixProfile` | 0.197 (161 series) | JEPA ahead | 0.240 (859 series) | not separated |

* **The default JEPA detector is in the middle**: on each set it is ahead of five PyOD detectors, behind
  five and not separated from four.
* **PyOD's wrapper with `KNN`, `AutoEncoder` or `LOF` is ahead on both sets**, by 0.07 to 0.14, at a
  similar cost and without a GPU. The versions that are ahead of the default do not close the gap (`lewm`
  0.392 on the multivariate series, `vicreg` 0.322 on the univariate ones; no test). The window scores do
  (Section 4.3.3).
* **Most of the multivariate loss is on the 49 ECG recordings**: the default is 0.341 below the windowed
  `KNN` there and 0.022 below it on the other 151 series. On the univariate series the loss is largest on
  the UCR series and the ECG recordings; `LSTMAD` and `SpectralResidual` are ahead mostly through the
  YAHOO series.
* On the 870 univariate series the `embed` score of the default (0.445) and the control without a network
  (0.508) are above every PyOD detector (best 0.408; no test). On the multivariate series they are not.
* With the measure computed on the part after the training prefix only, all 28 differences keep their
  sign.

<details>
<summary>PyOD's detectors on each of the five lists (mean VUS-PR)</summary>

In brackets: the number of series scored, when not all.

| detector | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| `TimeSeriesOD` + `IForest` | 0.346 | 0.412 | 0.353 | 0.249 | 0.113 |
| `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 |
| `TimeSeriesOD` + `PCA` | 0.404 | 0.444 | 0.402 | 0.339 | 0.119 |
| `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 |
| `TimeSeriesOD` + `LOF` | 0.414 | 0.505 | 0.474 | 0.434 | 0.291 |
| `TimeSeriesOD` + `HBOS` | 0.355 | 0.418 | 0.333 | 0.225 | 0.098 |
| `TimeSeriesOD` + `ECOD` | 0.404 | 0.431 | 0.357 | 0.260 | 0.093 |
| `TimeSeriesOD` + `COPOD` | 0.411 | 0.432 | 0.382 | 0.276 | 0.098 |
| `LSTMAD` | 0.324 | 0.380 | 0.399 | 0.358 | 0.385 |
| `AnomalyTransformer` | 0.253 | 0.268 | 0.227 | 0.207 | 0.120 |
| `MatrixProfile` | 0.192 (144) | 0.238 (17) | 0.288 (342) | 0.228 (47) | 0.205 (470) |
| `SpectralResidual` | 0.236 | 0.247 | 0.290 | 0.306 | 0.428 |
| `KShape` | 0.240 (179) | 0.254 (19) | 0.249 | 0.225 | 0.205 |
| `SAND` | 0.221 | 0.271 | 0.220 | 0.204 | 0.165 |
| JEPA default (`lejepa`, `pred`) | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 |
| JEPA `lewm`, `pred` | 0.386 | 0.441 | 0.394 | 0.398 | 0.213 |
| JEPA `vicreg`, `pred` | 0.360 | 0.390 | 0.417 | 0.410 | 0.242 |
| JEPA default, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 |
| no network: raw patches, `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 |
| JEPA default, constant training channels at unit scale | 0.340 |  |  |  |  |
| TSB-AD's PCA / Sub-PCA, re-run with its tuned settings | 0.307 | 0.323 | 0.417 | 0.326 | 0.146 |

</details>

<details>
<summary>PyOD's detectors, the window scores and the controls with all nine measures</summary>

All 200 multivariate series. No row for `MatrixProfile` and `KShape`, which did not score every series.

| detector | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| **`lejepa`, `score='window'`** | 1 | **0.472** | **0.792** | **0.445** | **0.778** | **0.492** | 0.574 | 0.518 | **0.470** | 0.838 |
| no network (raw windows of 100 timestamps, Gaussian) | 2 | 0.465 | 0.778 | 0.429 | 0.756 | 0.475 | 0.598 | 0.518 | 0.450 | 0.841 |
| **`lejepa`, `score='multiscale'`** | 3 | 0.461 | 0.791 | 0.431 | 0.774 | 0.479 | 0.585 | 0.518 | 0.453 | 0.837 |
| PyOD `TimeSeriesOD` + `KNN` | 4 | 0.452 | 0.769 | 0.418 | 0.747 | 0.470 | 0.577 | 0.515 | 0.470 | 0.848 |
| **`lejepa`, `patch_len=50`, `embed`** | 5 | 0.446 | 0.771 | 0.416 | 0.748 | 0.463 | 0.592 | 0.531 | 0.431 | 0.834 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 6 | 0.440 | 0.764 | 0.400 | 0.745 | 0.460 | 0.553 | 0.494 | 0.409 | 0.833 |
| PyOD `TimeSeriesOD` + `LOF` | 7 | 0.423 | 0.774 | 0.384 | 0.755 | 0.440 | 0.569 | 0.498 | 0.409 | 0.839 |
| PyOD `TimeSeriesOD` + `COPOD` | 8 | 0.413 | 0.762 | 0.381 | 0.741 | 0.436 | 0.596 | 0.497 | 0.420 | 0.825 |
| PyOD `TimeSeriesOD` + `PCA` | 9 | 0.408 | 0.725 | 0.376 | 0.703 | 0.430 | 0.537 | 0.475 | 0.424 | 0.825 |
| PyOD `TimeSeriesOD` + `ECOD` | 10 | 0.406 | 0.766 | 0.376 | 0.744 | 0.430 | 0.616 | 0.503 | 0.403 | 0.830 |
| `lewm`, `pred` | 11 | 0.392 | 0.761 | 0.362 | 0.734 | 0.414 | 0.632 | 0.554 | 0.359 | 0.838 |
| `vicreg`, `pred` | 12 | 0.363 | 0.748 | 0.338 | 0.721 | 0.388 | 0.619 | 0.534 | 0.350 | 0.831 |
| PyOD `TimeSeriesOD` + `HBOS` | 13 | 0.361 | 0.734 | 0.328 | 0.711 | 0.381 | 0.555 | 0.460 | 0.381 | 0.812 |
| `lejepa`, `embed` | 14 | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| PyOD `TimeSeriesOD` + `IForest` | 15 | 0.353 | 0.715 | 0.323 | 0.687 | 0.373 | 0.550 | 0.453 | 0.376 | 0.805 |
| **`lejepa`, `pred` (default)** | 16 | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| no network (raw patches), `embed` | 17 | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| PyOD `LSTMAD` | 18 | 0.329 | 0.740 | 0.295 | 0.685 | 0.359 | 0.673 | **0.582** | 0.341 | **0.858** |
| PyOD `AnomalyTransformer` | 19 | 0.254 | 0.704 | 0.210 | 0.630 | 0.270 | 0.643 | 0.452 | 0.176 | 0.810 |
| PyOD `SpectralResidual` | 20 | 0.237 | 0.709 | 0.229 | 0.667 | 0.285 | **0.906** | 0.508 | 0.264 | 0.813 |
| PyOD `SAND` | 21 | 0.226 | 0.655 | 0.174 | 0.605 | 0.244 | 0.448 | 0.304 | 0.196 | 0.775 |

All 870 univariate series. No row for `MatrixProfile`.

| detector | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| no network (raw patches), `embed` | 1 | **0.508** | 0.841 | 0.446 | 0.802 | 0.486 | 0.703 | 0.611 | 0.504 | 0.908 |
| **`lejepa`, `score='multiscale'`** | 2 | 0.478 | **0.866** | **0.453** | **0.853** | **0.487** | 0.615 | 0.555 | **0.515** | 0.879 |
| no network (raw windows of 100 timestamps, Gaussian) | 3 | 0.471 | 0.844 | 0.417 | 0.824 | 0.463 | 0.523 | 0.471 | 0.483 | 0.886 |
| **`lejepa`, `score='window'`** | 4 | 0.459 | 0.856 | 0.429 | 0.845 | 0.467 | 0.554 | 0.504 | 0.490 | 0.876 |
| **`lejepa`, `patch_len=50`, `embed`** | 5 | 0.452 | 0.853 | 0.404 | 0.835 | 0.444 | 0.570 | 0.511 | 0.489 | 0.879 |
| `lejepa`, `embed` | 6 | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 7 | 0.408 | 0.839 | 0.278 | 0.818 | 0.343 | 0.435 | 0.386 | 0.328 | 0.876 |
| PyOD `TimeSeriesOD` + `KNN` | 8 | 0.404 | 0.846 | 0.315 | 0.828 | 0.374 | 0.456 | 0.415 | 0.356 | 0.882 |
| PyOD `LSTMAD` | 9 | 0.389 | 0.847 | 0.426 | 0.795 | 0.476 | 0.847 | **0.737** | 0.483 | **0.927** |
| PyOD `TimeSeriesOD` + `LOF` | 10 | 0.372 | 0.834 | 0.280 | 0.818 | 0.345 | 0.443 | 0.388 | 0.324 | 0.867 |
| PyOD `SpectralResidual` | 11 | 0.366 | 0.836 | 0.398 | 0.784 | 0.452 | **0.871** | 0.703 | 0.480 | 0.898 |
| `vicreg`, `pred` | 12 | 0.322 | 0.817 | 0.311 | 0.777 | 0.349 | 0.551 | 0.461 | 0.387 | 0.846 |
| `lewm`, `pred` | 13 | 0.296 | 0.818 | 0.272 | 0.772 | 0.320 | 0.557 | 0.464 | 0.347 | 0.844 |
| **`lejepa`, `pred` (default)** | 14 | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| PyOD `TimeSeriesOD` + `PCA` | 15 | 0.245 | 0.694 | 0.205 | 0.662 | 0.244 | 0.303 | 0.266 | 0.234 | 0.801 |
| PyOD `KShape` | 16 | 0.224 | 0.741 | 0.115 | 0.688 | 0.167 | 0.271 | 0.204 | 0.153 | 0.804 |
| PyOD `TimeSeriesOD` + `COPOD` | 17 | 0.222 | 0.679 | 0.182 | 0.648 | 0.216 | 0.287 | 0.249 | 0.221 | 0.782 |
| PyOD `TimeSeriesOD` + `IForest` | 18 | 0.217 | 0.715 | 0.174 | 0.687 | 0.212 | 0.283 | 0.239 | 0.205 | 0.791 |
| PyOD `TimeSeriesOD` + `ECOD` | 19 | 0.208 | 0.664 | 0.174 | 0.633 | 0.211 | 0.288 | 0.240 | 0.206 | 0.776 |
| PyOD `TimeSeriesOD` + `HBOS` | 20 | 0.199 | 0.676 | 0.159 | 0.644 | 0.196 | 0.256 | 0.215 | 0.185 | 0.776 |
| PyOD `SAND` | 21 | 0.189 | 0.691 | 0.097 | 0.631 | 0.146 | 0.257 | 0.182 | 0.139 | 0.785 |
| PyOD `AnomalyTransformer` | 22 | 0.168 | 0.739 | 0.141 | 0.639 | 0.198 | 0.561 | 0.377 | 0.191 | 0.806 |

</details>

The 28 tests, the breakdown per source dataset and the run times are in
[`results/tsb_pyod_tables.md`](https://github.com/kishordgupta/jepa-od/blob/study/results/tsb_pyod_tables.md).

#### 4.3.5 Against the numbers TSB-AD publishes

TSB-AD publishes per-series VUS-PR for its evaluation lists only. Mean VUS-PR there:

| | TSB-AD-M (180 series) | TSB-AD-U (350 series) |
|---|---|---|
| best published detector | 0.313 (CNN) | 0.423 (Sub-PCA) |
| `TSJEPAOD()`, the default, trained / untrained, score `pred` | 0.351 / 0.347 | 0.378 / 0.346 |
| the same, score `embed` | 0.353 / 0.352 | 0.461 / 0.467 |
| no network: Mahalanobis distance of raw patches | 0.345 | 0.465 |

* The default detector is above all 23 published means on the multivariate list and seventh of 33 on the
  univariate one. The lead on the multivariate list is a lead in the mean, not per series (better than
  CNN on 87 of 180 series, p = 0.11), and 0.011 of it comes from a scaling accident (Section 4.4).
* **A place among the published numbers is not a place among PyOD's detectors.** PyOD's classes are far
  above the numbers TSB-AD publishes for the same algorithms (windowed `KNN` 0.445 against 0.184 on the
  multivariate evaluation list). TSB-AD runs those algorithms on the whole series without a training
  prefix.
* The published numbers were not re-run, except PCA and Sub-PCA, and a check on a few series could not
  reproduce some of them from the current code of TSB-AD's repository. "Place" is the place of a mean
  among the published means, and nothing more.

<details>
<summary>Place of every version among the published detectors (evaluation lists, <code>pred</code> and <code>embed</code>)</summary>

Place among the published detectors plus the row itself, by mean VUS-PR: of 24 on the multivariate list,
of 33 on the univariate one.

| version | M `pred` | M `embed` | U `pred` | U `embed` |
|---|---|---|---|---|
| `lejepa` | 0.351 (1 of 24) | 0.353 (1 of 24) | 0.378 (7 of 33) | 0.461 (1 of 33) |
| `ijepa` | 0.288 (8 of 24) | 0.288 (8 of 24) | 0.315 (15 of 33) | 0.299 (16 of 33) |
| `tsjepa` | 0.333 (1 of 24) | 0.342 (1 of 24) | 0.354 (9 of 33) | 0.530 (1 of 33) |
| `tjepa` | 0.306 (5 of 24) | 0.280 (8 of 24) | 0.369 (7 of 33) | 0.375 (7 of 33) |
| `vjepa` | 0.279 (8 of 24) | 0.279 (8 of 24) | 0.305 (15 of 33) | 0.298 (16 of 33) |
| `vjepa21` | 0.292 (8 of 24) | 0.275 (8 of 24) | 0.295 (17 of 33) | 0.293 (17 of 33) |
| `cjepa` | 0.294 (8 of 24) | 0.286 (8 of 24) | 0.317 (15 of 33) | 0.300 (16 of 33) |
| `sjepa` | 0.293 (8 of 24) | 0.286 (8 of 24) | 0.313 (15 of 33) | 0.300 (16 of 33) |
| `salt` | 0.308 (4 of 24) | 0.353 (1 of 24) | 0.337 (13 of 33) | 0.467 (1 of 33) |
| `vicreg` | 0.360 (1 of 24) | 0.359 (1 of 24) | 0.417 (2 of 33) | 0.462 (1 of 33) |
| `kerjepa` | 0.350 (1 of 24) | 0.353 (1 of 24) | 0.379 (6 of 33) | 0.458 (1 of 33) |
| `lpjepa` | 0.353 (1 of 24) | 0.358 (1 of 24) | 0.367 (7 of 33) | 0.432 (1 of 33) |
| `lambdajepa` | 0.355 (1 of 24) | 0.352 (1 of 24) | 0.392 (3 of 33) | 0.425 (1 of 33) |
| `lenepa` | 0.346 (1 of 24) | 0.378 (1 of 24) | 0.356 (9 of 33) | 0.496 (1 of 33) |
| `lewm` | 0.386 (1 of 24) | 0.367 (1 of 24) | 0.394 (3 of 33) | 0.462 (1 of 33) |
| `cfjepa` | 0.255 (12 of 24) | 0.434 (1 of 24) | 0.335 (13 of 33) | 0.530 (1 of 33) |
| `ststjepa` | 0.356 (1 of 24) | 0.352 (1 of 24) | 0.386 (5 of 33) | 0.467 (1 of 33) |
| `hepa` | 0.414 (1 of 24) | 0.377 (1 of 24) | 0.418 (2 of 33) | 0.509 (1 of 33) |
| `subjepa` | 0.380 (1 of 24) | 0.364 (1 of 24) | 0.397 (3 of 33) | 0.466 (1 of 33) |
| `straight` | 0.427 (1 of 24) | 0.364 (1 of 24) | 0.398 (3 of 33) | 0.468 (1 of 33) |
| `motionjepa` | 0.384 (1 of 24) | 0.366 (1 of 24) | 0.388 (5 of 33) | 0.462 (1 of 33) |
| `njepa` | 0.272 (9 of 24) | 0.295 (6 of 24) | 0.326 (13 of 33) | 0.331 (13 of 33) |
| `gmmjepa` | 0.271 (10 of 24) | 0.279 (8 of 24) | 0.324 (14 of 33) | 0.306 (15 of 33) |
| `variational` | 0.297 (6 of 24) | 0.290 (8 of 24) | 0.323 (15 of 33) | 0.301 (15 of 33) |
| `phijepa` | 0.299 (6 of 24) | 0.284 (8 of 24) | 0.316 (15 of 33) | 0.301 (15 of 33) |
| `harjepa` | 0.346 (1 of 24) | 0.352 (1 of 24) | 0.348 (11 of 33) | 0.466 (1 of 33) |
| `scjepa` | 0.122 (23 of 24) | 0.190 (19 of 24) | 0.150 (32 of 33) | 0.325 (14 of 33) |
| `logcosh` | 0.383 (1 of 24) | 0.367 (1 of 24) | 0.387 (5 of 33) | 0.461 (1 of 33) |
| `lindjepa` | 0.395 (1 of 24) | 0.367 (1 of 24) | 0.390 (3 of 33) | 0.465 (1 of 33) |
| `svreg` | 0.379 (1 of 24) | 0.363 (1 of 24) | 0.372 (7 of 33) | 0.459 (1 of 33) |
| `sadl` | 0.386 (1 of 24) | 0.365 (1 of 24) | 0.408 (2 of 33) | 0.459 (1 of 33) |
| `hitsjepa` | 0.285 (8 of 24) | 0.290 (8 of 24) | 0.360 (9 of 33) | 0.343 (12 of 33) |
| `rejepa` | 0.283 (8 of 24) | 0.288 (8 of 24) | 0.269 (20 of 33) | 0.300 (16 of 33) |
| `madjepa` | 0.362 (1 of 24) | 0.286 (8 of 24) | 0.401 (2 of 33) | 0.295 (17 of 33) |
| `midjepa` | 0.390 (1 of 24) | 0.366 (1 of 24) | 0.375 (7 of 33) | 0.462 (1 of 33) |
| `dpc` | 0.208 (16 of 24) | 0.213 (14 of 24) | 0.291 (18 of 33) | 0.434 (1 of 33) |
| `scorejepa` | 0.360 (1 of 24) | 0.361 (1 of 24) | 0.388 (4 of 33) | 0.460 (1 of 33) |
| `glimpse` | 0.345 (1 of 24) | 0.393 (1 of 24) | 0.361 (9 of 33) | 0.532 (1 of 33) |
| `decjepa` | 0.257 (12 of 24) | 0.262 (11 of 24) | 0.305 (15 of 33) | 0.305 (15 of 33) |
| `strokejepa` | 0.254 (12 of 24) | 0.266 (10 of 24) | 0.290 (18 of 33) | 0.469 (1 of 33) |
| `tdcare` | 0.385 (1 of 24) | 0.366 (1 of 24) | 0.373 (7 of 33) | 0.462 (1 of 33) |
| `intact-4od-jepa` | 0.388 (1 of 24) | 0.366 (1 of 24) | 0.407 (2 of 33) | 0.467 (1 of 33) |
| `adajepa` | 0.395 (1 of 24) | 0.357 (1 of 24) | 0.382 (6 of 33) | 0.456 (1 of 33) |
| `rewm` | 0.380 (1 of 24) | 0.367 (1 of 24) | 0.383 (6 of 33) | 0.462 (1 of 33) |
| `migreg` | 0.386 (1 of 24) | 0.365 (1 of 24) | 0.394 (3 of 33) | 0.465 (1 of 33) |
| `apjepa` | 0.370 (1 of 24) | 0.363 (1 of 24) | 0.413 (2 of 33) | 0.473 (1 of 33) |
| `phasejepa` | 0.376 (1 of 24) | 0.361 (1 of 24) | 0.360 (9 of 33) | 0.426 (1 of 33) |
| `pireg` | 0.351 (1 of 24) | 0.352 (1 of 24) | 0.364 (8 of 33) | 0.465 (1 of 33) |
| `atlas` | 0.388 (1 of 24) | 0.365 (1 of 24) | 0.396 (3 of 33) | 0.464 (1 of 33) |
| `l2wm` | 0.382 (1 of 24) | 0.364 (1 of 24) | 0.383 (6 of 33) | 0.469 (1 of 33) |
| `ananke` | 0.310 (4 of 24) | 0.351 (1 of 24) | 0.382 (6 of 33) | 0.471 (1 of 33) |

Highest published means: multivariate CNN 0.313, OmniAnomaly 0.312, PCA 0.310; univariate Sub-PCA 0.423, KShapeAD 0.401, POLY 0.390.

</details>

#### 4.3.6 All nine measures

Every run has the nine measures of TSB-AD, computed with `jepa_od.metrics` (184,520 score vectors). The
tables of Section 4.3.1 show them; the full set per list, score and training is
`results/leaderboard/tsb_nine_measures.csv`.

* AUC-PR and Standard-F1 rank the 51 versions like VUS-PR (rank correlation 0.88 to 0.99), the
  event-based and range-based F1 nearly so (0.69 to 0.86). VUS-ROC and AUC-ROC do so less (0.46 to 0.72).
* PA-F1 turns the multivariate table around (rank correlation −0.28): TSB-AD's own PCA has the highest
  PA-F1 of all rows (0.791) and is 37th of 53 by VUS-PR, and `scjepa`, last by VUS-PR, has the
  fifth-highest PA-F1 of the versions. The highest is that of `adajepa` (0.738), ahead of `straight`
  (0.728).
* The comparisons this report rests on do not depend on the measure: `vicreg`, `lewm`, `subjepa`,
  `straight` and `intact-4od-jepa` are above the default on all nine measures on both sets, and training
  the default helps on all nine. `adajepa` is above the default on all nine on the univariate set and on
  eight on the multivariate set. Of the four of Section 4.3.12, `migreg` is above it on all nine on both
  sets and `phasejepa` on none on the univariate set; of the four of Section 4.3.15, `atlas` is above it on
  all nine on both sets and `pireg` on none on the univariate set. "The EMA versions are worse" holds for
  the precision-recall measures only.
* On the 870 univariate series the control without a network (raw patches, `embed`) is first on two of
  nine measures, VUS-PR included (0.508; the best version has 0.495). `glimpse` is first on three.

<details>
<summary>Do the measures rank the versions alike, and does a comparison depend on the measure?</summary>

Spearman rank correlation, over the trained versions, between the mean VUS-PR and the mean of each other
measure (score `pred`):

| set | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|
| TSB-AD-M (51 versions) | +0.67 | +0.99 | +0.72 | +0.98 | -0.28 | +0.82 | +0.69 | +0.45 |
| TSB-AD-U (51 versions) | +0.60 | +0.88 | +0.46 | +0.93 | +0.80 | +0.86 | +0.77 | +0.86 |

Mean difference A − B over the series of a set, for each measure; in brackets the share of series on
which A is better among those where the two differ. No tests.

| set | A | B | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TSB-AD-M | `vicreg`, `pred` | `lejepa`, `pred` | +0.011 (64 %) | +0.008 (63 %) | +0.012 (70 %) | +0.009 (60 %) | +0.010 (58 %) | +0.003 (63 %) | +0.014 (58 %) | +0.009 (75 %) | +0.003 (66 %) |
| TSB-AD-M | `lewm`, `pred` | `lejepa`, `pred` | +0.040 (76 %) | +0.021 (66 %) | +0.036 (72 %) | +0.021 (65 %) | +0.036 (74 %) | +0.016 (60 %) | +0.034 (62 %) | +0.018 (73 %) | +0.010 (57 %) |
| TSB-AD-M | `straight`, `pred` | `lejepa`, `pred` | +0.077 (80 %) | +0.057 (78 %) | +0.069 (77 %) | +0.054 (70 %) | +0.081 (75 %) | +0.112 (72 %) | +0.109 (72 %) | +0.036 (69 %) | +0.026 (53 %) |
| TSB-AD-M | `hepa`, `pred` | `lejepa`, `pred` | +0.069 (68 %) | +0.030 (68 %) | +0.066 (67 %) | +0.037 (72 %) | +0.058 (65 %) | -0.014 (40 %) | -0.000 (36 %) | +0.070 (76 %) | +0.004 (61 %) |
| TSB-AD-M | `ijepa`, `pred` | `lejepa`, `pred` | -0.057 (39 %) | +0.009 (49 %) | -0.074 (38 %) | +0.004 (48 %) | -0.062 (40 %) | +0.056 (49 %) | -0.021 (41 %) | -0.039 (56 %) | +0.007 (44 %) |
| TSB-AD-M | `lejepa`, `pred` | `lejepa`, untrained, `pred` | +0.005 (65 %) | +0.012 (60 %) | +0.004 (64 %) | +0.013 (59 %) | +0.007 (63 %) | +0.013 (75 %) | +0.013 (73 %) | +0.004 (50 %) | +0.007 (62 %) |
| TSB-AD-M | `lejepa`, `embed` | `lejepa`, `pred` | +0.003 (50 %) | -0.007 (44 %) | +0.003 (48 %) | -0.009 (40 %) | +0.002 (48 %) | +0.003 (51 %) | +0.006 (51 %) | +0.007 (70 %) | +0.002 (61 %) |
| TSB-AD-M | `lejepa`, `embed` | no network (raw patches) | +0.007 (61 %) | +0.001 (66 %) | +0.017 (67 %) | +0.007 (66 %) | +0.013 (58 %) | -0.007 (55 %) | +0.019 (65 %) | +0.044 (72 %) | +0.012 (63 %) |
| TSB-AD-U | `vicreg`, `pred` | `lejepa`, `pred` | +0.055 (77 %) | +0.026 (79 %) | +0.056 (81 %) | +0.031 (77 %) | +0.054 (77 %) | +0.058 (71 %) | +0.066 (76 %) | +0.047 (72 %) | +0.025 (69 %) |
| TSB-AD-U | `lewm`, `pred` | `lejepa`, `pred` | +0.029 (59 %) | +0.027 (56 %) | +0.017 (57 %) | +0.026 (55 %) | +0.025 (55 %) | +0.064 (54 %) | +0.069 (52 %) | +0.006 (52 %) | +0.023 (50 %) |
| TSB-AD-U | `straight`, `pred` | `lejepa`, `pred` | +0.041 (63 %) | +0.030 (63 %) | +0.026 (61 %) | +0.032 (63 %) | +0.033 (59 %) | +0.059 (56 %) | +0.061 (55 %) | +0.011 (56 %) | +0.023 (53 %) |
| TSB-AD-U | `hepa`, `pred` | `lejepa`, `pred` | -0.007 (49 %) | -0.024 (41 %) | -0.014 (46 %) | -0.020 (46 %) | -0.016 (45 %) | -0.047 (31 %) | -0.035 (37 %) | +0.004 (53 %) | -0.001 (52 %) |
| TSB-AD-U | `ijepa`, `pred` | `lejepa`, `pred` | -0.045 (53 %) | +0.006 (57 %) | -0.056 (49 %) | +0.009 (57 %) | -0.041 (49 %) | +0.003 (43 %) | -0.022 (44 %) | -0.050 (50 %) | +0.002 (52 %) |
| TSB-AD-U | `lejepa`, `pred` | `lejepa`, untrained, `pred` | +0.032 (76 %) | +0.052 (80 %) | +0.038 (81 %) | +0.063 (83 %) | +0.041 (79 %) | +0.064 (79 %) | +0.056 (79 %) | +0.046 (74 %) | +0.017 (63 %) |
| TSB-AD-U | `lejepa`, `embed` | `lejepa`, `pred` | +0.178 (70 %) | +0.047 (69 %) | +0.162 (70 %) | +0.062 (68 %) | +0.154 (70 %) | +0.160 (72 %) | +0.171 (72 %) | +0.140 (73 %) | +0.065 (71 %) |
| TSB-AD-U | `lejepa`, `embed` | no network (raw patches) | -0.063 (45 %) | -0.003 (49 %) | -0.029 (54 %) | +0.007 (54 %) | -0.037 (51 %) | -0.050 (46 %) | -0.045 (49 %) | -0.023 (51 %) | -0.022 (44 %) |

</details>

#### 4.3.7 Seven versions of November 2026

Version 0.7.0 adds seven recipes from papers that appeared in November 2026 (Section 2.3). Four change
`lewm`, which predicts the next patch: `logcosh` (a robust loss), `lindjepa` (part of the embedding
follows one linear map), `svreg` (a gated residual predictor with a variance floor) and `sadl` (a
projector with a second regulariser on the encoder). Three hide patches: `hitsjepa` and `rejepa` add
spectral terms, and `madjepa`, the one recipe of the seven written for anomaly detection, adds a
distilled student and a classifier of pseudo-anomalies to the score. The tests were committed before the
runs: on each of the five TSB-AD lists every version against the default, against its zero-epoch control
and, for the four, against `lewm` (90 tests, Holm over the 90); the same on the small benchmarks (54
tests). Default score `pred`, class defaults, one seed on TSB-AD and five on the small benchmarks.

Mean of `pred`, trained / zero-epoch control: VUS-PR on all 200 multivariate and all 870 univariate
series of TSB-AD, point-wise ROC-AUC on the small benchmarks; the highest trained value of a column is
bold. The last three columns give the tests after correction; TSB-AD has five lists.

| version | TSB-AD-M (200) | TSB-AD-U (870) | synthetic | SKAB | NAB | TSB-AD lists ahead of / behind the default | TSB-AD lists ahead of / behind `lewm` | SKAB against the default |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 / 0.347 | 0.267 / 0.235 | **0.941** / 0.798 | 0.825 / 0.831 | 0.628 / 0.671 | | | |
| `lewm` | 0.392 / 0.371 | 0.296 / 0.219 | 0.933 / 0.799 | 0.726 / 0.810 | 0.622 / 0.661 | | | |
| `logcosh` | 0.388 / 0.371 | 0.288 / 0.219 | 0.934 / 0.799 | 0.714 / 0.810 | 0.619 / 0.661 | 1 / 0 | 0 / 3 | behind |
| `lindjepa` | **0.401** / 0.368 | **0.338** / 0.313 | 0.930 / 0.845 | 0.663 / 0.754 | 0.623 / 0.550 | 2 / 0 | 1 / 0 | behind |
| `svreg` | 0.385 / 0.355 | 0.330 / 0.323 | 0.920 / 0.870 | 0.481 / 0.545 | 0.620 / 0.557 | 2 / 0 | 1 / 1 | behind |
| `sadl` | 0.393 / 0.352 | 0.303 / 0.166 | 0.915 / 0.578 | 0.295 / 0.734 | 0.590 / 0.603 | 4 / 0 | 2 / 0 | behind |
| `hitsjepa` | 0.289 / 0.126 | 0.240 / 0.129 | 0.859 / 0.507 | 0.618 / 0.398 | 0.607 / 0.552 | 0 / 1 | | behind |
| `rejepa` | 0.286 / 0.148 | 0.168 / 0.133 | 0.816 / 0.455 | 0.584 / 0.458 | 0.616 / 0.479 | 0 / 3 | | behind |
| `madjepa` | 0.365 / 0.349 | 0.296 / 0.239 | 0.930 / 0.802 | **0.840** / 0.839 | **0.650** / 0.653 | 3 / 0 | | ahead |

On the synthetic series and on NAB no version is separated from the default.

* **Five of the seven are ahead of the default somewhere on TSB-AD and behind it nowhere there.** `sadl`
  is ahead on four of the five lists (by 0.029 to 0.085), `madjepa` on three (0.011 to 0.033), `lindjepa`
  and `svreg` on two (by 0.12 on the 472 further univariate series), `logcosh` on one. `rejepa` is behind
  on three lists and `hitsjepa` on one.
* **Four of those five change `lewm`, which was ahead already, and against `lewm` they add something on
  univariate series only.** `logcosh` is behind `lewm` on three lists, by 0.003 to 0.010: the robust loss
  does not help. `lindjepa` and `svreg` are ahead of it on the 472 further univariate series (+0.085 and
  +0.086), `sadl` on the two larger univariate lists (+0.013 and +0.007). On the multivariate lists none
  is ahead of `lewm`.
* **The gain of `lindjepa` and `svreg` is the YAHOO series, and their untrained networks have it too**
  (not a planned test). They have 0.370 and 0.387 on the 259 YAHOO series against 0.208 for `lewm`, and
  0.362 and 0.390 with zero epochs; on the other 611 univariate series they are slightly below `lewm`.
  Both predictors start near "the next embedding is the current one". On the 29 univariate OPPORTUNITY
  series they fall to 0.214 and 0.083, against 0.804 for the default.
* **`sadl` gains on ECG and UCR series, where the default is weakest** (not a planned test): 0.281 against
  0.156 on the 49 multivariate ECG recordings and 0.146 against 0.036 on the 228 UCR series, from
  training. The window scores of Section 4.3.3 are far above that on the same series.
* **`madjepa` is the only one that is never behind the default.** It is ahead on three TSB-AD lists and
  on SKAB, by small margins (0.013 and 0.029 in the pooled means, 0.015 on SKAB), and better on 132 of
  200 multivariate and 547 of 870 univariate series.
* **SKAB turns the picture around.** Six of the seven are behind the default there. `sadl` falls below
  chance after training (0.295; 0.734 with zero epochs), for a reason that was not looked for.
* **Training helps the default score of all seven on TSB-AD**: 26 of the 35 tests are significant, all
  with the trained model ahead.
* **None of them changes the conclusions of this report.** None is first of the 34 versions on any list.
  The highest pooled means, those of `lindjepa`, are below PyOD's windowed `KNN` (0.452 and 0.404) and
  `AutoEncoder` (0.440 and 0.408), below `score='window'` of the default version (0.472 and 0.459) and,
  on the univariate series, below the Gaussian on raw patches without a network (0.508). The default
  version and score stay as they are.

<details>
<summary>Mean VUS-PR of <code>pred</code> on each of the five lists, trained / zero-epoch control, and
the place among the 34 versions the library had then</summary>

| version | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) |
|---|---|---|---|---|---|
| `lejepa` (default) | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 |
| `lewm` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 |
| `logcosh` | 0.383 / 0.369, 7th | 0.426 / 0.391, 9th | 0.387 / 0.309, 11th | 0.400 / 0.304, 3rd | 0.203 / 0.143, 10th |
| `lindjepa` | 0.395 / 0.366, 3rd | 0.453 / 0.385, 2nd | 0.390 / 0.357, 9th | 0.362 / 0.331, 10th | 0.297 / 0.279, 3rd |
| `svreg` | 0.379 / 0.352, 9th | 0.437 / 0.380, 6th | 0.372 / 0.345, 15th | 0.340 / 0.339, 14th | 0.298 / 0.306, 2nd |
| `sadl` | 0.386 / 0.348, 4th | 0.448 / 0.384, 3rd | 0.408 / 0.230, 3rd | 0.367 / 0.201, 8th | 0.219 / 0.114, 6th |
| `hitsjepa` | 0.285 / 0.123, 28th | 0.325 / 0.155, 31st | 0.360 / 0.226, 18th | 0.329 / 0.172, 19th | 0.143 / 0.053, 26th |
| `rejepa` | 0.283 / 0.144, 29th | 0.312 / 0.182, 32nd | 0.269 / 0.226, 33rd | 0.217 / 0.141, 33rd | 0.089 / 0.063, 34th |
| `madjepa` | 0.362 / 0.348, 10th | 0.396 / 0.352, 10th | 0.401 / 0.348, 4th | 0.373 / 0.305, 7th | 0.210 / 0.152, 9th |
| first of the 34 | `straight` 0.427 | `hepa` 0.481 | `hepa` 0.418 | `vicreg` 0.410 | `lenepa` 0.342 |

</details>

All 144 tests, the other two scores, the means per source dataset and the fitting times are in
`results/tsb_seven_tables.md` and in Section 7.18 of `REPORT.md`.

#### 4.3.8 Three versions of December 2026

Three further recipes were added on 10 December 2026, from papers of 29 November to 4 December
(Section 2.3); the library has them from version 0.9.0. All three papers train on videos with actions;
here a patch takes the place of a frame and there are no actions, as for `lewm`. `midjepa` predicts the
embedding of the middle patch of an interval from those of its two ends, recursively. `dpc` and
`scorejepa` turn the predictor of the next patch into a denoiser and score with the error of its estimate
from pure noise (`dpc`, our choice) and with the paper's energy at two noise levels (`scorejepa`). The
tests were committed before the runs: on each of the five TSB-AD lists every version against the default,
against its zero-epoch control and against `lewm`, which is the plain form of what the three do (45
tests, Holm over the 45); the same on the small benchmarks (27 tests). Default score `pred`, class
defaults, one seed on TSB-AD and five on the small benchmarks. Before the plan was written the three had
been fitted on one series of the generator of the synthetic series, and `dpc` got a layer normalisation
of its latents after that check, so the synthetic series are not unseen for these three.

Mean of `pred`, trained / zero-epoch control: VUS-PR on all 200 multivariate and all 870 univariate
series of TSB-AD, point-wise ROC-AUC on the small benchmarks; the highest trained value of a column is
bold. The last three columns give the tests after correction; TSB-AD has five lists.

| version | TSB-AD-M (200) | TSB-AD-U (870) | synthetic | SKAB | NAB | TSB-AD lists ahead of / behind the default | TSB-AD lists ahead of / behind `lewm` | SKAB against the default |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 / 0.347 | 0.267 / 0.235 | **0.941** / 0.798 | **0.825** / 0.831 | **0.628** / 0.671 | | | |
| `lewm` | **0.392** / 0.371 | 0.296 / 0.219 | 0.933 / 0.799 | 0.726 / 0.810 | 0.622 / 0.661 | | | |
| `midjepa` | 0.391 / 0.386 | **0.335** / 0.278 | 0.768 / 0.738 | 0.520 / 0.490 | 0.600 / 0.667 | 1 / 0 | 1 / 1 | behind |
| `dpc` | 0.218 / 0.151 | 0.304 / 0.145 | 0.912 / 0.500 | 0.280 / 0.503 | 0.552 / 0.545 | 1 / 2 | 1 / 3 | behind |
| `scorejepa` | 0.363 / 0.346 | 0.309 / 0.244 | 0.839 / 0.761 | 0.764 / 0.809 | 0.618 / 0.593 | 1 / 0 | 1 / 2 | behind |

On the synthetic series `midjepa` and `scorejepa` are behind the default and `dpc` is not separated from
it; on NAB no version is separated.

* **All three are ahead of the default on one list, the 472 further univariate series, and on no other.**
  There `dpc` is ahead by 0.139, `midjepa` by 0.122 and `scorejepa` by 0.064 (default 0.177). On the other
  four lists `midjepa` and `scorejepa` are not separated from the default; `dpc` is behind it on both
  evaluation lists, by 0.143 and 0.087.
* **None of the three adds to `lewm` anywhere else.** Against `lewm` all three are ahead on the same 472
  series (`dpc` +0.104, `midjepa` +0.087, `scorejepa` +0.028). Elsewhere `midjepa` is behind on the
  univariate evaluation list (by 0.019), `scorejepa` on both multivariate lists (by 0.026 and 0.056) and
  `dpc` on three lists (by 0.103 to 0.179). A denoiser as predictor does not do more in this detector
  than regression of the next embedding.
* **The lead on the 472 series is YAHOO and WSD** (not a planned test). On the 259 YAHOO series `dpc` has
  0.421 and `midjepa` 0.384, against 0.215 for the default and 0.208 for `lewm`; on the 111 WSD series the
  three have 0.414 to 0.477, against 0.265 and 0.383. For `midjepa` the YAHOO score is mostly there
  before training (0.346 with zero epochs), as for `lindjepa` and `svreg` in Section 4.3.7; for `dpc` it
  is learned (0.121 with zero epochs).
* **`midjepa` has the third highest mean of the 37 versions on the univariate series and the sixth
  highest on the multivariate ones** (0.335 and 0.391; no test). It fails where the normal series itself
  moves: 0.077 on the 29 univariate OPPORTUNITY series, against 0.804 for the default.
* **`dpc` is next to last of the 37 on the multivariate series and eighth on the univariate ones** (0.218
  and 0.304; no test). It learns the most of the three and breaks down on single source datasets
  (Exathlon: 0.286 against 0.898 for the default on the multivariate series). Its `embed` score is the
  third highest of the 37 on the univariate series (0.471; 0.468 with zero epochs).
* **`scorejepa` is a small and even change.** It is never behind the default on TSB-AD and has higher
  means on all five lists (by 0.009 to 0.065); it is 13th of 37 on the multivariate and 6th on the
  univariate series.
* **Training helps the default score of all three on TSB-AD**: 11 of the 15 tests are significant, all
  with the trained model ahead.
* **On SKAB all three are behind the default, and two of them fail.** `scorejepa` has 0.764. `midjepa`
  has 0.520, near chance, while its `embed` score has 0.861 on the same embeddings. `dpc` falls below
  chance after training (0.280; 0.503 with zero epochs).
* **None of them changes the conclusions of this report.** None is first of the 37 versions on any list.
  The highest pooled means of the three, those of `midjepa`, are below PyOD's windowed `KNN` (0.452 and
  0.404), below `score='window'` of the default version (0.472 and 0.459) and, on the univariate series,
  below the Gaussian on raw patches without a network (0.508). The default version and score stay as
  they are.

<details>
<summary>Mean VUS-PR of <code>pred</code> on each of the five lists, trained / zero-epoch control, and
the place among the 37 trained versions</summary>

| version | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) |
|---|---|---|---|---|---|
| `lejepa` (default) | 0.351 / 0.347, 17th | 0.363 / 0.353, 22nd | 0.378 / 0.346, 15th | 0.337 / 0.304, 18th | 0.177 / 0.146, 19th |
| `lewm` | 0.386 / 0.369, 6th | 0.441 / 0.391, 5th | 0.394 / 0.309, 7th | 0.398 / 0.304, 5th | 0.213 / 0.143, 11th |
| `midjepa` | 0.390 / 0.384, 4th | 0.396 / 0.402, 10th | 0.375 / 0.327, 16th | 0.392 / 0.309, 8th | 0.299 / 0.239, 3rd |
| `dpc` | 0.208 / 0.148, 36th | 0.309 / 0.183, 35th | 0.291 / 0.207, 35th | 0.283 / 0.166, 35th | 0.316 / 0.097, 2nd |
| `scorejepa` | 0.360 / 0.344, 13th | 0.386 / 0.363, 13th | 0.388 / 0.323, 10th | 0.402 / 0.312, 2nd | 0.241 / 0.179, 7th |
| first of the 37 | `straight` 0.427 | `hepa` 0.481 | `hepa` 0.418 | `vicreg` 0.410 | `lenepa` 0.342 |

</details>

All 72 tests, the other two scores, the means per source dataset and the fitting times are in
`results/tsb_three_tables.md`, `results/tsb_three_report.md` and in Section 7.19 of `REPORT.md`.

#### 4.3.9 The first 37 versions with three seeds

Sections 4.3.1 to 4.3.8 have one seed for 35 of the 37 versions of 10 December. On 11 December 2026 each
of the 37 was run with two more seeds (0 and 1), trained and with zero epochs, on all five lists: 700 runs,
of which 14 existed. The plan was committed before the runs. The value of a series is its mean VUS-PR over the two
new seeds, default score `pred`; the series are pooled into the 200 multivariate and the 870 univariate
ones; each version is tested against the default (72 tests, Holm over the 72) and against its own
zero-epoch control (74 tests, Holm over the 74). Seed 42 is in no test: the same tests on seed 42 alone
are what the readings are compared with. A difference is called robust to sources when its interval from
a bootstrap over source datasets excludes zero.

| each version against the default (72 tests) | ahead | behind | not separated | mixed | ahead, robust to sources | behind, robust to sources |
|---|---|---|---|---|---|---|
| the two new seeds (the planned tests) | 28 | 20 | 24 | 0 | 14 | 6 |
| seed 42 alone | 28 | 20 | 23 | 1 | 12 | 7 |

| each version against its zero-epoch control (74 tests) | training helps | training hurts | not separated |
|---|---|---|---|
| the two new seeds (the planned tests) | 64 | 0 | 10 |
| seed 42 alone | 70 | 0 | 4 |

* **The readings of one seed are repeated.** 65 of the 72 readings against the default are the same; of
  the 48 leads and deficits of seed 42, 45 are repeated, and no lead became a deficit or the reverse.
* **One lead is gone: `dpc` on the univariate set.** It has 0.304 with seed 42 and 0.250 and 0.264 with
  the new seeds, against 0.266 to 0.267 for the default. On the 472 further univariate series (Section 4.3.8) about
  half of its lead is left; the plan has no test for single lists. Two deficits are no longer separated
  (`vjepa21`, `harjepa`), and three readings are new on the multivariate set: `tsjepa` and `phijepa`
  behind, `scorejepa` ahead by 0.009.
* **Half of the leads rest on particular source datasets, as before.** The four largest leads on the
  univariate set (`lindjepa`, `midjepa`, `svreg`, `lenepa`, 0.072 to 0.087) are not robust to sources, and
  the lead of `hepa` on the multivariate set (0.062) no longer is.
* **Training helps the default score in 64 of 74 tests and hurts in none.** For the default version on the
  multivariate series the gain (0.004) is not separated from zero with the new seeds; on the univariate
  series it is (0.029).
* **The order holds on the multivariate set and less on the univariate one.** Rank correlation of the 37
  means between the seeds 0 and 1: 0.978 and 0.908. On the multivariate set the same ten versions hold the
  first ten places with each seed and the mean of a version moves by 0.005 between seeds (median). On the
  univariate set it moves by 0.012 and for 13 versions by more than 0.02; `scjepa` has 0.140, 0.111 and
  0.277, last with two seeds and 15th with the third.
* **The seed's effect on the univariate set is mostly YAHOO** (259 of the 870 series; not in the plan).
  Between the seeds 0 and 1 the rank correlation of the versions is 0.739 on YAHOO and 0.982 on the other
  611 series.

Mean VUS-PR of `pred` over the three seeds, trained (no test):

| set | first five versions | default |
|---|---|---|
| multivariate (200 series) | `straight` 0.426, `hepa` 0.417, `lindjepa` 0.400, `sadl` 0.392, `lewm` 0.391 | 0.352, 17th of 37 |
| univariate (870 series) | `lindjepa` 0.348, `midjepa` 0.347, `svreg` 0.343, `lenepa` 0.341, `sadl` 0.323 | 0.266, 19th of 37 |

The leaderboards with each seed, the seed's effect per version, the other two scores, the nine measures
and all 146 tests are in `results/tsb_seeds_tables.md`, `results/tsb_seeds_report.md` and in Section 7.20
of `REPORT.md`. `LEADERBOARD.md` shows seed 42 and, in its section on three seeds, every seed.

#### 4.3.10 Six versions of the middle of December 2026

Six further recipes were added between 15 and 18 December 2026 (Section 2.3). The library has the first
four from version 0.10.0 and the last two from version 0.11.0.

* **Four from papers of 7 to 14 December.** `glimpse` and `decjepa` hide patches, like `ijepa`: `glimpse`
  replaces the hidden samples at the input and lets the encoder read the whole masked window, and `decjepa`
  removes frequencies from the context and adds a decoder. `strokejepa` and `tdcare` predict the next
  patch, like `lewm`: `strokejepa` towards an EMA copy that reads the whole window, `tdcare` with two
  auxiliary classifiers.
* **`intact-4od-jepa`** is `lewm` with the intent-to-action operator of INTACT, a world model for robot
  control. A series has no actions, so the change of the series from one patch to the next stands in for
  them. The paper did not test this: the version is not the paper's model, and nothing here is a result
  about INTACT.
* **`adajepa`** changes the scoring and not the training. After `fit` it has the weights of `straight`, and
  while it scores a series it keeps learning from it, one update per patch. Its benchmark compares it with
  `straight`, the same fitted weights without the updates.

The tests were committed before the runs: on each of the five TSB-AD lists every version against the
default, against its zero-epoch control and against the plain version of what it does (`ijepa` for
`glimpse` and `decjepa`, `lewm` for `strokejepa`, `tdcare` and `intact-4od-jepa`, `straight` for
`adajepa`), with a Holm correction inside each family (Section 3.4); the same on the small benchmarks.
Default score `pred`, class defaults, five seeds on the small benchmarks. On TSB-AD all six also have the
seeds 0 and 1.

Mean of `pred` with seed 42, trained / zero-epoch control: VUS-PR on all 200 multivariate and all 870
univariate series of TSB-AD, point-wise ROC-AUC on the small benchmarks; the highest trained value of a
column is bold. The last four columns give the tests after correction; TSB-AD has five lists. With zero
epochs `adajepa` still learns while it scores.

| version | TSB-AD-M (200) | TSB-AD-U (870) | synthetic | SKAB | NAB | TSB-AD lists ahead of / behind the default | plain version | TSB-AD lists ahead of / behind the plain version | SKAB against the default |
|---|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 / 0.347 | 0.267 / 0.235 | **0.941** / 0.798 | **0.825** / 0.831 | 0.628 / 0.671 |  |  |  |  |
| `ijepa` | 0.295 / 0.137 | 0.222 / 0.090 | 0.885 / 0.519 | 0.431 / 0.422 | 0.614 / 0.521 |  |  |  |  |
| `lewm` | 0.392 / 0.371 | 0.296 / 0.219 | 0.933 / 0.799 | 0.726 / 0.810 | 0.622 / 0.661 |  |  |  |  |
| `straight` | **0.429** / 0.371 | 0.308 / 0.219 | 0.894 / 0.799 | 0.632 / 0.810 | 0.622 / 0.661 |  |  |  |  |
| `glimpse` | 0.350 / 0.170 | 0.287 / 0.059 | 0.895 / 0.493 | 0.669 / 0.622 | 0.582 / 0.517 | 1 / 0 | `ijepa` | 3 / 0 | behind |
| `decjepa` | 0.267 / 0.126 | 0.212 / 0.129 | 0.869 / 0.507 | 0.610 / 0.398 | 0.606 / 0.552 | 0 / 1 | `ijepa` | 0 / 2 | behind |
| `strokejepa` | 0.265 / 0.167 | 0.287 / 0.133 | 0.920 / 0.486 | 0.542 / 0.574 | 0.622 / 0.513 | 1 / 0 | `lewm` | 1 / 3 | behind |
| `tdcare` | 0.390 / 0.371 | 0.274 / 0.219 | 0.927 / 0.799 | 0.659 / 0.810 | 0.620 / 0.661 | 2 / 0 | `lewm` | 0 / 2 | behind |
| `intact-4od-jepa` | 0.393 / 0.371 | 0.314 / 0.219 | 0.931 / 0.799 | 0.670 / 0.810 | 0.617 / 0.661 | 4 / 0 | `lewm` | 2 / 0 | behind |
| `adajepa` | 0.394 / 0.372 | **0.357** / 0.232 | 0.864 / 0.830 | 0.368 / 0.318 | **0.676** / 0.586 | 2 / 0 | `straight` | 1 / 0 | behind |

The same six against the default with the seeds 0 and 1, on the two pooled sets (planned tests; a series
counts with its mean over the two seeds; "robust to sources" as in Section 4.3.9):

| version | multivariate (200): version / default | difference | reading | robust to sources | univariate (870): version / default | difference | reading | robust to sources |
|---|---|---|---|---|---|---|---|---|
| `glimpse` | 0.353 / 0.352 | +0.001 | not separated | no | 0.275 / 0.266 | +0.009 | not separated | no |
| `decjepa` | 0.278 / 0.352 | -0.075 | behind | no | 0.223 / 0.266 | -0.043 | not separated | no |
| `strokejepa` | 0.283 / 0.352 | -0.069 | not separated | no | 0.286 / 0.266 | +0.019 | ahead | no |
| `tdcare` | 0.390 / 0.352 | +0.038 | ahead | yes | 0.291 / 0.266 | +0.025 | ahead | no |
| `intact-4od-jepa` | 0.390 / 0.352 | +0.038 | ahead | yes | 0.323 / 0.266 | +0.057 | ahead | yes |
| `adajepa` | 0.393 / 0.352 | +0.041 | ahead | no | 0.383 / 0.266 | +0.117 | ahead | no |

* **None of the six is a reason to leave the default.** All six are behind it on SKAB (0.368 to 0.670
  against 0.825), and none is first on any of the five lists.
* **`tdcare` and `intact-4od-jepa` have the lead of `lewm`.** Both are ahead of the default on both sets
  with the two further seeds. Against `lewm`, `tdcare` is level on the multivariate lists and behind on
  the two large univariate lists (by 0.022 and 0.023), and `intact-4od-jepa` is level on the multivariate
  series and ahead on the univariate ones by 0.018 with seed 42 and 0.016 with the two further seeds. Which
  part of `intact-4od-jepa` does that is not known: it also has SIGReg at weight 0.02 where `lewm` has
  0.1, and the two were not varied apart.
* **The optional score of `intact-4od-jepa` leads on univariate series through a few sources.** With
  `variant_params={'pred_score': 'action'}` the `pred` score has 0.388 on the univariate series, the
  highest `pred` mean of all versions, and that lead does not hold when the source datasets are resampled:
  it is YAHOO, WSD and a few small sources, and most of it is there before training (0.341 with zero
  epochs). On the multivariate series that score is behind `lewm` by 0.080. It is not in the tables of this
  page.
* **For `adajepa` the adaptation helps on the univariate series and hurts on the multivariate ones, each
  through one source dataset.** Against `straight` it has 0.357 against 0.308 on the univariate series and
  0.394 against 0.429 on the multivariate ones; neither difference is robust to sources. The 259 YAHOO
  series rise from 0.240 to 0.415 and the 25 GHL series fall from 0.348 to 0.016; without YAHOO the
  difference is −0.003 and without GHL +0.008 (not planned tests). The adaptation gains where anomalies are
  short and loses where an anomaly is a change that lasts. On SKAB, where every series has one long
  anomalous stretch, that stretch ends up with lower scores than the rest (0.368, below 0.5). Scoring took
  19 times as long as for `straight`.
* **`glimpse` improves on `ijepa`, `decjepa` does not.** `glimpse` is ahead of `ijepa` on three lists (by
  0.046 to 0.079) and `decjepa` behind it on two (by 0.031 and 0.012). Against the default `glimpse` is not
  separated with the two further seeds; its univariate lead of seed 42 (0.020) was one seed. Its `embed`
  score has the second highest mean of the 43 versions on the multivariate series (0.398; `cfjepa` 0.444)
  and the third highest on the univariate ones (0.472), and it is there before training (0.390 and 0.469;
  no test).
* **`strokejepa` is a version for one kind of series.** It is behind `lewm` on three lists (by 0.104 to
  0.133) and ahead on the 472 further univariate series (by 0.074). Its univariate lead over the default is
  YAHOO and WSD, and it loses much on Exathlon (0.377 against 0.898 for the default). On the GHL series it
  has 0.216, where only `straight` is higher.
* **Training helps the default score of all six on TSB-AD**: 25 of the 30 tests on the lists are
  significant, all with the trained model ahead.
* **None of them changes the conclusions of this report.** The highest pooled means of the six, those of
  `adajepa` (0.394 and 0.357), are below PyOD's windowed `KNN` (0.452 and 0.404), below `score='window'` of
  the default version (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches
  without a network (0.508). The default version and score stay as they are.

<details>
<summary>Mean VUS-PR of <code>pred</code> on each of the five lists with seed 42, trained / zero-epoch
control, and the place among the 43 trained versions</summary>

| version | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) |
|---|---|---|---|---|---|
| `lejepa` (default) | 0.351 / 0.347, 20th | 0.363 / 0.353, 27th | 0.378 / 0.346, 17th | 0.337 / 0.304, 22nd | 0.177 / 0.146, 24th |
| `ijepa` | 0.288 / 0.135, 33rd | 0.359 / 0.159, 29th | 0.315 / 0.141, 35th | 0.305 / 0.127, 35th | 0.144 / 0.048, 33rd |
| `lewm` | 0.386 / 0.369, 8th | 0.441 / 0.391, 5th | 0.394 / 0.309, 8th | 0.398 / 0.304, 6th | 0.213 / 0.143, 15th |
| `straight` | 0.427 / 0.369, 1st | 0.444 / 0.391, 4th | 0.398 / 0.309, 6th | 0.396 / 0.304, 7th | 0.232 / 0.143, 11th |
| `glimpse` | 0.345 / 0.163, 24th | 0.391 / 0.230, 14th | 0.361 / 0.081, 23rd | 0.373 / 0.084, 13th | 0.223 / 0.039, 12th |
| `decjepa` | 0.257 / 0.123, 39th | 0.356 / 0.155, 31st | 0.305 / 0.226, 38th | 0.306 / 0.172, 32nd | 0.133 / 0.053, 39th |
| `strokejepa` | 0.254 / 0.162, 41st | 0.371 / 0.214, 23rd | 0.290 / 0.201, 41st | 0.271 / 0.143, 41st | 0.286 / 0.082, 7th |
| `tdcare` | 0.385 / 0.369, 9th | 0.431 / 0.391, 9th | 0.373 / 0.309, 19th | 0.382 / 0.304, 10th | 0.190 / 0.143, 20th |
| `intact-4od-jepa` | 0.388 / 0.369, 6th | 0.435 / 0.391, 7th | 0.407 / 0.309, 4th | 0.406 / 0.304, 2nd | 0.236 / 0.143, 10th |
| `adajepa` | 0.395 / 0.371, 4th | 0.390 / 0.377, 16th | 0.382 / 0.291, 15th | 0.378 / 0.283, 11th | 0.337 / 0.182, 2nd |
| first of the 43 | `straight` 0.427 | `hepa` 0.481 | `hepa` 0.418 | `vicreg` 0.410 | `lenepa` 0.342 |

</details>

All tests, the other two scores, the means per source dataset and the costs are in
`results/tsb_four_report.md`, `results/tsb_intact_report.md` and `results/tsb_ada_report.md` and in Sections
7.21 to 7.24 of `REPORT.md`.

#### 4.3.11 All 51 versions with three seeds

Every version has the seeds 42, 0 and 1 with the default score: the first 37 from Section 4.3.9, six
from Section 4.3.10, four from Section 4.3.12 and the four newest from Section 4.3.15. The two tables give the mean VUS-PR of the
trained version with each seed and over the three, sorted by the mean of the three; then the largest
difference between two seeds, and the
mean of the three seeds for the same network with zero training epochs. The highest value of a column is
bold. The tables hold no tests: the planned tests against the default and against the zero-epoch control
are in the four sections named. The versions on the network of `lewm` share its zero-epoch runs, `pireg`
shares those of the default version, and `adajepa` with zero epochs still learns while it scores.

All 200 multivariate series:

| version | place | seed 42 | seed 0 | seed 1 | mean of the three seeds | largest difference between seeds | zero epochs, mean of the three seeds |
|---|---|---|---|---|---|---|---|
| `straight` | 1 | **0.429** | **0.424** | **0.425** | **0.426** | 0.005 | 0.364 |
| `hepa` | 2 | 0.421 | 0.414 | 0.415 | 0.417 | 0.007 | **0.396** |
| `lindjepa` | 3 | 0.401 | 0.396 | 0.403 | 0.400 | 0.006 | 0.361 |
| `adajepa` | 4 | 0.394 | 0.394 | 0.393 | 0.393 | 0.002 | 0.370 |
| `sadl` | 5 | 0.393 | 0.395 | 0.388 | 0.392 | 0.006 | 0.345 |
| `atlas` | 6 | 0.393 | 0.391 | 0.392 | 0.392 | 0.002 | 0.364 |
| `intact-4od-jepa` | 7 | 0.393 | 0.388 | 0.392 | 0.391 | 0.005 | 0.364 |
| `migreg` | 8 | 0.392 | 0.390 | 0.391 | 0.391 | 0.001 | 0.364 |
| `lewm` | 9 | 0.392 | 0.389 | 0.391 | 0.391 | 0.003 | 0.364 |
| `tdcare` | 10 | 0.390 | 0.388 | 0.392 | 0.390 | 0.004 | 0.364 |
| `midjepa` | 11 | 0.391 | 0.387 | 0.390 | 0.389 | 0.004 | 0.389 |
| `l2wm` | 12 | 0.388 | 0.389 | 0.389 | 0.388 | 0.001 | 0.387 |
| `motionjepa` | 13 | 0.389 | 0.386 | 0.388 | 0.388 | 0.002 | 0.364 |
| `logcosh` | 14 | 0.388 | 0.383 | 0.383 | 0.385 | 0.005 | 0.364 |
| `rewm` | 15 | 0.385 | 0.383 | 0.385 | 0.384 | 0.003 | 0.364 |
| `svreg` | 16 | 0.385 | 0.380 | 0.384 | 0.383 | 0.005 | 0.353 |
| `phasejepa` | 17 | 0.382 | 0.383 | 0.383 | 0.383 | 0.001 | 0.380 |
| `subjepa` | 18 | 0.385 | 0.381 | 0.382 | 0.383 | 0.004 | 0.364 |
| `apjepa` | 19 | 0.371 | 0.371 | 0.371 | 0.371 | 0.000 | 0.365 |
| `madjepa` | 20 | 0.365 | 0.364 | 0.364 | 0.365 | 0.001 | 0.349 |
| `vicreg` | 21 | 0.363 | 0.364 | 0.363 | 0.363 | 0.001 | 0.348 |
| `scorejepa` | 22 | 0.363 | 0.360 | 0.362 | 0.362 | 0.002 | 0.346 |
| `ststjepa` | 23 | 0.358 | 0.359 | 0.358 | 0.358 | 0.001 | 0.348 |
| `lambdajepa` | 24 | 0.357 | 0.358 | 0.356 | 0.357 | 0.001 | 0.348 |
| `lpjepa` | 25 | 0.356 | 0.357 | 0.356 | 0.356 | 0.001 | 0.348 |
| `lejepa` (default) | 26 | 0.352 | 0.353 | 0.352 | 0.352 | 0.001 | 0.348 |
| `pireg` | 27 | 0.351 | 0.353 | 0.352 | 0.352 | 0.002 | 0.348 |
| `glimpse` | 28 | 0.350 | 0.357 | 0.349 | 0.352 | 0.008 | 0.172 |
| `kerjepa` | 29 | 0.351 | 0.353 | 0.351 | 0.352 | 0.001 | 0.348 |
| `lenepa` | 30 | 0.348 | 0.353 | 0.355 | 0.352 | 0.007 | 0.351 |
| `harjepa` | 31 | 0.347 | 0.349 | 0.348 | 0.348 | 0.002 | 0.348 |
| `tsjepa` | 32 | 0.334 | 0.344 | 0.332 | 0.336 | 0.012 | 0.177 |
| `tjepa` | 33 | 0.311 | 0.354 | 0.341 | 0.335 | 0.043 | 0.160 |
| `ananke` | 34 | 0.316 | 0.331 | 0.323 | 0.323 | 0.015 | 0.340 |
| `cjepa` | 35 | 0.301 | 0.307 | 0.303 | 0.304 | 0.006 | 0.139 |
| `variational` | 36 | 0.305 | 0.295 | 0.311 | 0.304 | 0.016 | 0.145 |
| `sjepa` | 37 | 0.302 | 0.301 | 0.306 | 0.303 | 0.004 | 0.139 |
| `salt` | 38 | 0.310 | 0.302 | 0.289 | 0.300 | 0.021 | 0.130 |
| `phijepa` | 39 | 0.308 | 0.294 | 0.291 | 0.298 | 0.016 | 0.115 |
| `hitsjepa` | 40 | 0.289 | 0.304 | 0.296 | 0.297 | 0.015 | 0.136 |
| `ijepa` | 41 | 0.295 | 0.297 | 0.295 | 0.296 | 0.002 | 0.139 |
| `gmmjepa` | 42 | 0.279 | 0.293 | 0.312 | 0.294 | 0.033 | 0.139 |
| `vjepa` | 43 | 0.286 | 0.280 | 0.300 | 0.288 | 0.020 | 0.139 |
| `rejepa` | 44 | 0.286 | 0.274 | 0.286 | 0.282 | 0.012 | 0.147 |
| `vjepa21` | 45 | 0.297 | 0.261 | 0.281 | 0.280 | 0.036 | 0.147 |
| `strokejepa` | 46 | 0.265 | 0.296 | 0.271 | 0.277 | 0.030 | 0.146 |
| `njepa` | 47 | 0.274 | 0.276 | 0.274 | 0.275 | 0.002 | 0.139 |
| `decjepa` | 48 | 0.267 | 0.271 | 0.285 | 0.274 | 0.018 | 0.136 |
| `cfjepa` | 49 | 0.265 | 0.248 | 0.245 | 0.253 | 0.019 | 0.225 |
| `dpc` | 50 | 0.218 | 0.218 | 0.222 | 0.219 | 0.005 | 0.147 |
| `scjepa` | 51 | 0.128 | 0.130 | 0.133 | 0.130 | 0.005 | 0.118 |

All 870 univariate series:

| version | place | seed 42 | seed 0 | seed 1 | mean of the three seeds | largest difference between seeds | zero epochs, mean of the three seeds |
|---|---|---|---|---|---|---|---|
| `adajepa` | 1 | 0.357 | **0.387** | **0.379** | **0.375** | 0.030 | 0.259 |
| `apjepa` | 2 | **0.373** | 0.381 | 0.369 | 0.375 | 0.012 | **0.359** |
| `lindjepa` | 3 | 0.338 | 0.355 | 0.351 | 0.348 | 0.017 | 0.306 |
| `midjepa` | 4 | 0.335 | 0.359 | 0.346 | 0.347 | 0.024 | 0.296 |
| `svreg` | 5 | 0.330 | 0.349 | 0.350 | 0.343 | 0.020 | 0.338 |
| `lenepa` | 6 | 0.348 | 0.341 | 0.336 | 0.341 | 0.012 | 0.283 |
| `ananke` | 7 | 0.353 | 0.359 | 0.287 | 0.333 | 0.072 | 0.331 |
| `sadl` | 8 | 0.303 | 0.351 | 0.316 | 0.323 | 0.048 | 0.180 |
| `vicreg` | 9 | 0.322 | 0.321 | 0.324 | 0.322 | 0.003 | 0.237 |
| `intact-4od-jepa` | 10 | 0.314 | 0.331 | 0.314 | 0.320 | 0.017 | 0.231 |
| `l2wm` | 11 | 0.310 | 0.323 | 0.315 | 0.316 | 0.014 | 0.346 |
| `straight` | 12 | 0.308 | 0.329 | 0.303 | 0.313 | 0.026 | 0.231 |
| `scorejepa` | 13 | 0.309 | 0.313 | 0.302 | 0.308 | 0.011 | 0.243 |
| `lewm` | 14 | 0.296 | 0.319 | 0.295 | 0.304 | 0.024 | 0.231 |
| `migreg` | 15 | 0.295 | 0.319 | 0.296 | 0.304 | 0.024 | 0.231 |
| `atlas` | 16 | 0.294 | 0.317 | 0.291 | 0.301 | 0.026 | 0.231 |
| `subjepa` | 17 | 0.292 | 0.320 | 0.289 | 0.300 | 0.031 | 0.231 |
| `madjepa` | 18 | 0.296 | 0.303 | 0.296 | 0.298 | 0.008 | 0.241 |
| `motionjepa` | 19 | 0.287 | 0.314 | 0.292 | 0.297 | 0.027 | 0.231 |
| `lambdajepa` | 20 | 0.295 | 0.298 | 0.297 | 0.297 | 0.003 | 0.237 |
| `logcosh` | 21 | 0.288 | 0.313 | 0.290 | 0.297 | 0.025 | 0.231 |
| `rewm` | 22 | 0.287 | 0.308 | 0.287 | 0.294 | 0.021 | 0.231 |
| `strokejepa` | 23 | 0.287 | 0.301 | 0.270 | 0.286 | 0.031 | 0.109 |
| `tdcare` | 24 | 0.274 | 0.303 | 0.279 | 0.285 | 0.029 | 0.231 |
| `glimpse` | 25 | 0.287 | 0.268 | 0.281 | 0.279 | 0.019 | 0.077 |
| `dpc` | 26 | 0.304 | 0.250 | 0.264 | 0.273 | 0.054 | 0.102 |
| `kerjepa` | 27 | 0.267 | 0.268 | 0.269 | 0.268 | 0.001 | 0.237 |
| `lpjepa` | 28 | 0.262 | 0.271 | 0.268 | 0.267 | 0.009 | 0.237 |
| `ststjepa` | 29 | 0.268 | 0.268 | 0.263 | 0.266 | 0.005 | 0.237 |
| `lejepa` (default) | 30 | 0.267 | 0.266 | 0.266 | 0.266 | 0.001 | 0.237 |
| `hepa` | 31 | 0.260 | 0.266 | 0.255 | 0.260 | 0.012 | 0.218 |
| `cfjepa` | 32 | 0.241 | 0.252 | 0.274 | 0.256 | 0.033 | 0.152 |
| `tjepa` | 33 | 0.254 | 0.261 | 0.236 | 0.250 | 0.025 | 0.092 |
| `pireg` | 34 | 0.249 | 0.249 | 0.251 | 0.250 | 0.003 | 0.237 |
| `tsjepa` | 35 | 0.254 | 0.250 | 0.236 | 0.246 | 0.018 | 0.080 |
| `hitsjepa` | 36 | 0.240 | 0.249 | 0.236 | 0.242 | 0.013 | 0.104 |
| `variational` | 37 | 0.249 | 0.243 | 0.231 | 0.241 | 0.018 | 0.078 |
| `harjepa` | 38 | 0.238 | 0.238 | 0.240 | 0.239 | 0.002 | 0.237 |
| `phijepa` | 39 | 0.228 | 0.234 | 0.251 | 0.238 | 0.023 | 0.079 |
| `phasejepa` | 40 | 0.231 | 0.234 | 0.232 | 0.232 | 0.002 | 0.231 |
| `salt` | 41 | 0.233 | 0.224 | 0.225 | 0.228 | 0.009 | 0.071 |
| `gmmjepa` | 42 | 0.220 | 0.231 | 0.228 | 0.227 | 0.011 | 0.089 |
| `cjepa` | 43 | 0.224 | 0.231 | 0.225 | 0.226 | 0.007 | 0.089 |
| `ijepa` | 44 | 0.222 | 0.229 | 0.224 | 0.225 | 0.007 | 0.089 |
| `sjepa` | 45 | 0.219 | 0.229 | 0.220 | 0.223 | 0.009 | 0.092 |
| `decjepa` | 46 | 0.212 | 0.223 | 0.224 | 0.219 | 0.012 | 0.104 |
| `vjepa` | 47 | 0.212 | 0.216 | 0.215 | 0.215 | 0.004 | 0.089 |
| `vjepa21` | 48 | 0.208 | 0.214 | 0.218 | 0.213 | 0.010 | 0.092 |
| `njepa` | 49 | 0.206 | 0.210 | 0.207 | 0.208 | 0.004 | 0.089 |
| `rejepa` | 50 | 0.168 | 0.168 | 0.196 | 0.177 | 0.028 | 0.092 |
| `scjepa` | 51 | 0.140 | 0.111 | 0.277 | 0.176 | 0.166 | 0.112 |

* **By the mean of three seeds the default version is 26th of 51 on the multivariate set (0.352) and 30th
  on the univariate set (0.266).**
* **The first rows are those of seed 42, with one change.** `straight`, `hepa` and `lindjepa` lead the
  multivariate table with every seed. On the univariate set `adajepa` and `apjepa` are level in the mean of
  the three (0.375, 0.0001 apart): `apjepa` is first with seed 42 and `adajepa` with the two other seeds.
  What Sections 4.3.9, 4.3.10 and 4.3.12 say of these leads holds for the means as well: that of `straight`
  is the GHL series, that of `adajepa` is YAHOO, that of `apjepa` is YAHOO and WSD, and the univariate leads
  of `lindjepa`, `midjepa`, `svreg` and `lenepa` are not robust to sources.
* **`ananke` is third on the univariate set with seed 42 and seventh by the mean of the three seeds**
  (0.333): it has 0.353 and 0.359 with the seeds 42 and 0, and 0.287 with seed 1 (Section 4.3.15).
* **The seed moves a mean little on the multivariate set and more on the univariate one**, as in Section
  4.3.9: the column of the largest difference shows it version by version.

#### 4.3.12 Four versions of late December 2026

Four versions were added from papers that appeared on arXiv between 14 and 22 December 2026 (`REPORT.md`
Section 4.17). The library has them from version 0.12.0.

* **`rewm`** is `lewm` whose predictor also learns the opposite task, the previous patch from the patches
  after it (ReWorldModel, without its actions and its planner).
* **`migreg`** is `lewm` with SIGReg replaced by MIGReg, a Gaussian test in subspaces that do not overlap,
  along bases that are turned at random at every step.
* **`apjepa`** has a per-patch encoder and no predictor network: every coordinate of the embedding of a
  patch is predicted from the same coordinate of the patch before it, with a coefficient in closed form
  (AP-JEPA with PairSIGReg).
* **`phasejepa`** is the one recipe of the four that was made for time series: one encoder for all channels
  gives complex latents, and the predictor is a rotation by learned frequencies (PhaseJEPA, without its
  second loss). Its paper has an anomaly score of its own, and `variant_params={'pred_score': 'paper'}`
  reads the `pred` score that way; that reading has a row of its own below.

None is the model of its paper, and nothing here is a result about those papers. More had been seen
before the plan than for the versions before: scores on series of the synthetic generator were printed
while the four were written, and the losses of `apjepa` and `phasejepa` were changed after diagnostics on
such series (Section 2.3). The synthetic group is not a clean test for these four.

The tests were committed before the runs: on each of the five TSB-AD lists every reading against the
default, against its zero-epoch control and against `lewm`, `migreg` also against `subjepa`, and the
paper's score of `phasejepa` against its default score, with a Holm correction inside each family
(Section 3.4); the same on the small benchmarks. Default score `pred`, class defaults, five seeds on the
small benchmarks. On TSB-AD all readings also have the seeds 0 and 1.

Mean of `pred` with seed 42, trained / zero-epoch control: VUS-PR on all 200 multivariate and all 870
univariate series of TSB-AD, point-wise ROC-AUC on the small benchmarks; the highest trained value of a
column is bold. The last three columns give the tests after correction; TSB-AD has five lists. `rewm` and
`migreg` have the zero-epoch control of `lewm`.

| version | TSB-AD-M (200) | TSB-AD-U (870) | synthetic | SKAB | NAB | TSB-AD lists ahead of / behind the default | TSB-AD lists ahead of / behind `lewm` | SKAB against the default |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 / 0.347 | 0.267 / 0.235 | **0.941** / 0.798 | 0.825 / 0.831 | 0.628 / 0.671 |  |  |  |
| `lewm` | **0.392** / 0.371 | 0.296 / 0.219 | 0.933 / 0.799 | 0.726 / 0.810 | 0.622 / 0.661 |  |  |  |
| `rewm` | 0.385 / 0.371 | 0.287 / 0.219 | 0.928 / 0.799 | 0.762 / 0.810 | 0.605 / 0.661 | 1 / 0 | 0 / 3 | not separated |
| `migreg` | **0.392** / 0.371 | 0.295 / 0.219 | 0.937 / 0.799 | 0.743 / 0.810 | 0.625 / 0.661 | 2 / 0 | 0 / 0 | not separated |
| `apjepa` | 0.371 / 0.367 | **0.373** / 0.348 | 0.922 / 0.890 | 0.867 / 0.789 | 0.589 / 0.607 | 2 / 0 | 1 / 1 | not separated |
| `phasejepa` | 0.382 / 0.381 | 0.231 / 0.226 | 0.845 / 0.804 | 0.845 / 0.841 | 0.621 / 0.686 | 0 / 1 | 0 / 2 | not separated |
| `phasejepa`, paper's score | 0.385 / 0.374 | 0.236 / 0.234 | 0.816 / 0.806 | **0.880** / 0.847 | **0.676** / 0.679 | 1 / 1 | 0 / 1 | ahead |

The same readings against the default with the seeds 0 and 1, on the two pooled sets (planned tests; a
series counts with its mean over the two seeds; "robust to sources" as in Section 4.3.9):

| version | multivariate (200): version / default | difference | reading | robust to sources | univariate (870): version / default | difference | reading | robust to sources |
|---|---|---|---|---|---|---|---|---|
| `rewm` | 0.384 / 0.352 | +0.031 | ahead | yes | 0.297 / 0.266 | +0.031 | ahead | no |
| `migreg` | 0.391 / 0.352 | +0.038 | ahead | yes | 0.308 / 0.266 | +0.042 | ahead | no |
| `apjepa` | 0.371 / 0.352 | +0.019 | ahead | yes | 0.375 / 0.266 | +0.109 | ahead | no |
| `phasejepa` | 0.383 / 0.352 | +0.030 | ahead | no | 0.233 / 0.266 | -0.033 | behind | no |
| `phasejepa`, paper's score | 0.386 / 0.352 | +0.033 | ahead | no | 0.237 / 0.266 | -0.029 | behind | no |

* **None of the four is a reason to leave the default.** `rewm` and `migreg` have the lead of `lewm` and
  add nothing to it; the univariate lead of `apjepa` is two source datasets and mostly there without
  training; `phasejepa` is behind the default on the univariate series.
* **`migreg` cannot be told from `lewm`.** No list and no pooled set separates the two, with any seed; the
  pooled means differ by 0.001 at most. Against `subjepa`, the version with random subspaces that MIGReg
  sets out to improve, it is ahead by 0.003 on the univariate set with every seed (not robust to sources)
  and by 0.009 on the multivariate set with the two further seeds (robust).
* **The backward task of `rewm` costs a little.** It is behind `lewm` by 0.007 on the multivariate and 0.009
  on the univariate set with seed 42, and by 0.006 and 0.010 with the two further seeds; all four are
  robust to sources.
* **`apjepa` leads the univariate table with seed 42 through YAHOO and WSD, and mostly without training.**
  It has 0.373 against 0.267 for the default. The 259 YAHOO series rise from 0.215 to 0.461 and the 111 WSD
  series from 0.265 to 0.549; on the other 500 series the difference is −0.005 with seed 42 and +0.002
  with the two further seeds (not planned tests). The run with zero epochs, a random encoder whose
  coefficients are fitted in closed form, already has 0.348: training adds 0.025, and 0.011 with the two
  further seeds. The version loses on the univariate OPPORTUNITY series (0.477 against 0.804) and on
  Exathlon (0.835 against 0.923). On the multivariate set it is ahead of the default (0.371 against 0.352,
  robust to sources) and behind `lewm`.
* **`phasejepa` scores like its own untrained network.** No list and no pooled set separates the trained
  run from the run with zero epochs, with any seed (0.382 against 0.381 and 0.231 against 0.226 with seed
  42). It is behind `lewm` on the univariate set by 0.065 and 0.074 (robust to sources). The score of its
  paper changes little: it is not separated from the default score of the version on any list.
* **SKAB is the one place where the four lead.** `phasejepa` with the score of its paper is ahead of the
  default there (0.880 against 0.825, on all 16 files); `apjepa` (0.867) and `phasejepa` (0.845) are not
  separated from it after the correction. These are the three highest SKAB means of the `pred` score of
  the 47 versions of that day (no test). On the synthetic series the same three are behind the default (0.922, 0.845 and
  0.816 against 0.941), and on NAB nothing is separated.
* **28 of the 34 readings on the pooled sets repeat with the two further seeds**, and none is reversed.
* **None of them changes the conclusions of this report.** The highest pooled means of the four (0.392
  and 0.373) are below PyOD's windowed `KNN` (0.452 and 0.404), below `score='window'` of the default
  version (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a
  network (0.508). The default version and score stay as they are.

<details>
<summary>Mean VUS-PR of <code>pred</code> on each of the five lists with seed 42, trained / zero-epoch
control, and the place among the 47 trained versions</summary>

| version | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) |
|---|---|---|---|---|---|
| `lejepa` (default) | 0.351 / 0.347, 24th | 0.363 / 0.353, 31st | 0.378 / 0.346, 20th | 0.337 / 0.304, 25th | 0.177 / 0.146, 27th |
| `lewm` | 0.386 / 0.369, 8th | 0.441 / 0.391, 7th | 0.394 / 0.309, 9th | 0.398 / 0.304, 7th | 0.213 / 0.143, 16th |
| `rewm` | 0.380 / 0.369, 13th | 0.430 / 0.391, 12th | 0.383 / 0.309, 17th | 0.392 / 0.304, 11th | 0.205 / 0.143, 19th |
| `migreg` | 0.386 / 0.369, 9th | 0.442 / 0.391, 6th | 0.394 / 0.309, 10th | 0.398 / 0.304, 8th | 0.211 / 0.143, 17th |
| `apjepa` | 0.370 / 0.367, 17th | 0.382 / 0.368, 22nd | 0.413 / 0.383, 3rd | 0.413 / 0.377, 1st | 0.340 / 0.320, 2nd |
| `phasejepa` | 0.376 / 0.377, 16th | 0.444 / 0.410, 4th | 0.360 / 0.361, 27th | 0.314 / 0.310, 35th | 0.127 / 0.118, 45th |
| `phasejepa`, paper's score | 0.380 / 0.371 | 0.431 / 0.397 | 0.372 / 0.357 | 0.314 / 0.322 | 0.127 / 0.133 |
| first of the 47 | `straight` 0.427 | `hepa` 0.481 | `hepa` 0.418 | `apjepa` 0.413 | `lenepa` 0.342 |

</details>

All tests, the other two scores, the means per source dataset and the costs are in
`results/tsb_late_report.md` and in Section 7.25 of `REPORT.md`.

#### 4.3.13 Two real datasets outside TSB-AD: ASD and HAI

Every benchmark above is a generator, SKAB, NAB or TSB-AD. The default version, `lewm` and the four
versions of Section 4.3.12 were also run on two real, multivariate datasets that TSB-AD does not hold, both
public without a request form:

* **ASD**, the Application Server Dataset of InterFusion (KDD 2021): 12 servers of an internet company, 19
  metrics each, one value per five minutes for 45 days. A server is one series; its first 30 days are the
  training prefix.
* **HAI**, a testbed of industrial control (a boiler, a turbine and a water-treatment process), recorded once
  a second in normal operation and under attacks on its controllers: version 21.03 with 79 channels and five
  test recordings, version 22.04 with 86 channels and four. A test recording is one series; its training
  prefix is the last 100,000 rows of the last training recording of its version, a choice of ours that was
  not varied.

That is 21 series with 0.4 to 3.4 % of their timestamps anomalous. `benchmarks/prepare_real_sets.py` writes
them in the file format of TSB-AD, so the protocol and the measures are those of this section: class
defaults, fit on the training prefix, score the whole series, VUS-PR. Three seeds; the value of a series is
its mean over them.

**Two readings.** The detector divides every channel by its standard deviation in the training prefix plus
1e-8, so a channel that is constant there and has another value later is multiplied by 1e8 (Section 4.4).
Both datasets have such channels, and in HAI 22.04 some of them have another value in every row of the
test recordings. The plan (`results/real_plan.md`, committed before any detector was run on these data)
therefore fixed two readings of every run, "shipped", the detector as it is, and "unit", in which such a
channel is divided by 1, and for each the same 17 tests on the 21 series (Section 3.4). The comparison of
the versions rests on "unit".

Mean VUS-PR of `pred` in the reading "unit", trained / zero-epoch control, mean of three seeds. The rows
below the versions have one seed and no control; they scale a constant channel by 1 as well.

| version | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|
| `lejepa` (default) | 0.103 / 0.056 | 0.220 / 0.192 | 0.052 / 0.058 | 0.121 / 0.089 |
| `lewm` | 0.118 / 0.055 | 0.123 / 0.193 | 0.059 / 0.058 | 0.108 / 0.088 |
| `rewm` | 0.104 / 0.055 | 0.104 / 0.193 | 0.054 / 0.058 | 0.094 / 0.088 |
| `migreg` | 0.128 / 0.055 | 0.088 / 0.193 | 0.050 / 0.058 | 0.103 / 0.088 |
| `apjepa` | 0.093 / 0.088 | 0.410 / 0.404 | 0.097 / 0.093 | 0.169 / 0.164 |
| `phasejepa` | 0.045 / 0.052 | 0.508 / 0.225 | 0.126 / 0.055 | 0.171 / 0.094 |
| `phasejepa`, paper's score | 0.050 / 0.059 | 0.323 / 0.224 | 0.080 / 0.055 | 0.121 / 0.098 |
| default version, score `window` | 0.219 | 0.247 | 0.082 | 0.199 |
| default version, score `multiscale` | 0.195 | 0.267 | 0.082 | 0.191 |
| no network: Gaussian on raw patches | 0.299 | 0.272 | 0.124 | 0.259 |
| no network: Gaussian on raw windows of 100 timestamps | 0.232 | 0.592 | 0.338 | 0.338 |
| PyOD `TimeSeriesOD` with `KNN` | 0.150 | 0.244 | 0.075 | 0.158 |
| PyOD `TimeSeriesOD` with `AutoEncoder` | 0.183 | 0.230 | 0.044 | 0.168 |
| PyOD `TimeSeriesOD` with `IForest` | 0.118 | 0.072 | 0.070 | 0.098 |

The detector as it is against the reading "unit": mean VUS-PR of trained `pred`, shipped / unit.

| version | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|
| `lejepa` (default) | 0.183 / 0.103 | 0.224 / 0.220 | 0.064 / 0.052 | 0.170 / 0.121 |
| `lewm` | 0.222 / 0.118 | 0.128 / 0.123 | 0.055 / 0.059 | 0.168 / 0.108 |
| `rewm` | 0.211 / 0.104 | 0.109 / 0.104 | 0.072 / 0.054 | 0.160 / 0.094 |
| `migreg` | 0.234 / 0.128 | 0.093 / 0.088 | 0.070 / 0.050 | 0.169 / 0.103 |
| `apjepa` | 0.206 / 0.093 | 0.416 / 0.410 | 0.088 / 0.097 | 0.234 / 0.169 |
| `phasejepa` | 0.145 / 0.045 | 0.515 / 0.508 | 0.044 / 0.126 | 0.214 / 0.171 |
| `phasejepa`, paper's score | 0.150 / 0.050 | 0.328 / 0.323 | 0.044 / 0.080 | 0.172 / 0.121 |

* **On the 21 series no version is separated from the default version.** One of the 17 tests is
  significant: `rewm` is behind `lewm` (on 18 of the 21 series), as on TSB-AD.
* **The two datasets put the versions in opposite orders** (no tests). On HAI `phasejepa` and `apjepa` are
  above the default version on all nine recordings, and the versions with the network of `lewm` are below
  it. On ASD those lead, and `phasejepa` is below the default version on 10 of the 12 servers.
* **`phasejepa` learns on HAI**: 0.508 against 0.225 with zero epochs on HAI 21.03 and 0.126 against 0.055
  on HAI 22.04. On ASD and on TSB-AD training made no difference for it. `apjepa` is ahead on HAI without
  training, as on TSB-AD, and for `lewm`, `rewm` and `migreg` training lowers the score on all five
  recordings of HAI 21.03.
* **A Gaussian without a network is above every version** on each of the three datasets (0.338 over the 21
  series against 0.171 for the best version). PyOD's windowed `KNN` and `AutoEncoder` are above the
  default version and level with `apjepa` and `phasejepa`; on HAI those two versions are far above both.
* **Neither reading of the constant channels is the right one.** On ASD the detector as it is has higher
  means for every version: on eight of the twelve servers a channel that is constant in the training part
  moves in the test part, on seven of them only in rows that are labelled anomalous, and the factor 1e8
  makes that the whole score. On HAI 22.04, where the plant is in another setting for a whole recording, the same
  factor leaves scores that say little. The two readings agree on 16 of the 17 tests; in the detector as it
  is `apjepa` is ahead of the default version on the 21 series.
* **What this rests on.** 21 series from two sources, 12 of them from one, so the tests are mostly tests on
  ASD; the statements per dataset are not planned tests; the references have one seed.

All tests, the other scores and measures, every series and the costs are in `results/real_report.md` and in
Section 7.26 of `REPORT.md`.

#### 4.3.14 Three rules for a channel that is constant in the training data

The detector divides every channel by its standard deviation in the training data plus 1e-8, as the deep
detectors of PyOD do. A channel that has one value in all of the training data and another value later is
therefore multiplied by 1e8 (Section 4.4), which helps on some real datasets and spoils the scores on
others (Section 4.3.13). The code of this branch has a setting for such channels, with the rule of before
as the default:

| `constant_channels` | a channel that is constant in the training data is |
|---|---|
| `'amplify'` (default) | divided by its standard deviation plus 1e-8: a later change is multiplied by 1e8 |
| `'unit'` | divided by 1, as `sklearn.preprocessing.StandardScaler` does |
| `'alarm'` | divided by 1, and every scoring window that holds a row in which such a channel has another value than in training is raised by the spread of the scores of the training data; a timestamp gets the share of the windows over it that were raised |

The plan (`results/const_plan.md`, committed before any detector was run with the setting) tests the
alarm against the other two on the series of the study on which the three can differ: the 71
multivariate series of TSB-AD with such a channel that moves (63 of the evaluation list, 8 of the tuning
list) and the 21 series of ASD and HAI, of which 17 have one. Four versions, three seeds, 16 tests with one
Holm correction. A
run fits one network and scores it with the three rules, so the rules are compared on the same weights.

**This is not a test on new data.** The form of the alarm was chosen in an exploratory check on stored
scores of these series; only the eight series of the tuning list had no part in it.

Mean VUS-PR of `pred`, amplify / unit / alarm, mean of three seeds:

| version | TSB-AD, 71 series | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) |
|---|---|---|---|---|
| `lejepa` (default) | 0.334 / 0.305 / 0.382 | 0.183 / 0.103 / 0.216 | 0.224 / 0.220 / 0.235 | 0.064 / 0.052 / 0.052 |
| `lewm` | 0.372 / 0.321 / 0.381 | 0.222 / 0.118 / 0.222 | 0.128 / 0.123 / 0.125 | 0.055 / 0.059 / 0.059 |
| `apjepa` | 0.361 / 0.321 / 0.398 | 0.206 / 0.093 / 0.212 | 0.416 / 0.410 / 0.509 | 0.088 / 0.097 / 0.101 |
| `phasejepa` | 0.386 / 0.322 / 0.391 | 0.145 / 0.045 / 0.122 | 0.515 / 0.508 / 0.585 | 0.044 / 0.126 / 0.132 |

* **The alarm is ahead of dividing by 1 in all eight tests**, on TSB-AD and on ASD and HAI, for every
  version (Holm p at most 0.007).
* **Against the rule of before it is ahead for two versions on TSB-AD and behind in no test.** The default
  version has 0.382 against 0.334 on the 71 series (better on 43, worse on 23) and `apjepa` 0.398 against
  0.361; `lewm` and `phasejepa` are not separated there, and no version is separated on ASD and HAI.
* **On TSB-AD that lead is one source dataset, SMAP** (0.374 against 0.224 for the default version on its
  21 series). Without SMAP the alarm and the rule of before are level, and on MSL the rule of before is
  better for all four versions (0.398 against 0.342 for the default version).
* **Where such a channel has another value for good, the alarm leaves the score to the network**: on HAI
  22.04 it orders the rows after the prefix as dividing by 1 does, so `phasejepa` has 0.132 where the rule
  of before leaves 0.044.
* **The plan fixed, before the runs, when the alarm would be recommended as the default, and with `pred`
  its four conditions hold.** The default is unchanged all the same. The series are those the alarm was
  designed on, except eight, and a change would move the `pred` score of every version on 71 of the 200
  multivariate series of TSB-AD, so the tables of Sections 4.3.11 and 4.3.13 would have to be run again.

**The same test with the score `multiscale`.** On the day of this test the default score of `TSJEPAOD` in
the library's main branch became `multiscale` (Section 4.3.3); the code of this branch still scores with
`pred` by default. The library adds the same alarm to every score, so an addendum to the plan, committed
before these runs, repeats the 48 runs and the 16 tests with `multiscale`. Nothing about the alarm was
chosen on that score. Mean VUS-PR of `multiscale`, amplify / unit / alarm, mean of three seeds:

| version | TSB-AD, 71 series | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) |
|---|---|---|---|---|
| `lejepa` (default) | 0.412 / 0.375 / 0.406 | 0.207 / 0.192 / 0.252 | 0.237 / 0.236 / 0.236 | 0.080 / 0.080 / 0.080 |
| `lewm` | 0.408 / 0.356 / 0.404 | 0.223 / 0.172 / 0.241 | 0.174 / 0.172 / 0.172 | 0.094 / 0.103 / 0.103 |
| `apjepa` | 0.406 / 0.353 / 0.403 | 0.228 / 0.189 / 0.244 | 0.324 / 0.325 / 0.325 | 0.083 / 0.095 / 0.095 |
| `phasejepa` | 0.423 / 0.357 / 0.411 | 0.238 / 0.213 / 0.248 | 0.528 / 0.529 / 0.530 | 0.141 / 0.096 / 0.096 |

* **With `multiscale` the alarm is not separated from the rule of before in any of the eight tests**, and
  on TSB-AD its mean is slightly lower for all four versions. It is behind in no test.
* **Against dividing by 1 it is ahead for `lewm` and `apjepa` on TSB-AD and not separated in the other six
  tests.** On ASD and HAI it is below dividing by 1 on four to six of the 17 series with such a channel.
* **The lead on SMAP is gone because the rule of before is as high there with `multiscale`** (0.483, against
  0.475 with the alarm). On MSL the rule of before is far ahead of both others, on SMD and OPPORTUNITY it
  is behind both.
* **On HAI 22.04 the rule of before does not spoil `multiscale`** as it spoils `pred`.
* **Two of the four conditions of the plan fail with `multiscale`.** So the alarm is the better rule with
  `pred` on these series and not with `multiscale`, and the default rule stays `'amplify'`.
* **What this rests on.** Four of the 51 versions, two of the five scores, one size of the alarm, and
  multivariate series only.

All tests, the means by source dataset, every series of ASD and HAI and the other measures are in
`results/const_report.md` and in Section 7.27 of `REPORT.md`.

#### 4.3.15 Four versions of the end of December 2026

Four versions were added from three papers that appeared on arXiv between 21 and 30 December 2026 and one
of September 2026 (`REPORT.md` Section 4.18). The library has them from version 0.14.0.

* **`pireg`** is the default version with its test for a Gaussian moved from the embeddings to the
  predictions (predictive isotropy).
* **`atlas`** is `lewm` with SIGReg replaced by WEMReg, a Wasserstein distance between projections of the
  embeddings and a Gaussian, plus a term that keeps the pairwise distances of an earlier layer of the
  encoder (ATLAS, without its actions). It was run a second time without that relational term
  (`variant_params={'relational_weight': 0}`); that reading has a row of its own below.
* **`l2wm`** has a predictor without a Transformer: the next embedding is the present one plus an update of
  low rank, and the network is trained on rollouts of up to five steps (L2WM, without its actions).
* **`ananke`** embeds a patch as a set of points on hyperboloids, and a causal Transformer gives every point
  a rotation and a boost that move it in closed form (Ananke-WM, without its actions).

None is the model of its paper, and nothing here is a result about those papers: there are no actions and
no planner, and all four papers test on images. More had been seen before the plan than a check that the
code runs: scores on series of the synthetic generator were printed while the four were written, and one
constant each of `l2wm` and `pireg` was changed after diagnostics on such series (Section 2.3). The
synthetic group is not a clean test for these four.

The tests were committed before the runs: on each of the five TSB-AD lists every reading against the
default and against its zero-epoch control, both readings of `atlas`, `l2wm` and `ananke` also against
`lewm`, and `atlas` against its reading without the relational term, with a Holm correction inside each
family (Section 3.4); the same on the small benchmarks. Default score `pred`, class defaults, five seeds
on the small benchmarks. On TSB-AD all readings also have the seeds 0 and 1.

Mean of `pred` with seed 42, trained / zero-epoch control: VUS-PR on all 200 multivariate and all 870
univariate series of TSB-AD, point-wise ROC-AUC on the small benchmarks; the highest trained value of a
column is bold. The last three columns give the tests after correction; TSB-AD has five lists, and `pireg`
was not tested against `lewm`. `pireg` has the zero-epoch control of the default version, and both
readings of `atlas` that of `lewm`.

| version | TSB-AD-M (200) | TSB-AD-U (870) | synthetic | SKAB | NAB | TSB-AD lists ahead of / behind the default | TSB-AD lists ahead of / behind `lewm` | SKAB against the default |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 / 0.347 | 0.267 / 0.235 | **0.941** / 0.798 | 0.825 / 0.831 | 0.628 / 0.671 |  |  |  |
| `lewm` | 0.392 / 0.371 | 0.296 / 0.219 | 0.933 / 0.799 | 0.726 / 0.810 | 0.622 / 0.661 |  |  |  |
| `pireg` | 0.351 / 0.347 | 0.249 / 0.235 | 0.873 / 0.798 | **0.846** / 0.831 | **0.710** / 0.671 | 0 / 1 |  | ahead |
| `atlas` | **0.393** / 0.371 | 0.294 / 0.219 | 0.939 / 0.799 | 0.767 / 0.810 | 0.594 / 0.661 | 4 / 0 | 0 / 0 | not separated |
| `atlas` without its relational term | **0.393** / 0.371 | 0.294 / 0.219 | 0.939 / 0.799 | 0.766 / 0.810 | 0.594 / 0.661 | 4 / 0 | 0 / 0 | not separated |
| `l2wm` | 0.388 / 0.388 | 0.310 / 0.328 | 0.849 / 0.795 | 0.765 / 0.490 | 0.593 / 0.577 | 2 / 0 | 0 / 0 | behind |
| `ananke` | 0.316 / 0.343 | **0.353** / 0.332 | 0.934 / 0.872 | 0.607 / 0.591 | 0.602 / 0.556 | 1 / 0 | 1 / 1 | behind |

The same readings against the default with the seeds 0 and 1, on the two pooled sets (planned tests; a
series counts with its mean over the two seeds; "robust to sources" as in Section 4.3.9):

| version | multivariate (200): version / default | difference | reading | robust to sources | univariate (870): version / default | difference | reading | robust to sources |
|---|---|---|---|---|---|---|---|---|
| `pireg` | 0.353 / 0.352 | +0.000 | ahead | no | 0.250 / 0.266 | -0.016 | behind | yes |
| `atlas` | 0.391 / 0.352 | +0.039 | ahead | yes | 0.304 / 0.266 | +0.038 | ahead | no |
| `atlas` without its relational term | 0.392 / 0.352 | +0.040 | ahead | yes | 0.304 / 0.266 | +0.038 | ahead | no |
| `l2wm` | 0.389 / 0.352 | +0.036 | ahead | no | 0.319 / 0.266 | +0.053 | ahead | no |
| `ananke` | 0.327 / 0.352 | -0.025 | not separated | no | 0.323 / 0.266 | +0.057 | ahead | no |

* **None of the four is a reason to leave the default.** `atlas` has the lead of `lewm` and adds nothing to
  it; `pireg` is behind the default on the univariate series; the univariate leads of `l2wm` and `ananke`
  rest on YAHOO, for `ananke` on WSD as well, and do not hold when the source datasets are resampled.
* **`atlas` cannot be told from `lewm`, with or without its relational term.** No list and no pooled set
  separates either reading from `lewm`, with any seed; the pooled means differ by 0.003 at most. For this
  detector WEMReg is SIGReg, as MIGReg was (Section 4.3.12). The two readings of `atlas` differ by 0.001 at
  most on every list and set, and nothing between them repeats with the two further seeds.
* **`pireg` is behind the default on the univariate series and level with it on the multivariate ones.** It
  has 0.249 against 0.267 with seed 42 and 0.250 against 0.266 with the two further seeds, both robust to
  sources; of the three univariate lists the 472 further series show it. On the multivariate set the two
  have 0.351 and 0.352 with seed 42, not separated; with the two further seeds the test is significant at
  a mean difference below 0.001, because more series are higher than lower (126 of the 197 that differ),
  and it is not robust to sources. Training still helps `pireg` on the univariate series, by 0.014 and
  0.012; the default gains 0.032 and 0.028 from the same start.
* **`l2wm` is ahead of the default on both sets, not robustly, and its training does not help on TSB-AD.**
  It has 0.388 against 0.352 and 0.310 against 0.267 with seed 42. The 25 GHL series (0.132 against 0.015)
  and the 259 YAHOO series (0.337 against 0.215) carry most of it: without them the differences are +0.024
  and +0.009 (not planned tests). On the univariate set the trained network is behind its own run with zero
  epochs (0.310 against 0.328, and 0.319 against 0.354 with the two further seeds); on the multivariate set
  the two means are within 0.001. The untrained predictor returns the present state, so its score is the change of the
  embedding of a random encoder over one to five patches. With three seeds that score has 0.346 on the
  univariate set, which would be the fifth place among the trained versions (no test). It was known before
  the benchmark that the predictor learns slowly (Section 2.3); a longer budget was not run.
* **`ananke` is third on the univariate set with seed 42, through YAHOO and WSD, and mostly without
  training.** It has 0.353 against 0.267 for the default. The 259 YAHOO series rise from 0.215 to 0.415 and
  the 111 WSD series from 0.265 to 0.510; on the other 500 series the difference is −0.008 with seed 42 and
  +0.000 with the two further seeds (not planned tests). The run with zero epochs, in which every point
  stays where it is, already has 0.332. The mean changes with the seed: 0.353, 0.359 and 0.287, so the
  version is seventh by the mean of the three. On the multivariate set it is behind `lewm` (0.316 against
  0.392) and not separated from the default; the 27 Exathlon series fall from 0.898 to 0.544. It takes 2.2
  times as long to fit as the default.
* **SKAB is the one place where one of the four is ahead of the default.** `pireg` has 0.846 against 0.825
  there, higher on 14 of the 16 files; that is the second highest SKAB mean of the `pred` score of all
  versions, after `apjepa`, and its NAB mean is the highest (0.710, on seven series, not separated).
  `l2wm` (0.765) and `ananke` (0.607) are behind the default on SKAB, and `l2wm` on the synthetic series as
  well (0.849 against 0.941). Both readings of `atlas` are ahead of `lewm` on SKAB and on the synthetic
  series, and not separated from the default.
* **23 of the 30 readings on the pooled sets repeat with the two further seeds**, and none is reversed.
* **None of them changes the conclusions of this report.** The highest pooled means of the four (0.393
  and 0.353) are below PyOD's windowed `KNN` (0.452 and 0.404), below `score='window'` of the default
  version (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a
  network (0.508). The default version and score stay as they are.

<details>
<summary>Mean VUS-PR of <code>pred</code> on each of the five lists with seed 42, trained / zero-epoch
control, and the place among the 51 trained versions</summary>

| version | M-Eva (180) | M-Tuning (20) | U-Eva (350) | U-Tuning (48) | U-Rest (472) |
|---|---|---|---|---|---|
| `lejepa` (default) | 0.351 / 0.347, 27th | 0.363 / 0.353, 34th | 0.378 / 0.346, 23rd | 0.337 / 0.304, 28th | 0.177 / 0.146, 30th |
| `lewm` | 0.386 / 0.369, 9th | 0.441 / 0.391, 8th | 0.394 / 0.309, 10th | 0.398 / 0.304, 8th | 0.213 / 0.143, 18th |
| `pireg` | 0.351 / 0.347, 26th | 0.354 / 0.353, 39th | 0.364 / 0.346, 29th | 0.323 / 0.304, 34th | 0.157 / 0.146, 35th |
| `atlas` | 0.388 / 0.369, 7th | 0.441 / 0.391, 9th | 0.396 / 0.309, 9th | 0.402 / 0.304, 4th | 0.207 / 0.143, 21st |
| `atlas` without its relational term | 0.388 / 0.369 | 0.440 / 0.391 | 0.395 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 |
| `l2wm` | 0.382 / 0.384, 14th | 0.443 / 0.427, 6th | 0.383 / 0.359, 19th | 0.353 / 0.359, 22nd | 0.250 / 0.302, 10th |
| `ananke` | 0.310 / 0.341, 33rd | 0.375 / 0.361, 27th | 0.382 / 0.364, 21st | 0.374 / 0.360, 16th | 0.330 / 0.305, 4th |
| first of the 51 | `straight` 0.427 | `hepa` 0.481 | `hepa` 0.418 | `apjepa` 0.413 | `lenepa` 0.342 |

</details>

All tests, the other two scores, the means per source dataset and the costs are in
`results/tsb_enddec_report.md` and in Section 7.28 of `REPORT.md`.

### 4.4 Why: six analyses

#### The unit that is scored (exploratory)

Why does the default lose to PyOD's windowed `KNN` on ECG and UCR series? No plan was fixed for this
analysis and nothing in it is a test; it ran on a stratified sample of 326 series.

| mean VUS-PR | ECG, multivariate (49) | ECG, univariate (37) | UCR (60 sampled) | YAHOO (60 sampled) |
|---|---|---|---|---|
| `TSJEPAOD()`, `embed`: one token of 10 timestamps | 0.165 | 0.150 | 0.101 | 0.651 |
| the same network, whole windows of 100, Gaussian | 0.508 | 0.579 | 0.489 | 0.315 |
| the same network, whole windows, nearest neighbour | 0.553 | 0.629 | 0.505 | 0.198 |
| `TSJEPAOD(patch_len=50)`, `embed` | 0.398 | 0.421 | 0.373 | 0.430 |
| no network, raw windows of 100, Gaussian | 0.444 | 0.295 | 0.322 | 0.536 |
| PyOD `TimeSeriesOD` + `KNN` | 0.497 | 0.554 | 0.498 | 0.176 |

* The cause is the unit that is scored, not the network or its training. `pred`, `embed` and `combined`
  score one patch of 10 timestamps at a time, and a heartbeat is a hundred timestamps or more. Without
  any network a Gaussian on patches of 10 timestamps has 0.154 on the multivariate ECG recordings and
  0.444 on windows of 100.
* Scoring whole windows of the same embeddings puts the detector above PyOD's `KNN` on the ECG recordings
  and level with it on the sampled UCR series. `patch_len=50` recovers much of it.
* The price is paid on point anomalies (YAHOO), where the short unit is the one that works. The period of
  a series says which unit fits it.
* This analysis is where the scores `window` and `multiscale` come from. Section 4.3.3 is their test with
  a plan, on all series.

#### Normalised targets fail under a regime shift

On SKAB the test recordings are in another operating regime than the training recording, and the versions
that normalise their prediction targets or their encoder output fail there: of the 22 versions that hide
patches, the seven with targets that are not normalised have 0.825 to 0.833 and fourteen of the fifteen
others 0.42 to 0.73 (the fifteenth, `madjepa`, has 0.840 with a score of three parts). `ststjepa` and `harjepa` have an EMA target that is not normalised, and they keep SKAB (0.829 and
0.833), so it is the normalisation, not the EMA teacher, that fails.

#### `straight` and `hepa` lead through particular datasets

`straight` has the highest multivariate mean. Its lead over `lewm`, whose network it has, is the 25 GHL
series: 0.348 there against 0.216 for `strokejepa` and 0.045 or less for every other version, and 0.441
against 0.446 without them. `adajepa`, which has the weights of `straight` and keeps learning while it
scores, has 0.016 there (Section 4.3.10).
On a GHL series its embeddings have collapsed to an effective rank of 1.7 of 64 (stop-gradient is its only
protection), which is what makes it insensitive to the drift after the training prefix there. It is the
weakest of that network's versions on SKAB (0.632). `hepa` gains on the ECG sets and SMAP and loses on
YAHOO, WSD, IOPS, Stock and TAO. Neither is a general recommendation.

#### `scjepa` normalises every window

The recipe normalises every half-window by its own mean and scale, so a change of level never reaches the
network. It loses most on Exathlon, OPPORTUNITY, NEK, SMD, SMAP and MSL and is level or ahead on sets
with shape anomalies (MGAB, UCR, WSD). With the normalisation switched off
(`variant_params={'instance_norm': False}`, an ablation, not the paper's method) SKAB rises from 0.482 to
0.782, and `pred` on TSB-AD rises to 0.259, 0.306, 0.352 and 0.301 on the first four lists, still 0.03 to
0.09 below the default, and falls to 0.121 on the fifth. The paper uses the model with a classifier
trained on labels, to predict anomalies in the next window. Nothing here tests that.

#### A scaling accident in the multivariate mean

A channel that is constant in the training prefix is multiplied by 1e8 when it moves later. That accounts
for 0.011 of the default's mean on the multivariate evaluation list: with such channels at unit scale the
mean is 0.340, still above the highest published mean. On two real datasets outside TSB-AD the same rule
raises the scores on one and spoils them on the other (Section 4.3.13). Section 4.3.14 tests a setting
with two other rules for such channels.

#### The best cell was picked after the fact: `cfjepa` with `embed`

The highest scores on the evaluation lists come from the `embed` score of the `cfjepa` encoder (0.434 and
0.530), on the multivariate list with or without training. That cell was picked after the results were
seen. On the held-out lists it is ahead of the default detector again (0.528, 0.508 and 0.333), but on
U-Rest it is 0.21 below the control without a network, which there is above all sixteen versions with
every score type. It gains on UCR, the ECG sets, SMAP and NAB and loses on YAHOO, which is 224 of the 472
series of U-Rest.

### 4.5 Cost

* **Tabular.** `JEPAOD` takes 119 s and `TJEPAOD` 240 s per dataset on one thread, where `IForest` and
  `KNN` take a fraction of a second and `AutoEncoder` 3 s (first table of Section 4.1).
* **Time series.** On TSB-AD PyOD's windowed `KNN`, `AutoEncoder` and `LOF` cost about as much as the
  default JEPA detector and need no GPU. At the class defaults a GPU is slower than 8 CPU threads (median
  CPU time / GPU time 0.53); with a larger network (`d_model=256`, 4 layers, batch 256, 20,000 windows)
  it is 3.2 times faster (`results/gpu/gpu_check.json`).
* **Versions.** The EMA versions fit two to four times faster than the default on the synthetic series,
  and `kerjepa` in about half its time.
* **Window scores.** A few percent more to fit and about a fifth more to score than the default.

## 5. Which configuration for which data

No score and no version is best on every kind of data.

| your data | use | because |
|---|---|---|
| series with short anomalies: single points, spikes, a broken pattern | `TSJEPAOD()`, whose default score is `pred`, or `score='embed'` | synthetic series, YAHOO |
| series with anomalies longer than a patch: a changed heartbeat, a regime change | `TSJEPAOD(score='window')`, or a longer `patch_len` | ECG, UCR, SKAB |
| unknown or mixed anomalies | `TSJEPAOD(score='multiscale')`: never the worst of the three, although it loses point anomalies to `embed` | Sections 4.2 and 4.3.3 |
| test data that may be in another regime than the training data | a version whose targets are not normalised: the default, `vicreg`, `kerjepa`, `lpjepa`, `lambdajepa`, `ststjepa` or `harjepa` | SKAB |
| a shorter fit | `variant='kerjepa'`, level with the default on the small benchmarks and on TSB-AD | Sections 4.2 and 4.3.1 |
| a higher mean on TSB-AD with the default score | `variant='vicreg'`, `'lambdajepa'` or `'lewm'`, ahead of the default on the evaluation and on the held-out lists; of the versions of November 2026 `'lindjepa'`, `'sadl'` and `'madjepa'`, of which only `'madjepa'` is not behind the default on SKAB | Sections 4.3.1, 4.3.2 and 4.3.7 |
| recordings of a plant or a testbed with many channels | `variant='phasejepa'` or `'apjepa'` (in the library from version 0.12.0), next to a Gaussian on raw windows as the baseline | HAI and SKAB, Sections 4.3.13 and 4.3.12; no planned test |
| channels that have one value in all of the training data and may change later | with `score='pred'`, `constant_channels='alarm'` (in the code of this branch, not in a release yet): a change of such a channel raises the score by a bounded amount where the default multiplies it by 1e8. With `score='multiscale'` the default rule does as well | TSB-AD, ASD and HAI: Section 4.3.14 |
| tabular rows | a PyOD detector such as `IForest`; `JEPAOD` has no measured advantage and is much slower | Section 4.1 |

`multiscale` is between `embed` and `window` on the synthetic series, on SKAB and on the multivariate
TSB-AD series, and above both on NAB and on the univariate TSB-AD series. Whatever the choice, run a
simple baseline next to it: PyOD's `TimeSeriesOD` with `KNN`, or a Gaussian on raw windows, matched or
beat the JEPA detector on much of what was measured here.

## 6. Limitations

* **Training has no demonstrated benefit on tabular data**, and on time series it helps the default score
  clearly on the synthetic series only. One training budget was tested; a claim that JEPA training helps
  outlier detection under another budget needs the same untrained control.
* **The versions are recipes inside one detector, not the papers' methods.** Each has its paper's
  network, target mechanism and loss, with this detector's masking, sizes and training budget. Constants
  and steps that a paper leaves open were set here. Ten of the versions are further from their papers
  than the others, because image, speech and EEG recipes needed counterparts for a series, and
  `variational` is mostly ours; `lewm` runs without the action input its paper always uses, `lenepa` has
  10 to 12 patches a window where its paper has 200, and `scjepa` is the paper's objective with our
  scores in place of its classifier. Of the seven versions of November 2026, `lindjepa` and `svreg` run
  without the action input of their papers, `madjepa` uses score weights that its paper sets per dataset
  with labels and pseudo-anomalies of our own, and the paper of `hitsjepa` leaves the most open. The
  three versions of Section 4.3.8 come from papers on videos with actions and run without the actions;
  `midjepa` also runs without the action heads that its paper calls its supervision, and `dpc` has a layer
  normalisation of ours, added after a check on one synthetic series. Of the six versions of Section
  4.3.10, `tdcare` runs without the action input of its paper and `strokejepa` without the second level of
  its paper's hierarchy; `intact-4od-jepa` takes the change of the series for the actions that its paper
  records, which the paper did not test; and `adajepa` treats a whole series as one episode, where an
  episode of its paper has at most 30 steps, with nothing that limits how far the weights go. Of the four
  versions of Section 4.3.12, `rewm` and `migreg` run without the action input of their papers and `rewm`
  without the planner that its backward task is for; `apjepa` comes from a paper on images; `phasejepa` has
  an encoder and a curriculum of ours and runs without its paper's second loss; and the losses of `apjepa`
  and `phasejepa` were changed after diagnostics on synthetic series, so the synthetic group is not a
  clean test for them. Of the four of Section 4.3.15, `atlas`, `l2wm` and `ananke` run without the action
  input of their papers, and all four papers test on images; the ten epochs of the detector are known to
  be few for the predictor of `l2wm`; and one constant each of `pireg` and `l2wm` was changed after
  diagnostics on synthetic series, so that group is not a clean test for these four either. The results say how each recipe does in this detector at this budget and nothing about the papers' own
  results.
* **Channels that are constant in the training data.** By default the detector multiplies such a channel
  by 1e8 when it moves later. On real multivariate data that decides results in both directions (Section
  4.3.13). A setting with a bounded alarm in its place did as well or better with the score `pred` on the
  series of this study and no better with `multiscale` (Section 4.3.14); those are the series it was
  designed on, and the default is unchanged.
* **Three seeds on TSB-AD for the 51 versions with the default score** (Sections 4.3.9 to 4.3.12 and
  4.3.15), and one seed for everything else there: the window scores, PyOD's detectors, the controls
  without a network and the per-list tests of Sections 4.3.1 to 4.3.8, 4.3.10, 4.3.12 and 4.3.15. The run with more seeds varies the seed and nothing else, so
  it says nothing new about selection, source datasets or another training budget. No tuning on either
  side of any comparison.
* **Selection.** The evaluation lists had been looked at before the confirmation, whose multivariate
  part has 20 series. All five lists had been used before the ten later versions, `scjepa`, the seven
  versions of November 2026, the three of Section 4.3.8, the six of Section 4.3.10 and the eight of
  Sections 4.3.12 and 4.3.15 were run, although
  nothing about them was chosen there. The window scores were chosen on a sample of 326 series
  that is part of the 1070 they were tested on. The reading of `straight` on GHL rests on one series.
* **The small time-series benchmarks are modest**: seven NAB series, one SKAB test bed, synthetic
  series. They are read by point-wise ROC-AUC and TSB-AD by VUS-PR, so the two verdicts on the window
  scores are not in one measure. `window` scores below chance on three NAB series for a reason that was
  not looked for.
* **The published TSB-AD numbers come from another protocol** and were not re-run, except PCA and
  Sub-PCA. TSB-AD's best multivariate detectors (CNN, OmniAnomaly) were not run on the series outside its
  evaluation list.
* **The comparison with PyOD's detectors is class defaults against class defaults.** Three detectors of
  the wrapper (`OCSVM`, `MCD`, `CBLOF`) were left out for their cost, `MatrixProfile` and `KShape` did
  not finish every series, and why PyOD's classes are so far above TSB-AD's published numbers for the same
  algorithms was not separated into its possible causes.
* **The T-JEPA comparison is a re-implementation at a small budget**, not the authors' code or their
  tuned configurations. τ-JEPA was not read and is not implemented.
* **The five F measures use the labels for the threshold**, as TSB-AD reports them, so they bound what a
  detector could reach.
* **Not addressed**: contamination of the training data (training outliers are Gaussianised along with
  inliers), model selection without labels, categorical features (treated as numeric), pre-training and
  transfer, streaming updates, windows longer than 1,000 timestamps, and Python versions other than 3.11
  (3.9 was syntax-checked only).

## 7. Using the library

### Install

```bash
pip install jepa-od         # installs numpy, scikit-learn, torch, tqdm and pyod (3.6.7 or later)
```

Python 3.9 or later. For the tests and the benchmarks, install from a clone of the repository:

```bash
git clone https://github.com/kishordgupta/jepa-od
cd jepa-od
pip install -e ".[test]"    # the package in editable mode, and pytest
pip install pandas scipy    # only needed for the benchmarks
```

### Usage

```python
from pyod.utils.data import generate_data, generate_ts_data
from jepa_od import JEPAOD, TJEPAOD, TSJEPAOD

# tabular: identical API to any PyOD detector
X_train, X_test, y_train, y_test = generate_data(n_features=20, random_state=42)
clf = JEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
scores = clf.decision_function(X_test)      # higher = more abnormal
labels = clf.predict(X_test)                # 0/1 using threshold_
proba  = clf.predict_proba(X_test)

# the T-JEPA member of the family: same API, same scores
tj = TJEPAOD(epoch_num=30, contamination=0.1, verbose=0).fit(X_train)
tj_scores = tj.decision_function(X_test)
emb = tj.token_embeddings(X_test)           # (n_samples, n_tokens, d_model), also on JEPAOD

# time series: per-timestamp scores, PyOD masked-score workflow
X_train, X_test, y_train, y_test = generate_ts_data(n_channels=3, random_state=42)
ts = TSJEPAOD(window_size=100, patch_len=10).fit(X_train)   # defaults: 10 epochs, <=5000 windows
ts_scores = ts.decision_function(X_test)    # shape (n_timestamps,)

# the same detector trained with another JEPA version: 'lejepa' (default), 'ijepa', 'tsjepa', 'tjepa',
# 'vjepa', 'vjepa21', 'cjepa', 'sjepa', 'salt', 'vicreg', 'kerjepa', 'lpjepa', 'lambdajepa', 'lenepa',
# 'lewm', 'cfjepa', 'ststjepa', 'hepa', 'subjepa', 'straight', 'motionjepa', 'njepa', 'gmmjepa',
# 'variational', 'phijepa', 'harjepa', 'scjepa', 'logcosh', 'lindjepa', 'svreg', 'sadl', 'hitsjepa',
# 'rejepa', 'madjepa', from version 0.9.0 'midjepa', 'dpc', 'scorejepa', from version 0.10.0 'glimpse',
# 'decjepa', 'strokejepa', 'tdcare', from version 0.11.0 'intact-4od-jepa', 'adajepa', from version
# 0.12.0 'rewm', 'migreg', 'apjepa', 'phasejepa', and from version 0.14.0 'pireg', 'atlas', 'l2wm', 'ananke'
ts2 = TSJEPAOD(window_size=100, patch_len=10, variant='tsjepa').fit(X_train)

# score whole windows instead of single patches: much stronger on anomalies of shape that are
# longer than a patch (ECG, UCR), blunt on single abnormal points; 'multiscale' averages it with 'embed'
ts3 = TSJEPAOD(score='window').fit(X_train)

# the nine evaluation measures of the TSB-AD benchmark for a score vector
from jepa_od.metrics import ts_metrics, acf_window
measures = ts_metrics(y_test, ts_scores, window=acf_window(X_test[:, 0]))
# {'VUS-PR': ..., 'VUS-ROC': ..., 'AUC-PR': ..., 'AUC-ROC': ..., 'Standard-F1': ..., 'PA-F1': ...,
#  'Event-based-F1': ..., 'R-based-F1': ..., 'Affiliation-F': ...}
```

### Options

Key options (`JEPAOD` and `TSJEPAOD`): `mask_mode` (`random` / `block` / `forecast` / `mixed`),
`mask_ratio`, `n_mask_samples`, `score` (`pred` / `embed` / `combined`, and `window` / `multiscale` for `TSJEPAOD`; tabular default `combined`, time-series default `pred`),
`target_mode` (`JEPAOD` only: `sigreg` default, or `ema` for an I-JEPA style EMA teacher),
`recon_weight` (optional MTS-JEPA style reconstruction anchor), `d_model`, `n_layers`.

`TSJEPAOD` additionally has `variant` (the JEPA version, Section 2.3), `variant_params` (overrides of a
version's constants), `patch_len`, `step`,
`score_aggregation` (`mean`/`max`), `epochs` and `max_train_windows` (the training budget; keep it small on
long, contaminated series). `mask_mode='forecast'` makes it causal (only past context), suitable for online
monitoring. `encoder_norm` must stay off for `JEPAOD` and for the `lejepa` version of `TSJEPAOD` (their
default): a final LayerNorm saturates extreme or shifted inputs and inverts the scores (REPORT.md,
section 4.6). `epochs=0` gives the untrained control of any version.

`TJEPAOD` keeps `score`, `n_mask_samples`, `d_model`, `n_layers` and `max_tokens` and replaces the masking and
collapse options with T-JEPA's: `min_ctx_share` / `max_ctx_share`, `min_tgt_share` / `max_tgt_share`,
`n_pred_masks`, `n_reg_tokens`, `ema_momentum`, `warmup_epochs`, and the predictor sizes `pred_dim`,
`pred_layers`, `pred_heads`. Its `encoder_norm` defaults to `True`, as in T-JEPA, and the failure above does
not occur with it (REPORT.md, section 7.5). `epoch_num=0` on either tabular class gives the untrained control.

### Evaluation measures (`jepa_od.metrics`)

`ts_metrics(labels, scores, window)` returns the nine measures TSB-AD reports for a score vector:
VUS-PR and VUS-ROC (range-aware, averaged over label extensions up to `window`), AUC-PR, AUC-ROC, and
the best F over thresholds in five forms (point-wise, point-adjusted, event-based, range-based,
affiliation). Each is also a function of its own (`vus`, `pa_f1`, `range_f1`, `affiliation_f1`, ...),
and `acf_window` gives the dominant period TSB-AD uses as the window.

The definitions follow TSB-AD's evaluation code, edge cases included, so the numbers can be put next
to that benchmark's. They are computed with numpy, where TSB-AD's functions
loop in Python over thresholds, anomalies and timestamps: on 1000 random cases and on 120 saved score
vectors of up to 40,000 timestamps the largest difference to TSB-AD's code is below 3e-15 for every
measure, and the time is 28 and 55 times shorter (`benchmarks/check_metrics_tsb.py`; longer series
were not compared, because TSB-AD's code is slow on them). The five F measures use a
threshold chosen with the labels, as TSB-AD reports them: they say what a detector could reach, not
what it reaches with its own threshold.

## 8. Reproducing the results

The tables of this page are copies of the tables that the `make_*_tables.py` scripts in `benchmarks/`
write into `results/` and that `benchmarks/make_leaderboard.py` writes into `LEADERBOARD.md`. Two of them,
all versions on the small benchmarks and all versions on each TSB-AD list, are put together from those
files and from the per-series measures in `results/tsb/metrics/`. The per-series measures and the run
logs are in `results/`; the saved score vectors of TSB-AD (16 GB) are not. The datasets are third-party
and are fetched on demand into `data/`.

<details>
<summary>Tabular benchmark and the first time-series runs</summary>

```bash
python benchmarks/download_data.py
python benchmarks/bench_tabular.py      # writes results/tabular_results*.csv
python benchmarks/bench_ts.py           # writes results/ts_results*.csv
python benchmarks/bench_tjepa.py        # T-JEPA family and controls, writes results/tjepa_results.csv
python benchmarks/toy_two_features.py   # writes results/toy_two_features.*
```

All 47 ADBench datasets with the untrained controls (about 2.5 hours on 13 cores; it resumes if
interrupted):

```bash
python benchmarks/download_data.py --all-adbench     # the other 31 ADBench datasets, 75 MB
python benchmarks/bench_extended.py --workers 13     # writes results/extended_parts/
python benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --out results/ts_control_trained.csv
python benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --epochs 0 --tag TSJEPAOD-untrained --out results/ts_control_untrained.csv
python benchmarks/make_extended_tables.py            # tables and REPORT.md section 7.6
```

</details>

<details>
<summary>The JEPA versions on the synthetic series, SKAB and NAB</summary>

`V` is `ijepa`, `tsjepa` or `tjepa`:

```bash
python benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --variant V --out results/ts_variants/V_trained.csv
python benchmarks/bench_ts_jepa_final.py --seeds 5 --threads 2 --variant V --epochs 0 --out results/ts_variants/V_untrained.csv
python benchmarks/diag_ts_variant_norm.py            # SKAB without the normalised encoder output
python benchmarks/make_ts_variant_tables.py          # tables and REPORT.md section 7.7
```

The header of `bench_ts_jepa_final.py` has the two extra commands for the masking of the TS-JEPA paper.
The other versions (six runs at a time, two threads each; `SET=ten`, `SET=scjepa`, `SET=seven` and `SET=three` select the
later ones):

```bash
sh benchmarks/run_ts_versions.sh 6                   # writes results/ts_variants/V_{trained,untrained}.csv
python benchmarks/make_ts_versions_tables.py         # tables and REPORT.md section 7.8
python benchmarks/time_ts_versions.py                # fit time of all sixteen versions on one series
```

</details>

<details>
<summary>TSB-AD: the versions, the held-out lists, the nine measures and the leaderboard</summary>

The TSB-AD runs need a machine with a GPU, a clone of TSB-AD and its two data archives (`TSB-AD-M.zip`,
`TSB-AD-U.zip` from https://www.thedatum.org/datasets/), laid out as the header of `run_tsb.sh`
describes. The first sixteen versions also need a checkout of the PyOD branch `feature/ts-jepa`
(75 runs of a whole list, twelve at a time on four shared H100s, 38 hours of fitting and scoring):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<pyod checkout> python benchmarks/gpu_check.py results/gpu/gpu_check.json \
    small default large                              # the CPU / GPU comparison of all sixteen versions
ROOT=<work folder> GPUS=0,1 JOBS=6 sh benchmarks/run_tsb.sh    # scores; resumes if interrupted
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --jobs 64    # VUS-PR and the other measures per series
python benchmarks/download_data.py --tsb-published   # TSB-AD's published per-series tables
python benchmarks/make_tsb_tables.py                 # tables and REPORT.md section 7.9
```

`run_tsb.sh` uses a GPU only while no other job computes on it and moves when one arrives.

The held-out lists (99 runs, 19 hours of fitting and scoring):

```bash
QUEUE=confirm ROOT=<work folder> GPUS=0,1 JOBS=6 sh benchmarks/run_tsb.sh   # the three further lists
python -I benchmarks/bench_tsb_ref.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --suite U --split Rest --detector Sub_PCA --out <work folder>/results/tsb   # also Eva and Tuning; for
    # the multivariate lists: --suite M --detector PCA --params slidingWindow=1
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --jobs 64
python benchmarks/make_tsb_confirm_tables.py         # tables and REPORT.md section 7.10
```

The eleven other versions, the nine measures and the leaderboard, with a copy of this repository in
`<work folder>/jepa-od` (85 runs, 26 hours of fitting and scoring; the nine measures of all runs take a
quarter of an hour on 72 processes):

```bash
QUEUE=more ROOT=<work folder> GPUS=0,1 JOBS=6 sh benchmarks/run_tsb.sh      # the ten versions, five lists
python -I benchmarks/check_metrics_tsb.py --tsb <TSB-AD clone> --results <work folder>/results/tsb \
    --data <folder with TSB-AD-M/ and TSB-AD-U/>     # jepa_od/metrics.py against TSB-AD's own code
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --jobs 64    # the nine measures of every saved score vector
SET=ten sh benchmarks/run_ts_versions.sh 5           # the small benchmarks of the ten versions
python benchmarks/make_tsb_more_tables.py            # tables and REPORT.md section 7.11
QUEUE=scjepa ROOT=<work folder> GPUS=0,1 JOBS=5 sh benchmarks/run_tsb.sh    # scjepa (section 7.13), then
QUEUE=scjepa_nonorm ROOT=<work folder> GPUS=0,1 JOBS=5 sh benchmarks/run_tsb.sh    # its ablation,
SET=scjepa sh benchmarks/run_ts_versions.sh 2        # eval_tsb.py as above, and
python benchmarks/make_tsb_scjepa_tables.py          # tables and REPORT.md section 7.13
QUEUE=seven ROOT=<work folder> GPUS=0,1 JOBS=13 sh benchmarks/run_tsb.sh    # the seven versions of 0.7.0,
SET=seven sh benchmarks/run_ts_versions.sh 6         # their small benchmarks, eval_tsb.py as above, and
python benchmarks/make_tsb_seven_tables.py           # tables and REPORT.md section 7.18
QUEUE=three ROOT=<work folder> GPUS=0,1 JOBS=30 sh benchmarks/run_tsb.sh    # the three versions of 0.9.0,
SET=three sh benchmarks/run_ts_versions.sh 6         # their small benchmarks, eval_tsb.py as above, and
python benchmarks/make_tsb_three_tables.py           # tables and REPORT.md section 7.19
QUEUE=seeds ROOT=<work folder> GPUS=0,1 JOBS=32 GPUOPTS="--idle-mb 600 --max-per-gpu 8" sh benchmarks/run_tsb.sh
                                                     # the first 37 versions with the seeds 0 and 1 (700 runs),
python benchmarks/make_tsb_seeds_tables.py           # eval_tsb.py as above, the tables of the planned tests
python benchmarks/make_tsb_seeds_report.py           # and REPORT.md section 7.20
QUEUE=four ROOT=<work folder> GPUS=0,1 JOBS=20 GPUOPTS="--idle-mb 600 --max-per-gpu 5" sh benchmarks/run_tsb.sh
SET=four sh benchmarks/run_ts_versions.sh 6          # the four versions of 0.10.0 and their small benchmarks,
python benchmarks/make_tsb_four_tables.py            # eval_tsb.py as above, tables and REPORT.md section 7.21
QUEUE=fourseeds ROOT=<work folder> GPUS=0,1 JOBS=14 sh benchmarks/run_tsb.sh
python benchmarks/make_tsb_four_seeds_tables.py      # the same four with the seeds 0 and 1, section 7.22
QUEUE=intact ROOT=<work folder> GPUS=0,1 JOBS=20 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
SET=intact sh benchmarks/run_ts_versions.sh 3        # intact-4od-jepa with three seeds, its small benchmarks,
python benchmarks/make_tsb_intact_tables.py          # eval_tsb.py as above, tables and REPORT.md section 7.23
QUEUE=ada ROOT=<work folder> GPUS=0,1 JOBS=40 GPUOPTS="--idle-mb 600 --max-per-gpu 10" sh benchmarks/run_tsb.sh
SET=ada sh benchmarks/run_ts_versions.sh 2           # adajepa with three seeds, its small benchmarks,
python benchmarks/make_tsb_ada_tables.py             # eval_tsb.py as above, tables and REPORT.md section 7.24
QUEUE=late ROOT=<work folder> GPUS=0,1 JOBS=28 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
SET=late sh benchmarks/run_ts_versions.sh 4          # rewm, migreg, apjepa, phasejepa with three seeds, their small
python benchmarks/make_tsb_late_tables.py            # benchmarks; eval_tsb.py as above, tables and section 7.25
python -I benchmarks/prepare_real_sets.py --raw <downloads> --out <work folder>/data/real   # ASD and HAI as series
ROOT=<work folder> GPUS=0,1 JOBS=14 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_real.sh
python benchmarks/make_real_tables.py                # eval_tsb.py on data/real and results/real; section 7.26
python -I benchmarks/prepare_const_list.py --data <TSB-AD sets> --lists <TSB-AD>/Datasets/File_List --splits Eva Tuning \
    --facts results/const/series_tsb.csv --write-list <work folder>/data/const/lists/TSB-AD-M-Const.csv
ROOT=<work folder> GPUS=0,1 JOBS=12 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_const.sh
python benchmarks/make_const_tables.py               # eval_tsb.py on results/const/tsb and /real; section 7.27
SCORE=multiscale ROOT=<work folder> GPUS=0,1 JOBS=12 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_const.sh
python benchmarks/make_const_tables.py multiscale    # the addendum of section 7.27
QUEUE=enddec ROOT=<work folder> GPUS=0,1 JOBS=28 GPUOPTS="--idle-mb 600 --max-per-gpu 7" sh benchmarks/run_tsb.sh
SET=enddec sh benchmarks/run_ts_versions.sh 4        # pireg, atlas, l2wm, ananke with three seeds, their small
python benchmarks/make_tsb_enddec_tables.py          # benchmarks; eval_tsb.py as above, tables and section 7.28
python benchmarks/make_leaderboard.py                # LEADERBOARD.md with its three-seed tables, section 7.12
python -I benchmarks/diag_ts_collapse.py --pyod <pyod checkout> <a TSB-AD csv file>   # finding 4 of 7.11
```

</details>

<details>
<summary>TSB-AD: PyOD's detectors, the scoring unit and the window scores</summary>

PyOD's fourteen detectors need a GPU for `AnomalyTransformer` only (14,980 runs, about seven hours on 108
threads; a run is stopped after four hours for one series):

```bash
python -I benchmarks/bench_tsb_pyod.py --pyod <pyod checkout> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --lists <TSB-AD clone>/Datasets/File_List --out <work folder>/results/tsb --cpus 108 --mem-gb 800 --gpus 0
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --tags 'pyod_*' --jobs 48
python -I benchmarks/eval_tsb_after_prefix.py --results <work folder>/results/tsb --jobs 48 \
    --tags 'pyod_*' lejepa_trained_s42_semi lewm_trained_s42_semi vicreg_trained_s42_semi rawpatch_s42_semi
python benchmarks/make_tsb_pyod_tables.py            # tables, the 28 tests and REPORT.md section 7.14
python benchmarks/make_leaderboard.py                # LEADERBOARD.md with the PyOD rows
```

The analysis of the scoring unit (a few minutes without a network on four GPUs, half an hour inside the
detector):

```bash
python -I benchmarks/diag_tsb_nonet.py --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --lists <TSB-AD clone>/Datasets/File_List --out <work folder>/results/tsb --device cuda:0
python -I benchmarks/diag_tsb_window.py --repo <this repository> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --lists <TSB-AD clone>/Datasets/File_List --out <work folder>/results/tsb --tag win_trained
    # also: --tag win_e0 --params epochs=0   and   --tag win_p50 --params window_size=100,patch_len=50
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --tags 'nonet_*' --jobs 48      # and --tags 'win_*'
python benchmarks/make_tsb_unit_tables.py            # tables and REPORT.md section 7.15
```

The window scores on TSB-AD (20 runs of a list, about an hour on four shared GPUs):

```bash
QUEUE=window ROOT=<work folder> GPUS=0,1 JOBS=10 sh benchmarks/run_tsb.sh
python -I benchmarks/eval_tsb.py --tsb <TSB-AD clone> --data <folder with TSB-AD-M/ and TSB-AD-U/> \
    --results <work folder>/results/tsb --tags 'lejepa_*_win*' --jobs 48
python benchmarks/make_tsb_window_tables.py          # the 26 tests, tables and REPORT.md section 7.16
```

The window scores on the synthetic series, SKAB and NAB (13 minutes on a laptop):

```bash
sh benchmarks/run_ts_window.sh                       # four runs of the detector and the reference scores
python benchmarks/make_ts_window_tables.py           # the 26 tests, tables and REPORT.md section 7.17
python benchmarks/time_ts_window.py                  # what the window scores cost
```

</details>

The stored tables: `results/report_tables.md`, `results/tjepa_tables.md`, `results/extended_tables.md`,
`results/ts_control_tables.md`, `results/ts_variant_tables.md`, `results/ts_versions_tables.md`,
`results/tsb_tables.md`, `results/tsb_confirm_tables.md`, `results/tsb_more_tables.md`,
`results/tsb_scjepa_tables.md`, `results/tsb_seven_tables.md`, `results/tsb_three_tables.md`,
`results/tsb_seeds_tables.md`, `results/tsb_pyod_tables.md`, `results/tsb_unit_tables.md`,
`results/tsb_window_tables.md`, `results/ts_window_tables.md` and `LEADERBOARD.md`. The plans that were
committed before their runs: `results/tsb_confirm_plan.md`, `results/tsb_more_plan.md`,
`results/tsb_pyod_plan.md`, `results/tsb_window_plan.md`, `results/ts_window_plan.md` and
`results/tsb_seeds_plan.md`.

## 9. Repository, tests, releases and the PyOD port

```
jepa_od/            the package: detectors, shared networks and regularisers, metrics.py
tests/              PyOD-style unittest suites (158 tests)
benchmarks/         the benchmark runs and the scripts that build the tables
results/            per-series results, run logs, tables and the plans of the tests
integration/        the PyOD port: patches, hand-off notes, drafted knowledge-base entries
examples/           a runnable example
REPORT.md           the laboratory notebook of the study
LEADERBOARD.md      all 51 versions on TSB-AD, nine measures, three seeds
JEPA_VERSIONS_SURVEY.md   the JEPA recipes that were surveyed
PYPI_README.md      the text of the PyPI page: the library only
RELEASING.md        how a version is built and uploaded to PyPI
data/               benchmark datasets, not in the repository (fetched by benchmarks/download_data.py)
```

**Tests.**

```bash
python -m pytest tests -q
```

**Releases.** The package is on PyPI as [`jepa-od`](https://pypi.org/project/jepa-od/). This branch
documents version 0.7.0, which adds the seven versions of November 2026; the three versions of Section
4.3.8 are in version 0.9.0 (10 December 2026), the first four of Section 4.3.10 in version 0.10.0 and the
other two in version 0.11.0 (19 December 2026); these versions are built from the branch `main`. A pushed tag `v*` builds the package,
tries it in an empty environment and uploads it (`.github/workflows/publish.yml`, `RELEASING.md`). A
release holds the library only: the package, and `PYPI_README.md` as the text of its PyPI page. This
report, the tests, the benchmarks and the results are in the repository and not in a release.

**The PyOD port.** `JEPAOD` and `TSJEPAOD` are also ported to PyOD, as `pyod.models.jepa.JEPA` and
`pyod.models.ts_jepa.TSJEPA`, on two branches of a PyOD fork:
[`feature/jepa-od`](https://github.com/kishordgupta/pyod/tree/feature/jepa-od) has both classes on top of
PyOD 3.6.8 (patches in `integration/pyod-patches/`), and
[`feature/ts-jepa`](https://github.com/kishordgupta/pyod/tree/feature/ts-jepa) has the narrowed proposal,
`TSJEPA` alone with the `variant` option, as three commits on top of PyOD 3.6.9 (patches in
`integration/pyod-patches-ts-jepa/`). The port has the first sixteen versions and the scores `pred`,
`embed` and `combined`, and returns the same scores as `TSJEPAOD` for them. The twenty-seven other versions,
the window scores, `TJEPAOD` and `jepa_od.metrics` are in this package only.
`integration/PYOD_PR_CHECKLIST.md` has the file map, the checks that ran, the four speed and scaling
issues the TSB-AD runs showed on long series, and the steps to a pull request. The inclusion is proposed
in a PyOD issue; no pull request to PyOD has been opened, and nothing about TSB-AD has been posted there.

## License

BSD 2-Clause, the same license as PyOD.
