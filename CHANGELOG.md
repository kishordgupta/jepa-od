# Changelog

What changed in the library, version by version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) as the
[stability policy](https://github.com/kishordgupta/jepa-od/blob/main/docs/stability.md) describes it: before 1.0.0 a minor version may change behaviour,
and such a change is listed under "Changed" or "Removed".

The benchmark results of each version are in the study, on the branch [`study`](https://github.com/kishordgupta/jepa-od/tree/study) of the
repository, not here.

## [Unreleased]

### Changed

- Documentation: the leaderboard page holds all 51 versions of `TSJEPAOD` on TSB-AD with three seeds, with
  `'pireg'`, `'atlas'`, `'l2wm'` and `'ananke'`, and the page on benchmarking a variant of your own counts
  the 51 stored versions.

## [0.14.0](https://pypi.org/project/jepa-od/0.14.0/) - 2026-12-31

### Added

- Four versions of `TSJEPAOD` (51 versions in all), three from papers of December 2026 and one from
  September 2026, experimental. The study benchmarked them on TSB-AD with three seeds and on the small
  benchmarks; none is a reason to leave the default, and the documentation says what each showed.
  - `'pireg'`: predictive isotropy ([arXiv:2612.47036](https://arxiv.org/abs/2612.47036)). It is
    `'lejepa'` with the test for a standard Gaussian moved from the embeddings to the predictions. The
    weight of the regulariser, which the paper picks per dataset by validation, is fixed at 2.4.
  - `'atlas'`: ATLAS ([arXiv:2609.36333](https://arxiv.org/abs/2609.36333)) without its action input. It
    is `'lewm'` with SIGReg replaced by WEMReg, a Wasserstein distance between projections of the
    embeddings and a Gaussian, plus a term that keeps the pairwise distances of an earlier layer of the
    encoder. The anchor of that term is the hidden layer of the per-patch encoder, since a series has no
    patch tokens of an image.
  - `'l2wm'`: L2WM ([arXiv:2612.39633](https://arxiv.org/abs/2612.39633)) without its action input. The
    predictor has no Transformer: the next embedding is the present one plus an update of low rank,
    whose directions depend on the last three states. It is trained on rollouts with WEMReg. The
    predictor learns slowly at the default budget: on TSB-AD its trained network was level with its
    untrained one on the multivariate series and behind it on the univariate ones.
  - `'ananke'`: Ananke-WM ([arXiv:2612.43483](https://arxiv.org/abs/2612.43483)) without its action
    input. The embedding of a patch is a set of points on hyperboloids, and a causal Transformer gives
    every point a rotation and a boost that move it in closed form. `d_model` must be a multiple of 4.

## [0.13.1](https://pypi.org/project/jepa-od/0.13.1/) - 2026-12-27

The code is that of 0.13.0. This version brings the page on PyPI up to date.

### Added

- Documentation: a link to the [demo page](https://kishordgupta.github.io/jepa-od-js/) of the JavaScript
  port jepa-od-js, which runs `TSJEPAOD` in the browser, in the README, on the first page of the
  documentation and in the quickstart.

## [0.13.0](https://pypi.org/project/jepa-od/0.13.0/) - 2026-12-26

### Added

- `TSJEPAOD(constant_channels=...)`: what happens to a channel that has one value in all of the training
  data. `'amplify'`, the default, is the rule of all earlier versions: the channel is divided by its
  standard deviation plus 1e-8, so a later change is multiplied by 1e8. `'unit'` divides such a channel
  by 1. `'alarm'` also divides it by 1, and it raises the score of every window in which such a channel
  has another value than in training by the spread of the scores of the training data. The new attributes
  `const_channels_` and `alarm_size_` say which channels these are and how large the alarm is. Scores with
  this setting at its default are the same as without it. In the study's test on the series of its
  benchmarks on which the rules can differ, `'alarm'` was ahead of `'unit'` in every comparison and behind
  `'amplify'` in none with the score `pred`; with `multiscale`, the default score, `'alarm'` and
  `'amplify'` could not be told apart. The documentation says what that test does and does not show.

- Documentation: what a run of the default version, `'lewm'` and the four newest versions on two further
  real datasets (ASD and HAI) found, on the page "Choosing a detector, a score and a version".

- Documentation: the page "The versions of `TSJEPAOD`" says how close each version is to its paper: what
  holds for all 47, and for 26 of them what is left out of the paper and what is the library's own in
  its place.

## [0.12.0](https://pypi.org/project/jepa-od/0.12.0/) - 2026-12-25

### Changed

- **The default score of `TSJEPAOD` is `'multiscale'`; it was `'pred'`.** A detector made without `score`
  gives other scores, another `threshold_` and other labels than before, for every version. For the scores
  of 0.11.0 pass `score='pred'`. In the study the new default is ahead of `pred` on TSB-AD and SKAB and
  behind it on the synthetic series, which have short anomalies; the page "Choosing a detector, a score and
  a version" has the numbers. A fit takes somewhat longer, and clearly longer for windows of 500 timestamps
  and more. Two settings of 0.11.0 act on the `pred` score only and now need `score='pred'` or `'combined'`
  to have an effect: `pred_score` of `'intact-4od-jepa'` and `score_levels` of `'scorejepa'`. The same holds
  for `pred_score` of the new `'phasejepa'`.

### Added

- Four versions of `TSJEPAOD` (47 versions in all) from papers of December 2026, experimental. None of
  them hides patches. The study benchmarked them on TSB-AD with three seeds and on the small benchmarks;
  none is a reason to leave the default, and the documentation says what each showed.
  - `'rewm'`: ReWorldModel ([arXiv:2612.34388](https://arxiv.org/abs/2612.34388)) without its action input
    and its planner. It is `'lewm'` whose predictor also learns to predict the previous patch from the
    patches after it; two learned direction embeddings tell the two tasks apart.
  - `'migreg'`: MIGReg ([arXiv:2612.32733](https://arxiv.org/abs/2612.32733)). It is `'lewm'` with SIGReg
    replaced by a Gaussian test in subspaces that do not overlap, along orthonormal bases that are turned
    at random at every step.
  - `'apjepa'`: AP-JEPA with PairSIGReg ([arXiv:2612.24874](https://arxiv.org/abs/2612.24874)). There is no
    predictor network: every coordinate of the embedding of a patch is predicted from the same coordinate
    of the patch before it, with a coefficient in closed form. The loss of the predictor is averaged over
    the coordinates; with the sum that the paper prints, the embeddings shrank towards zero.
  - `'phasejepa'`: PhaseJEPA ([arXiv:2612.26644](https://arxiv.org/abs/2612.26644)), a JEPA for
    multivariate time series. One encoder for all channels gives complex latents, and the predictor is a
    rotation by learned frequencies. The layers of the encoder are this library's, since the paper does
    not print them. With `variant_params={'pred_score': 'paper'}` the `pred` score adds the second term of
    the paper's own anomaly score.

- Documentation: a leaderboard page with all 47 versions of `TSJEPAOD` on TSB-AD, the score `pred` with
  three seeds, next to the detectors without a JEPA that are above them.

## [0.11.0](https://pypi.org/project/jepa-od/0.11.0/) - 2026-12-19

### Added

- `'intact-4od-jepa'`, a version of `TSJEPAOD` (42 versions in all), experimental:
  INTACT ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)), a world model for robot control, carried
  over to series without actions. To the objective of `'lewm'` it adds one operator that gives a Gaussian
  law of the action from the embedding of a patch and a move in latent space, to the next patch or to the
  last patch of the window. A series has no actions, so the change of the series from one patch to the next
  stands in for them. That is this library's choice, not the paper's, and the reason for the name. With
  `variant_params={'pred_score': 'action'}` the `pred` score reads the operator. The documentation says what its
  benchmark found.

- `'adajepa'`, a version of `TSJEPAOD` (43 versions in all), experimental: AdaJEPA
  ([arXiv:2606.32026](https://arxiv.org/abs/2606.32026)), a world model for control that adapts while it is
  used, without its action input and its planner. It is trained like `'straight'`, the model that the paper
  adapts. While a series is scored, the network keeps learning from it: after every new patch, one step of
  Adam on the prediction loss of the newest window updates the last block of the predictor and the per-patch
  encoder. Every series starts from the fitted weights, and `decision_function` returns the same scores
  every time. Scoring takes much longer than for the other versions. The documentation says what its
  benchmark found.

- Documentation: the study's stored results and its leaderboard hold all 43 versions, and the page on
  benchmarking a variant of your own compares against them.

No existing version, score or default changed: for a fixed `random_state` their scores are those of 0.10.0.

## [0.10.0](https://pypi.org/project/jepa-od/0.10.0/) - 2026-12-17

### Added

- Four versions of `TSJEPAOD` from papers of December 2026 (41 versions in all), all experimental:
  - `'glimpse'`: GLIMPSE ([arXiv:2612.22218](https://arxiv.org/abs/2612.22218)), an encoder of gaze
    series, without its term for missing samples. The hidden samples are replaced at the input; the loss
    is latent prediction plus reconstruction of the hidden samples.
  - `'decjepa'`: DecJEPA ([arXiv:2612.18609](https://arxiv.org/abs/2612.18609)). The context loses some
    frequencies at random, the latent loss is a cosine distance, and a decoder reconstructs the window
    from the context.
  - `'strokejepa'`: Stroke-JEPA ([arXiv:2612.18513](https://arxiv.org/abs/2612.18513)), its model with
    one level. Causal prediction of the next patch towards a target network that reads the whole window.
  - `'tdcare'`: `'lewm'` with temporal discrimination and CARE, two auxiliary classifiers
    ([arXiv:2612.16728](https://arxiv.org/abs/2612.16728), its model for video without the action input).
- A page of the documentation, "Benchmark your own JEPA variant": how to add a variant as a recipe,
  run it on TSB-AD under the protocol of the study and compare it, series by series, with the stored
  results of the versions of `TSJEPAOD`, of their untrained networks and of the detectors without a
  network.

No existing version, score or default changed: for a fixed `random_state` their scores are those of 0.9.0.

## [0.9.0](https://pypi.org/project/jepa-od/0.9.0/) - 2026-12-10

### Added

- Three versions of `TSJEPAOD` from papers of November and December 2026 (37 versions in all), all
  experimental:
  - `'midjepa'`: Mid-JEPA ([arXiv:2612.03235](https://arxiv.org/abs/2612.03235)) without its action
    heads. The embedding of the middle patch of an interval is predicted from those of its two ends,
    recursively. It needs windows of at least three patches.
  - `'dpc'`: Denoising Predictive Coding ([arXiv:2612.07941](https://arxiv.org/abs/2612.07941)), its
    forecasting case. A denoiser estimates the latent of a patch from a noised copy and the clean latents
    before it; the encoder learns through the clean context only.
  - `'scorejepa'`: the S-JEPA of "Planning as Likelihood Evaluation"
    ([arXiv:2611.39990](https://arxiv.org/abs/2611.39990)) without its action and language inputs. The
    predictor is a conditional denoiser, and `pred` is the paper's energy of the observed next patch. The
    name `'sjepa'` already belongs to another paper's model.

No existing version, score or default changed: for a fixed `random_state` their scores are those of 0.8.0.

## [0.8.0](https://pypi.org/project/jepa-od/0.8.0/) - 2026-12-09

### Added

- Type hints on the public API (the three detector classes and `jepa_od.metrics`) and a `py.typed`
  marker, so that type checkers read them.
- `jepa_od.VARIANTS`, `jepa_od.STABLE_VARIANTS` and `jepa_od.EXPERIMENTAL_VARIANTS`: the names that
  `TSJEPAOD(variant=...)` accepts, and which of them the stability policy covers.
- A documentation site built from `docs/` and the docstrings: <https://kishordgupta.github.io/jepa-od/>.

### Changed

- Python 3.11 or later is required. Earlier versions of the package also installed on Python 3.9 and
  3.10, which are past their end of life and were never tested. The tests now run on Python 3.11 to 3.15.
- The requirements have lower bounds, and the tests run against them: numpy 1.24, scikit-learn 1.3,
  torch 2.0, pyod 3.6.7 and tqdm 4.60.

No detector, score or default changed: for a fixed `random_state` the scores are those of 0.7.0.

## [0.7.0](https://pypi.org/project/jepa-od/0.7.0/) - 2026-12-07

### Added

- Seven versions of `TSJEPAOD` from papers of November 2026: `'logcosh'`, `'lindjepa'`, `'svreg'`,
  `'sadl'`, `'hitsjepa'`, `'rejepa'` and `'madjepa'` (34 versions in all).

### Changed

- A release holds the library only. The source distribution no longer has the tests, the example or the
  report of the study, and the PyPI page describes the library.

## [0.6.3](https://pypi.org/project/jepa-od/0.6.3/) - 2026-11-30

### Changed

- The code of 0.6.2 with a new text for the PyPI page.

## [0.6.2](https://pypi.org/project/jepa-od/0.6.2/) - 2026-11-30

### Fixed

- `tqdm` is a requirement. PyOD's deep-learning base class imports it and PyOD does not install it, so
  `import jepa_od` failed after a clean install of 0.6.1.

## [0.6.1](https://pypi.org/project/jepa-od/0.6.1/) - 2026-11-30 [YANKED]

Yanked: the import fails after a clean install because the requirement `tqdm` is missing. Use 0.6.2 or
later.

### Added

- The first version on PyPI, with the detectors and scores of 0.6.0.

## [0.6.0] - 2026-11-29

Not on PyPI.

### Added

- `TSJEPAOD(score='window')` and `TSJEPAOD(score='multiscale')`: scores of whole windows, for anomalies
  that last longer than a patch.

## [0.5.1] - 2026-11-27

Not on PyPI.

### Added

- `TSJEPAOD(variant='scjepa')`: the SC-JEPA recipe (27 versions in all).

## [0.5.0] - 2026-11-25

Not on PyPI.

### Added

- Ten versions of `TSJEPAOD`: `'ststjepa'`, `'hepa'`, `'subjepa'`, `'straight'`, `'motionjepa'`,
  `'njepa'`, `'gmmjepa'`, `'variational'`, `'phijepa'` and `'harjepa'` (26 versions in all).
- `jepa_od.metrics`: the nine evaluation measures of the TSB-AD benchmark for a score vector.

## [0.4.0] - 2026-11-22

Not on PyPI.

### Added

- Twelve versions of `TSJEPAOD`: `'vjepa'`, `'vjepa21'`, `'cjepa'`, `'sjepa'`, `'salt'`, `'vicreg'`,
  `'kerjepa'`, `'lpjepa'`, `'lambdajepa'`, `'lenepa'`, `'lewm'` and `'cfjepa'` (16 versions in all).

## [0.3.0] - 2026-11-21

Not on PyPI.

### Added

- `TSJEPAOD(variant=...)` selects the JEPA version that trains the network: `'lejepa'` (the default),
  `'ijepa'`, `'tsjepa'` or `'tjepa'`.

## [0.2.0] - 2026-11-21

Not on PyPI.

### Added

- `TJEPAOD`: a tabular detector trained with the T-JEPA recipe.

## [0.1.0] - 2026-11-20

Not on PyPI.

### Added

- `JEPAOD` for tabular rows and `TSJEPAOD` for time series, with the scores `pred`, `embed` and
  `combined` and the interface of PyOD.
