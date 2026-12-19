# Stability policy

What a user of the library can rely on from one version to the next.

## What is public

- The names in `jepa_od.__all__` and in `jepa_od.metrics.__all__`: the three detector classes, the lists
  of versions, and the evaluation measures.
- The parameters of the three constructors and their defaults, the methods `fit`, `decision_function`,
  `predict`, `predict_proba` and `token_embeddings`, and the fitted attributes `decision_scores_`,
  `threshold_` and `labels_`.
- The names of the scores (`pred`, `embed`, `combined`, `window`, `multiscale`) and of the stable versions
  of `TSJEPAOD`.

Everything else is private and can change in any release: the modules whose name starts with an
underscore, the methods and attributes whose name starts with an underscore, and the layout of a pickled
detector. A detector pickled with one version of the library is not promised to load with another.

## Version numbers

The numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). The library is before
1.0.0, where the rules are:

- A **patch** version (0.11.0 to 0.11.1) fixes errors. It adds nothing and changes no default.
- A **minor** version (0.11 to 0.12) can add features and can change behaviour. Every change a user can
  notice is in the [changelog](changelog.md) under "Changed" or "Removed".
- A public name or parameter is removed or renamed only after one minor version in which using it gave a
  `FutureWarning` that names the replacement.

From 1.0.0 on, a change that breaks public behaviour needs a new major version.

## Scores at a fixed seed

For a fixed `random_state` a detector gives the same scores on the same machine with the same versions
of its requirements. Across versions of the library:

- For the detectors, scores and **stable** versions, a change of the library that alters these scores
  counts as a change of behaviour. It happens only in a minor version and is listed in the changelog.
- Another version of torch or numpy, another device, or another processor can change scores in their
  last digits. The library does not promise identical numbers across them.

## Stable and experimental versions of `TSJEPAOD`

`variant` accepts 43 names, listed in `jepa_od.VARIANTS` and on the page [](variants.md).

- The sixteen names in `jepa_od.STABLE_VARIANTS` are covered by this policy: the name, the constants of
  the recipe and the scores at a fixed seed change only as the sections above say. They are the versions
  that a second, independent copy of the detector (its port to PyOD) has as well, and the two copies
  return the same scores for them.
- The twenty-seven names in `jepa_od.EXPERIMENTAL_VARIANTS` exist only in this package. Their constants and
  scores can change, and a version can be removed, in any minor version, with a line in the changelog
  and without a warning period.

The status is about how firmly a version is kept. It is not a statement about accuracy: [](choosing.md)
has what the benchmarks found. An experimental version becomes stable through a pull request that moves
its name, once its recipe has settled.

## Python versions and requirements

- The library supports the versions of Python that have not reached their end of life and for which
  torch publishes builds: 3.11 to 3.15 today. Support for a version of Python ends in a minor version of
  the library and is listed in the changelog.
- The lowest versions of the requirements are in `pyproject.toml`, and the test suite runs against
  them. A lower bound is raised in a minor version and listed in the changelog.
