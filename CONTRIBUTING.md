# Contributing

Bug reports, questions and pull requests are welcome. This page says how the repository is laid out,
how to set it up and what a change needs before it can be merged.

## Layout

| path | what it holds |
|---|---|
| `jepa_od/` | the library. Modules whose name starts with `_` are private |
| `tests/` | the test suite |
| `docs/` | the pages of the documentation site |
| `examples/` | a runnable example |

The benchmark study behind the library, with its scripts, results and reports, is on the branch
[`study`](https://github.com/kishordgupta/jepa-od/tree/study). That branch is a record: it is not merged into `main`, and `main` is not merged
into it.

## Set up

Python 3.11 or later.

```bash
git clone https://github.com/kishordgupta/jepa-od
cd jepa-od
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

`pre-commit install` makes the lint, format and type checks run before each commit.

## Checks

The same commands run on GitHub for every pull request (`.github/workflows/ci.yml`).

```bash
ruff check .                 # lint
ruff format .                # format
mypy                         # types of the package
python -m pytest             # the whole test suite, about 8 minutes on a laptop
python -m sphinx -W -b html docs docs/_build/html    # the documentation; a warning is an error
```

One test file is enough while working on one module, for example `python -m pytest tests/test_metrics.py`.

## What a change needs

- **Tests.** A fix comes with a test that fails without it. A new option or detector comes with tests of
  its behaviour, and of `sklearn.clone`, pickling and a fixed `random_state` giving the same scores twice.
- **No silent change of scores.** For a fixed `random_state` the scores of the existing detectors must
  stay the same, unless the change is meant to alter them. Then say so in the pull request and list it
  under "Changed" in `CHANGELOG.md`.
- **A line in `CHANGELOG.md`** under "Unreleased", for anything a user of the library can notice.
- **Docstrings** in the numpy style the package uses. The API pages are built from them.

### A new JEPA version for `TSJEPAOD`

To see first how a version does against the stored results of the others on TSB-AD, follow
[Benchmark your own JEPA variant](https://kishordgupta.github.io/jepa-od/benchmark.html). For the pull request:

1. Write the recipe from its paper in one of the `jepa_od/_recipes*.py` modules, and its network, if it
   needs one, in one of the `jepa_od/_variant_nets*.py` modules. Name the paper and every constant the
   paper leaves open in the docstring.
2. Register it in `RECIPES` and describe it in the docstring of `TSJEPAOD`.
3. It starts as an experimental version: do not add it to `STABLE_VARIANTS` in `jepa_od/ts_jepa.py`.
   The [stability policy](https://github.com/kishordgupta/jepa-od/blob/main/docs/stability.md) says what that means.
4. Add it to the table of [docs/variants.md](https://github.com/kishordgupta/jepa-od/blob/main/docs/variants.md) and to the tests that run over every
   version.

### Claims about accuracy

The library makes no claim about a detector that the study has not tested. A statement such as "version X
is better on data of kind Y" needs a benchmark on the branch `study` whose comparisons and tests were
written down and committed before the runs, as the plans in `results/*_plan.md` there are. Anything else is
reported as exploratory.

## Releases

[RELEASING.md](https://github.com/kishordgupta/jepa-od/blob/main/RELEASING.md) has the steps. A release holds the library only.

## Conduct and security

The [code of conduct](https://github.com/kishordgupta/jepa-od/blob/main/CODE_OF_CONDUCT.md) applies to every space of the project. Report a security
problem as [SECURITY.md](https://github.com/kishordgupta/jepa-od/blob/main/SECURITY.md) describes, not in a public issue.
