## What this changes

<!-- One or two sentences, and the issue it closes, if any. -->

## Checklist

- [ ] `ruff check .`, `ruff format --check .` and `mypy` pass
- [ ] `python -m pytest` passes, with a test for the change
- [ ] The scores of the existing detectors for a fixed `random_state` are unchanged, or the change is
      listed under "Changed" in `CHANGELOG.md`
- [ ] `CHANGELOG.md` has a line under "Unreleased", if a user can notice the change
- [ ] Docstrings and `docs/` are updated, if the API changed
- [ ] No claim about accuracy without a benchmark on the branch `study` (see CONTRIBUTING.md)
