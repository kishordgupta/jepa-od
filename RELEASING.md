# Releasing jepa-od

The PyPI name of the package is `jepa-od`, the import name `jepa_od`. A version number can be uploaded
once: a file that turns out to be wrong needs a new number.

1. Set `__version__` in `jepa_od/__init__.py`. It is the only place the number is written;
   `pyproject.toml` reads it from there. Add a sentence on the version to the Status section of
   `README.md`, which is the text of the PyPI page.
2. Run the tests:

   ```bash
   python -m pytest tests -q
   ```

3. Build the two files and try the wheel in a new, empty environment, so that only the requirements
   the package lists are installed. A test in the development environment does not show a requirement
   that is missing from `pyproject.toml`: 0.6.1 was uploaded without `tqdm` for that reason.

   ```bash
   rm -rf dist && uv build && uv publish --dry-run
   ```

   ```bash
   uv venv /tmp/jepa-od-clean && uv pip install --python /tmp/jepa-od-clean/bin/python dist/*.whl pytest
   ```

   ```bash
   cp -R tests /tmp/jepa-od-clean/ && cd /tmp/jepa-od-clean && bin/python -m pytest tests -q
   ```

4. Commit, push, and push a tag `v` + the version. The tag starts the workflow
   `.github/workflows/publish.yml`, which builds the source distribution and the wheel, checks them,
   stops if the tag is not the version of the package, installs the wheel into an empty environment
   and fits a detector there, and uploads both files to PyPI:

   ```bash
   git tag v0.6.2 && git push origin v0.6.2
   ```

   PyPI accepts the upload through a trusted publisher set on the PyPI account (project `jepa-od`,
   owner `kishordgupta`, repository `jepa-od`, workflow `publish.yml`, environment `pypi`), so no token
   is stored anywhere. The source distribution holds the package, `tests/` and `examples/`
   (`MANIFEST.in`); the wheel holds the package only.
5. Look at the run under Actions on GitHub, then at https://pypi.org/project/jepa-od/, and install the
   new version from PyPI into an empty environment once more.

To upload by hand instead of through the workflow, `uv publish` asks for a username (`__token__`) and a
password (an API token of the PyPI account). Do not write the token into a file of the repository.

A change of the workflow file can be pushed only by a GitHub sign-in that may edit workflows (the
`workflow` scope of `gh`), or made in GitHub's web editor.

What was checked for 0.6.2 (2026-11-30): the wheel was built from the source distribution and installed
with its requirements into a new, empty environment (Python 3.11, PyOD 3.6.9, numpy 2.4, torch 2.15), and
the whole test suite ran there, outside the repository. For 0.6.1 the same tests had passed against the
wheel in the development environment, which had `tqdm`; the syntax of the package was checked under
Python 3.9. No other version of Python, numpy or torch has been tried.
