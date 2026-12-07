# Releasing jepa-od

The PyPI name of the package is `jepa-od`, the import name `jepa_od`. A version number can be uploaded
once: a file that turns out to be wrong needs a new number.

1. Set `__version__` in `jepa_od/__init__.py`. It is the only place the number is written;
   `pyproject.toml` reads it from there. Update the sentence on the current version in Section 9 of
   `README.md`. The text of the PyPI page is `PYPI_README.md`: it describes the library only (install,
   usage, options) and has to be brought up to date when the interface changes. `README.md`, the report
   of the study, is not part of a release.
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

   Look at what the two files hold. A release holds the library only: the modules of `jepa_od/`,
   `PYPI_README.md`, `LICENSE`, `pyproject.toml` and the metadata that the build writes. No report, no
   results, no benchmark script, no test, nothing of a paper:

   ```bash
   tar -tzf dist/*.tar.gz && unzip -Z1 dist/*.whl
   ```

4. Commit, push, and push a tag `v` + the version. The tag starts the workflow
   `.github/workflows/publish.yml`, which builds the source distribution and the wheel, checks them,
   stops if the tag is not the version of the package, installs the wheel into an empty environment
   and fits a detector there, and uploads both files to PyPI:

   ```bash
   git tag v0.6.3 && git push origin v0.6.3
   ```

   PyPI accepts the upload through a trusted publisher set on the PyPI account (project `jepa-od`,
   owner `kishordgupta`, repository `jepa-od`, workflow `publish.yml`, environment `pypi`), so no token
   is stored anywhere. The wheel holds the package only, and the source distribution the package,
   `PYPI_README.md`, `LICENSE` and `pyproject.toml`. Tests, examples, benchmarks, results and the
   reports stay in the repository (`MANIFEST.in`).
5. Look at the run under Actions on GitHub, then at https://pypi.org/project/jepa-od/, and install the
   new version from PyPI into an empty environment once more.

To upload by hand instead of through the workflow, `uv publish` asks for a username (`__token__`) and a
password (an API token of the PyPI account). Do not write the token into a file of the repository.

A change of the workflow file can be pushed only by a GitHub sign-in that may edit workflows (the
`workflow` scope of `gh`), or made in GitHub's web editor.

What was checked for 0.6.3 (2026-11-30): the wheel was built from the source distribution and installed
with its requirements into a new, empty environment (Python 3.11, PyOD 3.6.9, numpy 2.4, torch 2.15), and
the whole test suite ran there, outside the repository; the syntax of the package was checked under
Python 3.9. No other version of Python, numpy or torch has been tried. 0.6.3 has the code of 0.6.2 and a
new `README.md`, which is the text of the PyPI page.

What was checked for 0.7.0 (2026-12-06): the two files were built from a copy of the tracked files and
their contents listed. The wheel holds the 16 modules of `jepa_od/` and its metadata; the source
distribution holds the same modules, `PYPI_README.md`, `LICENSE`, `pyproject.toml`, `MANIFEST.in` and the
metadata the build writes. Neither holds a report, a result, a benchmark script, a test or a file of a
paper. The wheel was installed with its requirements into a new, empty environment (Python 3.11, PyOD
3.6.9, numpy 2.4, torch 2.15); the usage code of `PYPI_README.md` and the whole test suite (158 tests)
ran there, outside the repository. The syntax of the package was checked under Python 3.9. No other
version of Python, numpy or torch has been tried.
