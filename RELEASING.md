# Releasing jepa-od

The PyPI name of the package is `jepa-od`, the import name `jepa_od`.

1. Set `__version__` in `jepa_od/__init__.py`. It is the only place the number of the package is
   written; `pyproject.toml` reads it from there. Then, for the same version:

   - in `CHANGELOG.md`, turn the section "Unreleased" into a section of the version with today's date and
     start a new, empty "Unreleased". The workflow stops if the version has no section, and the section
     becomes the text of the GitHub release;
   - in `CITATION.cff`, set `version` and `date-released`;
   - bring `README.md` up to date if the interface changed. It is the page of the library and the text
     of the PyPI page, so it describes the library only. The study is on the branch `study` and is not part of a
     release.
2. Merge the change into `main` through a pull request, or push it, and wait for the workflow `CI` to
   pass there (`.github/workflows/ci.yml`): lint, types, the tests on Python 3.11 to 3.15 and with the
   oldest requirements, the build of the release files and of the documentation.
3. To see the release files before the tag, build them and list what they hold. A release holds the
   library only: the modules of `jepa_od/`, `README.md`, `LICENSE`, `pyproject.toml` and the metadata that
   the build writes. No report, no result, no benchmark script, no test, nothing of a paper:

   ```bash
   rm -rf dist && python -m build && python .github/scripts/check_release_files.py dist
   ```

   The workflows run the same script, and they install the wheel into a new, empty environment, so that
   only the requirements the package lists are there. A test in the development environment does not
   show a requirement that is missing from `pyproject.toml`: 0.6.1 was uploaded without `tqdm` for that
   reason.
4. Push a tag `v` + the version. The tag starts the workflow `.github/workflows/publish.yml`, which
   builds the source distribution and the wheel, stops if the tag is not the version of the package or
   if `CHANGELOG.md` has no section for it, checks that the files hold the library only, installs the
   wheel into an empty environment, runs the test suite on that wheel, uploads both files to PyPI and
   creates the GitHub release with the notes from `CHANGELOG.md`:

   ```bash
   git tag v0.8.0 && git push origin v0.8.0
   ```

   PyPI accepts the upload through a trusted publisher set on the PyPI account (project `jepa-od`,
   owner `kishordgupta`, repository `jepa-od`, workflow `publish.yml`, environment `pypi`), so no token
   is stored anywhere.
5. Look at the run under Actions on GitHub, then at https://pypi.org/project/jepa-od/ and at the
   releases of the repository, and install the new version from PyPI into an empty environment once
   more.

A version number can be uploaded once: a file that turns out to be wrong needs a new number. A version
that should no longer be installed is yanked on PyPI, with a reason, and marked `[YANKED]` in
`CHANGELOG.md`.

To upload by hand instead of through the workflow, `uv publish` asks for a username (`__token__`) and a
password (an API token of the PyPI account). Do not write the token into a file of the repository.

A change of a workflow file can be pushed only by a GitHub sign-in that may edit workflows (the
`workflow` scope of `gh`), or made in GitHub's web editor.

## Earlier releases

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

Up to 0.7.0 the text of the PyPI page was a file of its own, `PYPI_README.md`, and `README.md` was the report
of the study. Since then `README.md` is the page of the library, and the study with its report is on the
branch `study`.
