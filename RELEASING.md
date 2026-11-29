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

3. Build the source distribution and the wheel into `dist/`:

   ```bash
   rm -rf dist && uv build
   ```

   (`python -m build` does the same.) The source distribution holds the package, `tests/` and
   `examples/` (`MANIFEST.in`); the wheel holds the package only.
4. Check the two files without uploading:

   ```bash
   uv publish --dry-run
   ```

5. Upload. The command asks for a username and a password: the username is `__token__`, the password
   is an API token of the PyPI account (Account settings, API tokens). Do not write the token into a
   file of the repository.

   ```bash
   uv publish
   ```

   To rehearse on TestPyPI first, with a token of a TestPyPI account:

   ```bash
   uv publish --publish-url https://test.pypi.org/legacy/
   ```

6. Tag the commit that was uploaded, with the number of the version:

   ```bash
   git tag v0.6.1 && git push origin v0.6.1
   ```

What was checked for 0.6.1 (2026-11-29): the wheel was built from the source distribution and installed
into an empty folder; the tests ran against that copy, outside the repository, with PyOD 3.6.8 and with
the source of PyOD 3.6.9 (138 passed each time; Python 3.11, numpy 2.4, torch 2.15); the three tests of
the input check were added after that and pass against the final wheel, whose package files are the
same; the syntax of the package was checked under Python 3.9; `uv publish --dry-run` accepted both files.
No install from PyPI itself has been tried, and no other version of Python, numpy or torch.
