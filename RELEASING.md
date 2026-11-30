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

3. Commit, push, and push a tag `v` + the version. The tag starts the workflow
   `.github/workflows/publish.yml`, which builds the source distribution and the wheel, checks them,
   stops if the tag is not the version of the package, and uploads both files to PyPI:

   ```bash
   git tag v0.6.1 && git push origin v0.6.1
   ```

   PyPI accepts the upload through a trusted publisher set on the PyPI account (project `jepa-od`,
   owner `kishordgupta`, repository `jepa-od`, workflow `publish.yml`, environment `pypi`), so no token
   is stored anywhere. The source distribution holds the package, `tests/` and `examples/`
   (`MANIFEST.in`); the wheel holds the package only.
4. Look at the run under Actions on GitHub, then at https://pypi.org/project/jepa-od/.

To build and check the files on a machine before tagging:

```bash
rm -rf dist && uv build && uv publish --dry-run
```

To upload by hand instead of through the workflow, `uv publish` asks for a username (`__token__`) and a
password (an API token of the PyPI account). Do not write the token into a file of the repository.

A change of the workflow file can be pushed only by a GitHub sign-in that may edit workflows (the
`workflow` scope of `gh`), or made in GitHub's web editor.

What was checked for 0.6.1 (2026-11-29): the wheel was built from the source distribution and installed
into an empty folder; the tests ran against that copy, outside the repository, with PyOD 3.6.8 and with
the source of PyOD 3.6.9 (138 passed each time; Python 3.11, numpy 2.4, torch 2.15); the three tests of
the input check were added after that and pass against the final wheel, whose package files are the
same; the syntax of the package was checked under Python 3.9; `uv publish --dry-run` accepted both files.
No install from PyPI itself has been tried, and no other version of Python, numpy or torch.
