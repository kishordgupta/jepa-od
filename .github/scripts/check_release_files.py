"""Check that the release files hold the library only.

    python .github/scripts/check_release_files.py dist

A release has the package ``jepa_od/``, ``README.md`` (the page of the library and the text of the
PyPI page), ``LICENSE`` and the files of the build. The tests, the documentation pages and the
example do not belong in it, and neither does anything of the study, which is on the branch
``study``. The script lists every file of the source distribution and of the wheel in the folder
and exits with 1 if one of them is not expected.
"""

import pathlib
import re
import sys
import tarfile
import zipfile

PACKAGE = r'jepa_od/[A-Za-z0-9_]+\.py|jepa_od/py\.typed'
SDIST = re.compile(
    rf'^({PACKAGE}|jepa_od\.egg-info/[^/]+|README\.md|LICENSE|MANIFEST\.in|pyproject\.toml|setup\.cfg|PKG-INFO)$'
)
WHEEL = re.compile(rf'^({PACKAGE}|jepa_od-[^/]+\.dist-info/.+)$')


def members(path):
    if path.name.endswith('.tar.gz'):
        with tarfile.open(path) as archive:
            # the files of a source distribution are inside one folder, <name>-<version>/
            return [m.name.split('/', 1)[1] for m in archive.getmembers() if m.isfile() and '/' in m.name]
    with zipfile.ZipFile(path) as archive:
        return [name for name in archive.namelist() if not name.endswith('/')]


def main(folder):
    files = sorted(pathlib.Path(folder).glob('*.tar.gz')) + sorted(pathlib.Path(folder).glob('*.whl'))
    if len(files) != 2:
        print(f'expected one source distribution and one wheel in {folder}, found {[f.name for f in files]}')
        return 1
    unexpected = 0
    for path in files:
        allowed = SDIST if path.name.endswith('.tar.gz') else WHEEL
        names = members(path)
        print(f'{path.name}: {len(names)} files')
        for name in names:
            ok = bool(allowed.match(name))
            unexpected += not ok
            print(('    ' if ok else '  UNEXPECTED  ') + name)
        if 'jepa_od/__init__.py' not in names:
            print('  MISSING  jepa_od/__init__.py')
            unexpected += 1
    print('the release files hold the library only' if not unexpected else f'{unexpected} problems')
    return 1 if unexpected else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'dist'))
