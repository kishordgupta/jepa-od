# Security policy

## Supported versions

Fixes are made on the latest release on [PyPI](https://pypi.org/project/jepa-od/). Older versions do not
receive fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use **Report a vulnerability** on the
[Security tab](https://github.com/kishordgupta/jepa-od/security) of the repository, which opens a private
report to the maintainer. If that form is not available, contact the maintainer through the contact
details on <https://github.com/kishordgupta> and give no details in public.

Say which version is affected and how the problem can be reproduced.

## What to know when using the library

- **Pickled detectors run code when they are loaded.** A fitted detector is saved with `pickle` or
  `joblib`, and loading such a file executes what it contains. Load only files that you or someone you
  trust has written.
- The library reads no files and opens no network connections on its own. The scripts of the
  study that download benchmark datasets are on the branch `study` and are not part of the installed package.
