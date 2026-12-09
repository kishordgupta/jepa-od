# Install

```bash
pip install jepa-od
```

The package needs Python 3.11 or later and installs its requirements:

| requirement | lowest version |
|---|---|
| numpy | 1.24 |
| scikit-learn | 1.3 |
| torch | 2.0 |
| pyod | 3.6.7 |
| tqdm | 4.60 |

A GPU is used when one is available and is not required. `pip` installs the CUDA build of torch on
Linux; for the smaller build without CUDA, install torch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install jepa-od
```

## What is tested

Every change runs the test suite on Linux with Python 3.11, 3.12, 3.13, 3.14 and 3.15 and the newest
requirements, and once with Python 3.11 and the lowest versions of the table above. macOS and Windows run
as well; their result is reported and does not yet decide whether a change passes.

## From source

```bash
git clone https://github.com/kishordgupta/jepa-od
cd jepa-od
pip install -e ".[dev]"
```

`[dev]` adds the tools for the tests, the lint and type checks and this documentation.
[](contributing.md) has the rest.
