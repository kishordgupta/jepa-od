"""Configuration of the documentation site (Sphinx). Build it from the root of the repository with

python -m sphinx -W -b html docs docs/_build/html
"""

import jepa_od

project = 'jepa-od'
author = 'Kishor Datta Gupta'
copyright = '2026, Kishor Datta Gupta'
release = version = jepa_od.__version__

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
]
exclude_patterns = ['_build']

html_theme = 'furo'
html_title = f'jepa-od {release}'

# the docstrings state the types in the numpy style, so the signatures show names and defaults only
autodoc_typehints = 'none'
autodoc_member_order = 'bysource'
napoleon_google_docstring = False
napoleon_numpy_docstring = True

myst_heading_anchors = 3
