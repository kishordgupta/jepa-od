"""JEPA-OD: Joint-Embedding Predictive Architectures for outlier detection.

* :class:`jepa_od.JEPAOD`   -- tabular detector (PyOD BaseDeepLearningDetector)
* :class:`jepa_od.TJEPAOD`  -- tabular detector trained with the T-JEPA recipe
* :class:`jepa_od.TSJEPAOD` -- time-series detector (PyOD time-series API);
  ``variant`` selects the JEPA version (LeJEPA, I-JEPA, TS-JEPA, T-JEPA and thirty-seven more)
* :mod:`jepa_od.metrics`    -- the nine evaluation measures of the TSB-AD benchmark for a score vector
* ``VARIANTS``, ``STABLE_VARIANTS``, ``EXPERIMENTAL_VARIANTS`` -- the names ``variant`` accepts

Where a docstring of the package names ``REPORT.md`` or a script in ``benchmarks/``, it means a file of the
benchmark study, which is on the branch ``study`` of the repository and not in the installed package.
"""

from .jepa import JEPAOD
from .tjepa import TJEPAOD
from .ts_jepa import EXPERIMENTAL_VARIANTS, STABLE_VARIANTS, TSJEPAOD, VARIANTS

__all__ = ['EXPERIMENTAL_VARIANTS', 'JEPAOD', 'STABLE_VARIANTS', 'TJEPAOD', 'TSJEPAOD', 'VARIANTS']
__version__ = '0.10.0'
