"""The public names of the package and the lists of the versions of TSJEPAOD."""

import importlib
import pathlib
import re
import unittest

import numpy as np

import jepa_od
from jepa_od import EXPERIMENTAL_VARIANTS, STABLE_VARIANTS, TSJEPAOD, VARIANTS


class TestPublicAPI(unittest.TestCase):
    def test_all_names_exist(self):
        for name in jepa_od.__all__:
            self.assertTrue(hasattr(jepa_od, name), name)
        metrics = importlib.import_module('jepa_od.metrics')
        for name in metrics.__all__:
            self.assertTrue(hasattr(metrics, name), name)

    def test_version_is_a_release_number(self):
        self.assertRegex(jepa_od.__version__, r'^\d+\.\d+\.\d+$')

    def test_typed_marker_is_in_the_package(self):
        self.assertTrue((pathlib.Path(jepa_od.__file__).parent / 'py.typed').is_file())


class TestVariantLists(unittest.TestCase):
    def test_every_version_is_in_exactly_one_list(self):
        self.assertEqual(len(VARIANTS), 37)
        self.assertEqual(len(set(VARIANTS)), len(VARIANTS))
        self.assertEqual(set(STABLE_VARIANTS) | set(EXPERIMENTAL_VARIANTS), set(VARIANTS))
        self.assertFalse(set(STABLE_VARIANTS) & set(EXPERIMENTAL_VARIANTS))
        self.assertEqual(len(STABLE_VARIANTS), 16)

    def test_the_default_version_is_stable(self):
        self.assertIn(TSJEPAOD().variant, STABLE_VARIANTS)

    def test_the_lists_keep_the_order_the_versions_were_added_in(self):
        self.assertEqual(STABLE_VARIANTS + EXPERIMENTAL_VARIANTS, VARIANTS)

    def test_the_class_docstring_names_every_version(self):
        for name in VARIANTS:
            self.assertIsNotNone(re.search(r"'%s'" % name, TSJEPAOD.__doc__), name)

    def test_an_unknown_version_is_refused_at_fit(self):
        with self.assertRaises(ValueError):
            TSJEPAOD(variant='no_such_version').fit(np.zeros((300, 1)))


if __name__ == '__main__':
    unittest.main()
