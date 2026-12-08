"""Tests of the S10 statistics helpers (Holm, rank-biserial).

Run:  python -m unittest tests.test_stats
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestStats(unittest.TestCase):
    def setUp(self):
        self.S = load_script('s10_stats')

    def test_holm(self):
        np.testing.assert_allclose(self.S.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])
        self.assertEqual(self.S.holm([0.5, 0.6]), [1.0, 1.0])

    def test_rank_biserial(self):
        self.assertEqual(self.S.rank_biserial(np.array([1.0, 2.0, 3.0])), 1.0)
        self.assertEqual(self.S.rank_biserial(np.array([-1.0, -2.0])), -1.0)
        self.assertAlmostEqual(self.S.rank_biserial(np.array([1.0, -2.0, 3.0, 0.0])), (1 + 3 - 2) / 6)


if __name__ == '__main__':
    unittest.main()
