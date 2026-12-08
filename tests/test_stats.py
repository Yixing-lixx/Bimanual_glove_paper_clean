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


    def test_paired_test_descriptive(self):
        # CT13-2: RMSE rows carry the medians and improved counts but no test; RMSE down counts as improved
        import pandas as pd
        d = pd.Series([-0.1, -0.2, 0.05, -0.3])
        q = pd.Series(['p1', 'p1', 'p2', 'p3'])
        r = self.S.paired_test(d, q, -1, test=False)
        self.assertEqual((r['participants_improved'], r['units_improved']), (2, 3))
        self.assertTrue(np.isnan(r['p']) and np.isnan(r['W']) and np.isnan(r['rank_biserial']))
        self.assertAlmostEqual(r['median_unit_diff'], -0.15)
        t = self.S.paired_test(d, q, -1)
        self.assertFalse(np.isnan(t['p']))
        self.assertEqual({k: t[k] for k in ('participants_improved', 'units_improved')},
                         {k: r[k] for k in ('participants_improved', 'units_improved')})


if __name__ == '__main__':
    unittest.main()
