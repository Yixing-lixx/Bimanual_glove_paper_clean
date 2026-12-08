"""Tests of the S9 target-candidate helpers (DTW, consistency).

Run:  python -m unittest tests.test_targets
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bgclean import targets as TG  # noqa: E402


class TestDTW(unittest.TestCase):
    def test_matches_double_loop(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            A = np.cumsum(rng.normal(size=(rng.integers(30, 150), 6)), 0)
            B = np.cumsum(rng.normal(size=(rng.integers(30, 150), 6)), 0)
            p1, c1 = TG.dtw(A, B)
            p2, c2 = TG.dtw_reference(A, B)
            self.assertEqual(p1, p2)
            self.assertAlmostEqual(c1, c2, delta=1e-9 * abs(c2))

    def test_identity_path(self):
        A = np.random.default_rng(2).normal(size=(50, 3))
        path, cost = TG.dtw(A, A)
        self.assertEqual(path, [(i, i) for i in range(50)])
        self.assertEqual(cost, 0.0)

    def test_consistency_perfect(self):
        a = np.tile(np.sin(np.linspace(0, 3, 40))[None, :, None], (5, 1, 2))
        np.testing.assert_allclose(TG.consistency(a), 1.0)


if __name__ == '__main__':
    unittest.main()
