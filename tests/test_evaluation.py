"""Unit tests of the tempo perturbations (bgclean.evaluation). Run: python -m unittest discover -s tests -v"""

import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bgclean import evaluation as EV  # noqa: E402
from bgclean import preprocess as PP  # noqa: E402


class TestWarps(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(EV.warp_map(57, 'none', rng), np.arange(57))
        x = rng.normal(size=(57, 2, 21, 3))
        np.testing.assert_array_equal(EV.apply_warp(x, EV.warp_map(57, 'none', rng)), x)

    def test_lengths_and_ranges(self):
        rng = np.random.default_rng(1)
        for T in (61, 100, 132, 374):
            g = EV.warp_map(T, 'global', rng)
            self.assertEqual(len(g), round(1.5 * T))
            self.assertEqual((g[0], g[-1]), (0.0, T - 1.0))
            w = int(0.25 * T)
            for _ in range(50):
                loc = EV.warp_map(T, 'local', rng)
                self.assertEqual(len(loc), T - w + round(2.5 * w))
                a = int(np.flatnonzero(np.diff(loc) < 1 - 1e-9)[0])
                self.assertTrue(int(0.15 * T) <= a <= int(0.85 * T) - w - 1)
                pa = EV.warp_map(T, 'pause', rng)
                self.assertEqual(len(pa), T + 21)
                p = int(pa[np.flatnonzero(np.diff(pa) == 0)[0]])
                self.assertTrue(int(0.3 * T) <= p <= int(0.7 * T) - 1)
                self.assertTrue(np.all(np.diff(loc) > 0) and np.all(np.diff(pa) >= 0))

    def test_linear_interpolation(self):
        x = np.array([0.0, 10.0, 20.0])
        np.testing.assert_allclose(EV.apply_warp(x[:, None], np.array([0.25, 1.5, 2.0]))[:, 0], [2.5, 15.0, 20.0])

    def test_reproducible_per_unit_and_seed_string(self):
        a = EV.unit_warp_maps('p3', 'bp', 'L', [90, 120, 101])
        b = EV.unit_warp_maps('p3', 'bp', 'L', [90, 120, 101])
        for u, v in zip(a, b):
            for w in EV.TEMPOS:
                np.testing.assert_array_equal(u[w], v[w])
        self.assertEqual(EV.unit_seed('p3', 'bp', 'L'), zlib.crc32(b'p3|bp|cL') % 2 ** 31)

    def test_missing_after_warp(self):
        pix = np.ones((10, 2, 21, 3))
        det = np.ones((10, 2), bool)
        det[4, 1] = False
        pix[4, 1] = 0
        src = np.array([3.0, 3.5, 4.0, 4.5, 5.0])
        P, wdet, y = EV.warp_trial(pix, det, np.arange(10.0), src)
        np.testing.assert_array_equal(wdet[:, 1], [True, False, False, False, True])
        np.testing.assert_allclose(y, src)
        np.testing.assert_array_equal(P, PP.causal_preprocess(EV.apply_warp(pix, src) * wdet[:, :, None, None], wdet))


if __name__ == '__main__':
    unittest.main()
