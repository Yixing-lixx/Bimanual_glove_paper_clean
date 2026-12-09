"""Unit tests of the glove test's plan (glove_console/console.py, O13): the period list, the segments with vented
pauses, the waveforms, their largest slope and the refused settings.
Run: python -m unittest tests.test_glove_test_plan -v"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glove_console import config as C  # noqa: E402
from glove_console import console as CN  # noqa: E402


def params(**kw):
    return {**CN.DEFAULTS, **kw}


class TestPlan(unittest.TestCase):
    def test_periods(self):
        self.assertEqual(CN.parse_periods('4, 2, 1, 0.5'), [4.0, 2.0, 1.0, 0.5])
        self.assertEqual(CN.parse_periods('4，2；1 0.5'), [4.0, 2.0, 1.0, 0.5])
        self.assertEqual(CN.parse_periods(''), [])
        with self.assertRaises(RuntimeError):
            CN.parse_periods('4, x')

    def test_segments(self):
        segs = CN.test_plan(params(test_periods='4, 2, 1, 0.5', test_cycles=3))
        self.assertEqual([(s['period_s'], s['t0'], s['t1']) for s in segs],
                         [(4.0, 0.0, 12.0), (2.0, 14.0, 20.0), (1.0, 22.0, 25.0), (0.5, 27.0, 28.5)])
        self.assertEqual(C.TEST_PAUSE_S, 2.0)
        one = CN.test_plan(params(test_period=4.0, test_cycles=5))
        self.assertEqual([(s['period_s'], s['t0'], s['t1']) for s in one], [(4.0, 0.0, 20.0)])
        self.assertEqual(CN.test_plan(params(test_kind='manual')), [])

    def test_refused(self):
        for kw in ({'test_hi': 120.0}, {'test_lo': 50.0}, {'test_periods': '1, 0.1'}, {'test_cycles': 0},
                   {'test_kind': 'other'}, {'test_kind': 'manual', 'test_hi': 101.0}):
            with self.assertRaises(RuntimeError, msg=kw):
                CN.test_plan(params(**kw))
        CN.test_plan(params(test_hi=100.0))                           # = p_max: allowed

    def test_waves(self):
        ph = np.linspace(0, 1, 401)[:-1]
        sine = np.array([CN.test_wave('sine', x) for x in ph])
        ramp = np.array([CN.test_wave('triangle', x) for x in ph])
        sq = np.array([CN.test_wave('square', x) for x in ph])
        self.assertAlmostEqual(sine[0], 0.0)
        self.assertAlmostEqual(sine[200], 1.0)
        self.assertAlmostEqual(ramp[0], 0.0)
        self.assertAlmostEqual(ramp[200], 1.0)
        self.assertTrue(((sq == 1) == (ph < 0.5)).all())
        self.assertEqual(CN.test_wave('step', 0.7), 1.0)
        for kind, w in (('sine', sine), ('triangle', ramp)):              # largest slope = the numerical one
            num = np.abs(np.diff(10 + 50 * w)).max() / (2.0 / 400)
            self.assertAlmostEqual(CN.max_slope(kind, 10, 60, 2.0), num, delta=0.01 * num)
        self.assertIsNone(CN.max_slope('square', 10, 60, 2.0))


if __name__ == '__main__':
    unittest.main()
