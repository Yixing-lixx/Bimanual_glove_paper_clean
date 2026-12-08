"""Unit tests of the S3 / S4 signal processing (bgclean.preprocess, bgclean.hand).

Run:  python -m unittest discover -s tests -v
The causality test uses one real trial from <BG_OUT>/s1 if it exists (skipped otherwise).
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bgclean import config as C  # noqa: E402
from bgclean import hand as H  # noqa: E402
from bgclean import preprocess as PP  # noqa: E402


class TestSavitzkyGolay(unittest.TestCase):
    def test_coefficients(self):
        np.testing.assert_allclose(PP.sg_coeffs(), [0.05, -0.15, 0.15, 0.95], atol=1e-12)

    def test_exact_on_quadratics(self):
        t = np.arange(40, dtype=float)
        x = 2.0 + 0.5 * t - 0.03 * t ** 2
        np.testing.assert_allclose(PP.sg_smooth(x)[3:], x[3:], atol=1e-9)

    def test_derivative_of_a_line(self):
        x = 3.0 + 0.2 * np.arange(30)
        d = PP.ddt(x)
        self.assertEqual(d[0], 0.0)
        np.testing.assert_allclose(d[4:], 0.2 * PP.FPS, atol=1e-9)

    def test_ema_tau(self):
        x = np.r_[np.zeros(1), np.ones(300)]
        e = PP.ema_tau(x, 1.0)
        a = 1 - np.exp(-1 / 30)
        self.assertAlmostEqual(e[1], a)
        self.assertAlmostEqual(e[30], 1 - (1 - a) ** 30)     # 1 s after the step: 1 - 1/e
        self.assertAlmostEqual(e[30], 1 - np.exp(-1), places=10)


class TestHampel(unittest.TestCase):
    def setUp(self):
        self.x = np.sin(np.arange(60) / 5.0)[:, None] + 0.01 * np.random.default_rng(0).normal(size=(60, 1))

    def test_trailing_replaces_a_spike_with_the_past_median(self):
        x = self.x.copy()
        x[30] += 5
        out = PP.causal_hampel(x)
        win = x[16:31, 0]
        self.assertAlmostEqual(out[30, 0], np.median(win))
        np.testing.assert_array_equal(out[:30], PP.causal_hampel(self.x)[:30])

    def test_trailing_ignores_the_future(self):
        x = self.x.copy()
        y = x.copy()
        y[40:] += 10
        np.testing.assert_array_equal(PP.causal_hampel(x)[:40], PP.causal_hampel(y)[:40])

    def test_centred_replaces_a_spike_and_truncates_at_edges(self):
        x = self.x.copy()
        x[30] += 5
        x[0] -= 5
        out = PP.centred_hampel(x)
        self.assertAlmostEqual(out[30, 0], np.median(x[23:38, 0]))
        self.assertAlmostEqual(out[0, 0], np.median(x[0:8, 0]))

    def test_constant_window_keeps_values(self):
        x = np.ones((20, 3))
        np.testing.assert_array_equal(PP.causal_hampel(x), x)
        np.testing.assert_array_equal(PP.centred_hampel(x), x)


class TestEMA(unittest.TestCase):
    def test_causal_ema(self):
        x = np.array([2.0, 0.0, 0.0, 4.0])
        np.testing.assert_allclose(PP.causal_ema(x), [2.0, 1.0, 0.5, 2.25])

    def test_fb_ema_is_zero_phase(self):
        x = np.zeros(101)
        x[50] = 1.0
        y = PP.fb_ema(x)
        np.testing.assert_allclose(y[50 - 20:50], y[51:51 + 20][::-1], rtol=1e-9, atol=1e-15)
        self.assertEqual(int(np.argmax(y)), 50)

    def test_fb_ema_keeps_constants_and_matches_the_noise_gain(self):
        np.testing.assert_allclose(PP.fb_ema(np.full(50, 3.0)), 3.0)
        e = np.random.default_rng(0).normal(size=200000)
        self.assertAlmostEqual(PP.fb_ema(e).var() / e.var(), PP.fb_ema_noise_gain(), delta=0.003)
        self.assertAlmostEqual(PP.fb_ema_noise_gain(), 0.0625 * 1.25 / 0.75 ** 3)


class TestFill(unittest.TestCase):
    def test_causal_fill_and_offline_interpolation(self):
        pix = np.zeros((6, 2, 1, 1))
        pix[:, 0, 0, 0] = [0, 2, 0, 0, 8, 0]
        det = np.zeros((6, 2), bool)
        det[[1, 4], 0] = True
        np.testing.assert_array_equal(PP.causal_fill(pix, det)[:, 0, 0, 0], [2, 2, 2, 2, 8, 8])
        np.testing.assert_array_equal(PP.interpolate_missing(pix, det)[:, 0, 0, 0], [2, 2, 4, 6, 8, 8])
        np.testing.assert_array_equal(PP.causal_fill(pix, det)[:, 1], 0)


class TestHand(unittest.TestCase):
    def test_straight_finger_is_180_degrees(self):
        P = np.zeros((1, 21, 3))
        for chain in H.CHAINS:
            d = np.array([np.cos(chain[1]), np.sin(chain[1]), 0.0])
            for k, j in enumerate(chain[1:], 1):
                P[0, j] = k * d
        np.testing.assert_allclose(H.joint_angles(P), 180.0, atol=1e-6)

    def test_hand_frame_is_orthonormal(self):
        P = np.random.default_rng(1).normal(size=(10, 21, 3))
        R = H.hand_frame(P)
        np.testing.assert_allclose(R @ R.transpose(0, 2, 1), np.broadcast_to(np.eye(3), (10, 3, 3)), atol=1e-9)


class TestCausality(unittest.TestCase):
    """Cutting a trial after frame t leaves the causal path of frames < t unchanged (bit for bit), once both hands
    have been detected (frames before the first detection are back-filled from it, by definition)."""

    def test_truncation(self):
        f = C.out_root() / 's1' / 'p3_bp_01.npz'
        if not f.exists():
            self.skipTest('no S1 output')
        z = np.load(f)
        pix = PP.to_pixels(z['raw'], int(z['width']), int(z['height']))
        det = z['detected']
        full = PP.causal_preprocess(pix, det)
        dfull, efull = PP.ddt(full), PP.ema_tau(full, 1.0)
        t0 = max(int(np.argmax(det[:, h])) for h in (0, 1))
        for t in range(t0 + 1, len(pix), 7):
            part = PP.causal_preprocess(pix[:t], det[:t])
            np.testing.assert_array_equal(part, full[:t])
            np.testing.assert_array_equal(PP.ddt(part), dfull[:t])
            np.testing.assert_array_equal(PP.ema_tau(part, 1.0), efull[:t])


if __name__ == '__main__':
    unittest.main()


class TestFeatureCausality(unittest.TestCase):
    """The S5 feature parts of frames < t do not change when the trial is cut after frame t."""

    def test_truncation(self):
        f = C.out_root() / 's3' / 'p3_bp_01.npz'
        if not f.exists():
            self.skipTest('no S3 output')
        from bgclean import features as F
        z = np.load(f)
        P, W = z['P'], int(z['width'])
        for c in (0, 1):
            full = F.trial_parts(P, c, W)
            for t in (20, 57, 101):
                part = F.trial_parts(P[:t], c, W)
                for k in F.PART_KEYS:
                    np.testing.assert_array_equal(part[k], full[k][:t], err_msg=f'{k} c={c} t={t}')
            st = F.StateTransform().fit([full])
            x = st.transform(full)['x']
            # matrix products (PCA) of arrays of different length may differ in the last bit (BLAS blocking)
            np.testing.assert_allclose(st.transform({k: v[:57] for k, v in full.items()})['x'], x[:57], rtol=0,
                                       atol=1e-10)
