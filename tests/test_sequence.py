"""Tests of the Direct-LSTM baseline (S7): parameter count and causality; the online stream (O1.a) = the whole trial.

Run:  python -m unittest tests.test_sequence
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


class TestLSTM(unittest.TestCase):
    def test_parameters_and_causality(self):
        import torch
        from bgclean import sequence as SQ
        torch.manual_seed(0)
        m = SQ.build_lstm(68)
        self.assertEqual(SQ.n_params(m), SQ.N_PARAMS)
        x = np.random.default_rng(3).normal(size=(120, 68)).astype(np.float32)
        trunc, stream = load_script('s7_lstm').causality_check(m, x)
        self.assertLess(trunc, 1e-5)
        self.assertLess(stream, 1e-5)

    def test_stream_equals_whole_trial(self):
        """bgclean.sequence.Stream, one frame at a time from a zero state, = predict_unit on the whole trial
        (3 runs averaged, with the standardisation and the scale s)."""
        import torch
        from bgclean import sequence as SQ
        rng = np.random.default_rng(5)
        runs = []
        for r in range(3):
            torch.manual_seed(r)
            m = SQ.build_lstm(68)
            runs.append({'participant': 'p2', 'seed': r, 'n_star': 25, 'state': SQ.state_numpy(m),
                         'xm': rng.normal(size=68).astype(np.float32), 'xs': rng.uniform(.5, 2, 68).astype(np.float32),
                         'ym': 1.4, 'ys': 0.4})
        lstm = {'runs': runs, 's': 97.0, 'dev': 'cpu'}
        q = rng.normal(scale=50, size=(150, 68))
        whole = SQ.predict_unit(lstm, [q])[0]
        st = SQ.Stream(lstm)
        frames = np.array([st.step(q[t]) for t in range(len(q))])
        self.assertLess(float(np.abs(frames - whole).max()), 1e-5)
        st2 = SQ.Stream(lstm)                                        # a new trial starts from zero again
        self.assertEqual(st2.step(q[0]), frames[0])


if __name__ == '__main__':
    unittest.main()
