"""Tests of the Direct-LSTM baseline (S7): parameter count and causality.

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


if __name__ == '__main__':
    unittest.main()
