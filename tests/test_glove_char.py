"""Tests of glove_console.glove_char (PO2, CPO2-2a) on synthetic glove tests with a known answer.

The measured pressure is rest + g * (c(t - d) - lo) for a sine command c between lo and hi, sampled at jittered
~33 Hz arrival times; then the delay (cross-correlation and both 50 % crossings) is d, the gain g, the overshoot
relative to the reading at rest (g - 1)(hi - lo), and the reading at rest is rest.

Run:  python tests/test_glove_char.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glove_console import glove_char as G  # noqa: E402


def make_test(folder, lo=0.0, hi=100.0, T=4.0, cycles=5, d=0.13, g=1.08, rest=10.0, stop=None, seed=0):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    dur = T * cycles
    end = dur if stop is None else stop

    def cmd(t):
        t = np.clip(t, 0, None)
        return lo + (hi - lo) * (0.5 - 0.5 * np.cos(2 * np.pi * t / T))

    tc = np.arange(0.004, end, 0.02) + rng.uniform(0, 0.002, int(np.ceil((end - 0.004) / 0.02)))[:len(
        np.arange(0.004, end, 0.02))]
    tm = np.cumsum(rng.uniform(0.026, 0.034, int(end / 0.026) + 10))
    tm = tm[tm < end]
    m = rest + g * (cmd(tm - d) - lo)
    pd.DataFrame({'t': tc, 'mode': 'test', 'u': 0.0, 'p_target': cmd(tc), 'p_cmd': cmd(tc), 'mv': 0,
                  'p_meas': np.nan}).to_csv(folder / 'output.csv', index=False)
    pd.DataFrame({'t': tm, 'seq': np.arange(len(tm)), 'p_meas': m}).to_csv(folder / 'adc.csv', index=False)
    meta = {'glovetest': {'kind': 'sine', 'lo_kpa': lo, 'hi_kpa': hi, 'periods_s': [T], 'cycles': cycles,
                          'segments': [{'period_s': T, 'cycles': cycles, 't0': 0.0, 't1': dur}], 'duration_s': dur,
                          'p_max': hi, 'rate_kpa_s': 150.0, 'max_slope_kpa_s': [np.pi * (hi - lo) / T],
                          'smooth_tau': 0.0, 'adc': {'station_sim': False, 'hz_set': 50.0}},
            'end_reason': 'stopped' if stop else 'done'}
    (folder / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return folder


def test_known_delay_gain_offset():
    with tempfile.TemporaryDirectory() as tmp:
        for hi, d, g, rest in ((100.0, 0.13, 1.08, 10.0), (50.0, 0.09, 1.0, 0.0)):
            f = make_test(Path(tmp) / f'S/001_glovetest_sine_{hi:g}', hi=hi, d=d, g=g, rest=rest)
            row, cyc, data = G.analyse(f, 'S')
            assert row['used'] and row['cycles_used'] == 4 and len(cyc) == 4, row
            assert abs(row['rest_kpa'] - rest) < 0.05, row['rest_kpa']
            assert abs(row['delay_s'] - d) < 0.002, row['delay_s']
            assert row['rate_limited_kpa'] == 0.0
            c = pd.DataFrame(cyc)
            for col in ('onset_delay_s', 'rise_delay_s', 'release_delay_s', 'fall_delay_s'):
                assert (abs(c[col] - d) < 0.003).all(), (col, c[col])
            hyst = g * hi * np.sin(2 * np.pi * d / 4.0)
            assert (abs(c.hyst_mid_kpa - hyst) < 0.01 * hyst).all(), (c.hyst_mid_kpa, hyst)
            assert (abs(c.gain - g) < 0.01 * g).all(), c.gain
            assert (abs(c.overshoot_rest_kpa - (g - 1) * hi) < 0.5).all(), c.overshoot_rest_kpa
            assert (abs(c.overshoot_kpa - (rest + g * hi - hi)) < 0.5).all(), c.overshoot_kpa
            assert (c.trough_rest_kpa.abs() < 0.5).all(), c.trough_rest_kpa
            if rest > 0:                                          # removing the offset removes most of the error
                assert row['rmse_rest_kpa'] < 0.6 * row['rmse_kpa'], (row['rmse_rest_kpa'], row['rmse_kpa'])
            if g == 1.0 and rest == 0.0:                          # pure delay: RMSE of a delayed sine
                w = 2 * np.pi / 4.0
                exp = (hi / 2) * np.sqrt(2 * (1 - np.cos(w * d))) / np.sqrt(2)
                assert abs(row['rmse_kpa'] - exp) < 0.02 * exp, (row['rmse_kpa'], exp)


def test_unfinished_test_not_used():
    with tempfile.TemporaryDirectory() as tmp:
        f = make_test(Path(tmp) / 'S/002_glovetest_sine', stop=2.1)
        row, cyc, data = G.analyse(f, 'S')
        assert not row['used'] and row['excluded'].startswith('ended at 2.') and cyc == [] and data is None, row


def test_longest_above_and_profile():
    t = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    x = np.array([0, 5, 5, 0, 5, 5, 5])
    assert abs(G.longest_above(t, x, 1, 0, 1) - 0.2) < 1e-9          # last sample has no successor: counted to itself
    assert abs(G.longest_above(t, x, 1, 0, 0.35) - 0.2) < 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        f = make_test(Path(tmp) / 'S/001_glovetest_sine', d=0.1, g=1.0, rest=0.0)
        _, _, data = G.analyse(f, 'S')
        p = G.profile([data])
        assert p.cycles.iloc[0] == 4 and abs(p.cmd_kpa.max() - 100) < 0.1
        i = int(np.argmax(p.meas_mean_kpa))
        assert abs(p.t_in_cycle_s.iloc[i] - 2.1) <= 0.02, p.t_in_cycle_s.iloc[i]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
