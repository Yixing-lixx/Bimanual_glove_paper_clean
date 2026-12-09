"""PO2: glove characterisation from the sine glove tests of the control page (decisions CPO2-1, CPO2-2a).

Every NNN_glovetest_* folder of the given sessions is analysed by glove_console.glove_char (metrics: its docstring);
tests that did not run to their end (stopped, E-stop) or are not a single-period sine are listed with the reason and
not used. Amplitude groups: (lo, hi, period) of the command.

Figure inputs (p/figures.py, figure O1): per amplitude, the example test = the used test with the most cycles (the
earliest of a tie); its cycles 2-4 as traces (command ticks and measured samples), and the cycle profile of all
used cycles of the amplitude (mean, min, max of the measured pressure over the cycle; glove_char.profile).

Input:  glove_sessions/<session>/NNN_glovetest_*/ (meta.json, output.csv, adc.csv); not in the repository
Output: results/online/glove_char_tests.csv    one row per glove test, used or not (with the reason)
        results/online/glove_char_cycles.csv   one row per used cycle
        results/online/glove_char.csv          per amplitude: median [min, max] (table O1)
        <BG_OUT>/po2/traces.csv, profile.csv, params.json   inputs of figure O1

Run:  python scripts/po2_glove_char.py                       (every session in glove_sessions/)
      python scripts/po2_glove_char.py 20261209_p2 20261209_p2test2
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from glove_console import config as GC  # noqa: E402
from glove_console import glove_char as G  # noqa: E402

EXAMPLE_CYCLES = (2, 4)            # cycles of the example traces (1-based, inclusive)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('sessions', nargs='*', help='session folder names (default: every session in glove_sessions/)')
    ap.add_argument('--root', default=str(GC.SESSIONS), help='sessions folder')
    a = ap.parse_args()
    root = Path(a.root)
    sessions = a.sessions or sorted(d.name for d in root.iterdir() if d.is_dir())
    tests, cycles, datas = [], [], {}
    for s in sessions:
        for f in sorted((root / s).glob('[0-9][0-9][0-9]_glovetest_*')):
            if not (f / 'adc.csv').exists():
                continue
            row, cyc, data = G.analyse(f, s)
            tests.append(row)
            cycles += cyc
            if data is not None:
                datas[(s, f.name)] = data
    tests, cycles = pd.DataFrame(tests), pd.DataFrame(cycles)
    summ = G.summary(tests, cycles)
    res = C.RESULTS / 'online'
    res.mkdir(parents=True, exist_ok=True)
    tests.to_csv(res / 'glove_char_tests.csv', index=False, float_format='%.6g')
    cycles.to_csv(res / 'glove_char_cycles.csv', index=False, float_format='%.6g')
    summ.to_csv(res / 'glove_char.csv', index=False, float_format='%.6g')

    out = C.step_dir('po2')
    traces, profiles, examples = [], [], []
    u = tests[tests.used]
    for (lo, hi, T), g in u.groupby(['lo_kpa', 'hi_kpa', 'period_s']):
        ex = g.sort_values(['cycles', 'session', 'test'], ascending=[False, True, True]).iloc[0]
        d = datas[(ex.session, ex.test)]
        t0, t1 = (EXAMPLE_CYCLES[0] - 1) * T, EXAMPLE_CYCLES[1] * T
        for sig, t, x in (('command', d['tc'], d['c']), ('measured', d['tm'], d['m'])):
            s = (t >= t0) & (t <= t1)
            traces.append(pd.DataFrame({'lo_kpa': lo, 'hi_kpa': hi, 'session': ex.session, 'test': ex.test,
                                        'signal': sig, 't_s': t[s], 'kpa': x[s]}))
        p = G.profile([datas[(r.session, r.test)] for r in g.itertuples()])
        profiles.append(p.assign(lo_kpa=lo, hi_kpa=hi, tests=len(g)))
        examples.append({'lo_kpa': lo, 'hi_kpa': hi, 'period_s': T, 'session': ex.session, 'test': ex.test,
                         'cycles_shown': list(EXAMPLE_CYCLES), 'profile_tests': [f'{r.session}/{r.test}'
                                                                                for r in g.itertuples()]})
    pd.concat(traces).to_csv(out / 'traces.csv', index=False, float_format='%.6g')
    pd.concat(profiles).to_csv(out / 'profile.csv', index=False, float_format='%.6g')
    json.dump({'sessions': sessions, 'root': str(root), 'rest_s': G.REST_S, 'grid_hz': G.GRID_HZ,
               'max_lag_s': G.MAX_LAG_S, 'profile_hz': G.PROFILE_HZ, 'margin_kpa': G.MARGIN_KPA,
               'example_rule': 'used test with the most cycles, earliest of a tie', 'examples': examples},
              open(out / 'params.json', 'w'), indent=2)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 60)
    print(tests[['session', 'test', 'lo_kpa', 'hi_kpa', 'cycles', 'used', 'excluded', 'm_max_kpa', 'rest_kpa',
                 'delay_s', 'rmse_kpa', 'rmse_rest_kpa', 'adc_hz', 'rate_limited_kpa']].round(3).to_string(index=False))
    show = ['hi_kpa', 'tests', 'cycles', 'rest_kpa', 'delay_s', 'onset_delay_s', 'rise_delay_s', 'release_delay_s',
            'fall_delay_s', 'hyst_mid_kpa', 'peak_kpa',
            'overshoot_kpa', 'overshoot_rest_kpa', 'overshoot_rest_pct', 'trough_rest_kpa', 'gain', 'rmse_kpa',
            'rmse_rest_kpa', 'over_run_s', 'cycles_over_hold']
    print(summ[show].round(3).T.to_string())
    print('written', res / 'glove_char.csv', 'and', out)
    return 0 if len(summ) else 1


if __name__ == '__main__':
    sys.exit(main())
