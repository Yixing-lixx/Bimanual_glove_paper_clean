"""Checks of the online console (O1, O3): its safety behaviour with a simulated station, and online = offline.

    safety     the output stage and safety mechanisms of console.py (copied from the old console, CO1-1), run in real
               time against a simulated station (regulator.SimRegulator, first-order lag 0.12 s): pressure cap
               min(p_max, 200 kPa), rate limit 150 kPa/s, E-STOP latched until reset, browser heartbeat 2 s, measured
               over-pressure for 0.3 s, serial link lost, station silent for 2 s, STANDALONE blocks pressurising,
               both hands lost (hold / zero), maximum trial duration, errors of the output and policy threads, and no
               station path in the collect page. Sessions go to a temporary folder (GLOVE_SESSIONS).
    parts      per-frame feature parts (online.Parts on online.Keypoints) = bgclean's batch parts of S5, bit for bit,
               on the S1 landmarks of the given trials, both choices of c.
    policies   per-frame policies (online.Policy, every frame predicted) = the stored S7 leave-one-trial-out
               predictions (out/s7/pred, float32), for the given units and folds; criterion <= 1e-6.

Output: <BG_OUT>/online_check/<check>.csv (one row per item; not committed)

Run:  python -m glove_console.check_online safety
      python -m glove_console.check_online parts p3_bp_02 p9_bp_04
      python -m glove_console.check_online policies p2_bp_cL --folds 0 14
"""

import argparse
import os
import sys
import tempfile
import time
import warnings

import numpy as np

if __name__ == '__main__' and 'GLOVE_SESSIONS' not in os.environ and len(sys.argv) > 1 and sys.argv[1] == 'safety':
    os.environ['GLOVE_SESSIONS'] = tempfile.mkdtemp(prefix='glove_sessions_check_')

from bgclean import config as BC  # noqa: E402
from glove_console import config as C  # noqa: E402

TOL = 1e-6


def out_dir():
    d = BC.out_root() / 'online_check'
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# safety
# ---------------------------------------------------------------------------

def _sim_class():
    from glove_console.regulator import SimRegulator

    class CheckSim(SimRegulator):
        """SimRegulator whose measured pressure can be biased (over-pressure) and whose replies can stop (silent)."""
        bias, silent = 0.0, False

        def _plant(self):
            rng = np.random.default_rng(0)
            while self.alive:
                target = 0.0 if self.mv is None else max(C.mv_to_kpa(self.mv), 0.0)
                self._p += (target - self._p) * (1 - np.exp(-0.01 / 0.12))
                if not self.silent:
                    self.measured, self.measured_t = self._p + self.bias + rng.normal(0, 0.3), time.time()
                    self.last_rx = self.measured_t
                time.sleep(0.01)
    return CheckSim


def _console(role='control'):
    from glove_console.console import Console
    c = Console(role)
    return c


def _attach(c, **kw):
    reg = _sim_class()(log=c.log)
    for k, v in kw.items():
        setattr(reg, k, v)
    with c.lock:
        c.reg, c.out_on, c.last_mv = reg, False, None
    return reg


def _wait(cond, timeout, beat=None, seen=False):
    """Wait until cond() or timeout (s); beat: keep the browser heartbeat alive meanwhile (and, with seen, the
    time both hands were last seen). Returns the time waited, None on timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if beat is not None:
            beat.heartbeat = time.time()
            if seen:
                beat.last_seen = time.time()
        if cond():
            return time.time() - t0
        time.sleep(0.01)
    return None


def _cmds(c, after):
    with c.lock:
        return [(s['t'], s['p_cmd'], s['p_target']) for s in c.samples if s['seq'] > after]


def _seq(c):
    with c.lock:
        return c.sample_seq


def _test(c, kind='step', level=1.0, duration=0.0, **p):
    c.set_params({'test_kind': kind, 'test_level': level, 'test_duration': duration, **p})
    c.test_start()


def _end(c):
    """Stop whatever runs and wait until idle (or estop); reset an E-STOP."""
    c.stop('check')
    _wait(lambda: c.mode in ('idle', 'estop'), 10, beat=c)
    if c.mode == 'estop':
        c.reset_estop()


def _fake_trial(c, u, lost_action, max_s=60.0, lost_ms=500):
    """A control trial as the output stage sees it (no camera, no model): command u, hands last seen now."""
    c.set_params({'lost_action': lost_action, 'max_s': max_s, 'lost_ms': lost_ms, 'p_max': 100.0, 'p_min': 0.0})
    now = time.time()
    with c.lock:
        c.trial = {'n': 0, 'method': 'check', 'output': True, 'rec': None, 'frames': 0, 'enq': 0, 'colour': False,
                   't_go': now, 't_go_perf': time.perf_counter(), 't0': None, 'folder': '', 'label': 'check'}
        c.live.update(y=None, u=u, post=None, progress=None, waiting=False, lost=False)
        c.last_seen = now
        c.heartbeat = now
        c.mode = 'countdown'


def check_safety():
    rows = []

    def row(item, expected, observed, ok):
        rows.append({'check': item, 'expected': expected, 'observed': observed, 'pass': bool(ok)})
        print(f"{'PASS' if ok else 'FAIL'}  {item}: {observed}  (expected {expected})", flush=True)

    c = _console('control')
    reg = _attach(c)

    # pressure cap
    c.set_params({'p_max': 500.0})
    row('p_max above the hard limit is clipped', '200 kPa', f"{c.p['p_max']:.0f} kPa", c.p['p_max'] == C.HARD_MAX_KPA)
    s0 = _seq(c)
    _test(c, 'step', 1.0, rate=150.0)
    t_reach = _wait(lambda: (c.p_out or 0) >= C.HARD_MAX_KPA - 1e-9, 5, beat=c)
    _wait(lambda: False, 0.5, beat=c)
    cm = _cmds(c, s0)
    _end(c)
    pc = np.array([x[1] for x in cm if x[1] is not None])
    row('step to u = 1 with p_max 500 -> command never above 200 kPa', 'max 200 kPa',
        f'max {pc.max():.2f} kPa', pc.max() <= C.HARD_MAX_KPA + 1e-9)
    inc = np.diff(pc)
    row('rate limit 150 kPa/s (per 50 Hz tick <= 3 kPa)', '<= 3.000 kPa per tick, 0 -> 200 kPa in about 1.33 s',
        f'max {inc.max():.3f} kPa per tick, 0 -> 200 kPa in {t_reach:.2f} s', inc.max() <= 150.0 / C.OUTPUT_HZ + 1e-9)
    c.set_params({'p_max': 60.0})
    s0 = _seq(c)
    _test(c, 'step', 1.0)
    _wait(lambda: False, 1.0, beat=c)
    pc = np.array([x[1] for x in _cmds(c, s0) if x[1] is not None])
    meas = reg.measured
    _end(c)
    row('p_max 60 kPa -> command never above 60 kPa', 'max 60 kPa', f'max {pc.max():.2f} kPa', pc.max() <= 60 + 1e-9)
    row('simulated station follows the command', 'measured near 60 kPa at the end of the step',
        f'{meas:.1f} kPa', abs(meas - 60) < 5)

    # E-STOP latch
    c.set_params({'p_max': 100.0})
    _test(c, 'step', 0.5)
    _wait(lambda: False, 0.3, beat=c)
    c.estop('check')
    ok_state = c.mode == 'estop' and reg.mv is None and not c.out_on
    try:
        c.test_start()
        refused = False
    except RuntimeError as e:
        refused = '急停' in str(e)
    _wait(lambda: False, 0.3, beat=c)
    still = c.mode == 'estop' and reg.mv is None
    c.reset_estop()
    row('E-STOP: valves off at once, latched until reset', 'mode estop, mv None, new test refused, idle after reset',
        f'estop {ok_state}, refused {refused}, still latched after 0.3 s {still}, after reset {c.mode}',
        ok_state and refused and still and c.mode == 'idle')

    # heartbeat
    _test(c, 'step', 0.5)
    _wait(lambda: False, 0.5, beat=c)
    t_last = time.time()
    with c.lock:
        c.heartbeat = t_last
    t_end = _wait(lambda: c.mode != 'test', 5)
    t_idle = _wait(lambda: c.mode == 'idle', 5)
    row('browser heartbeat stops -> the test ends and the outlet ramps down, after 2 s',
        'ending 2.0-2.1 s after the last heartbeat, then idle with the outlet off',
        f'ending after {t_end:.2f} s, idle {t_idle:.2f} s later, out_on {c.out_on}, mv {reg.mv}',
        t_end is not None and 2.0 <= t_end <= 2.15 and t_idle is not None and not c.out_on and reg.mv is None)

    # over-pressure
    _test(c, 'step', 0.5)
    _wait(lambda: abs((reg.measured or 0) - 50) < 2, 3, beat=c)
    reg.bias = 70.0                                                 # measured ~120 > max(100, 50) + 15
    _wait(lambda: False, 0.2, beat=c)
    reg.bias = 0.0
    _wait(lambda: False, 0.5, beat=c)
    short_ok = c.mode == 'test'
    t_on = time.time()
    reg.bias = 70.0
    t_es = _wait(lambda: c.mode == 'estop', 3, beat=c)
    reg.bias = 0.0
    row('measured above max(p_max, command) + 15 kPa for 0.3 s -> E-STOP; 0.2 s does not',
        'no E-STOP after 0.2 s; E-STOP 0.3-0.4 s after the over-pressure starts',
        f'0.2 s: mode {"test" if short_ok else c.mode}; E-STOP after {t_es:.2f} s ({c.estop_reason})',
        short_ok and t_es is not None and 0.3 <= t_es <= 0.45 and reg.mv is None)
    c.reset_estop()

    # serial link lost
    _test(c, 'step', 0.5)
    _wait(lambda: False, 0.3, beat=c)
    reg.alive = False
    t_es = _wait(lambda: c.mode == 'estop', 2, beat=c)
    row('serial link lost during a test -> E-STOP', 'E-STOP within one tick', f'after {t_es:.3f} s ({c.estop_reason})',
        t_es is not None and t_es < 0.1 and '串口' in c.estop_reason)
    c.reset_estop()

    # station silent for 2 s
    reg = _attach(c)
    _test(c, 'step', 0.5)
    _wait(lambda: False, 0.3, beat=c)
    t0 = time.time()
    reg.silent = True
    t_es = _wait(lambda: c.mode == 'estop', 4, beat=c)
    row('no reply from the station for 2 s while the outlet is driven -> E-STOP', 'E-STOP 2.0-2.1 s after the last reply',
        f'after {t_es:.2f} s ({c.estop_reason})', t_es is not None and 1.95 <= t_es <= 2.15 and '无应答' in c.estop_reason)
    c.reset_estop()

    # STANDALONE
    reg = _attach(c)
    reg.standalone = True
    try:
        c.test_start()
        msg = 'started'
    except RuntimeError as e:
        msg = str(e)
    c.set_params({'dry_run': False})
    probs = c.check_start(True)
    row('STANDALONE mode blocks pressurising (tests and trials)', 'refused, reason STANDALONE',
        f'test: {msg[:40]}; trial check: {[p for p in probs if "STANDALONE" in p][:1]}',
        'STANDALONE' in msg and any('STANDALONE' in p for p in probs) and c.mode == 'idle')
    reg.standalone = False

    # hands lost: hold / zero; maximum duration
    for action, expect in (('hold', 80.0), ('zero', 0.0)):
        _fake_trial(c, 0.8, action)
        _wait(lambda: c.mode == 'trial', 2, beat=c, seen=True)
        _wait(lambda: abs(c.p_out - 80.0) < 1e-6 and not c.live['lost'], 3, beat=c, seen=True)
        _wait(lambda: False, 0.1, beat=c, seen=True)                 # hands seen until now
        t_lost = _wait(lambda: c.live['lost'], 2, beat=c)
        _wait(lambda: False, 1.0, beat=c)
        p_after = c.p_out
        _end(c)
        row(f'both hands lost for > lost_ms 500 ms, lost_action {action}',
            f'lost flagged after 0.5 s, command -> {expect:.0f} kPa',
            f'lost after {t_lost:.2f} s, command {p_after:.1f} kPa',
            t_lost is not None and 0.48 <= t_lost <= 0.6 and abs(p_after - expect) < 1e-6)
    _fake_trial(c, 0.5, 'hold', max_s=1.0, lost_ms=10_000)
    _wait(lambda: c.mode == 'trial', 2, beat=c)
    t0 = time.time()
    t_end = _wait(lambda: c.mode != 'trial', 3, beat=c)
    reason = c.end_reason
    _wait(lambda: c.mode == 'idle', 5, beat=c)
    row('maximum trial duration -> the trial ends and the outlet ramps down', 'ending 1.0 s after the go (max_s 1 s)',
        f'after {t_end:.2f} s ({reason}), then {c.mode}, out_on {c.out_on}',
        t_end is not None and 0.95 <= t_end <= 1.1 and c.mode == 'idle' and not c.out_on)

    # errors of the output and policy threads
    _test(c, 'step', 0.5)
    _wait(lambda: False, 0.2, beat=c)
    with c.lock:
        c.p['rate'] = 'not a number'                                # _tick raises
    t_es = _wait(lambda: c.mode == 'estop', 2, beat=c)
    with c.lock:
        c.p['rate'] = 150.0
    row('error in the output thread -> E-STOP', 'E-STOP', f'after {t_es:.3f} s ({c.estop_reason})',
        t_es is not None and '输出线程' in c.estop_reason)
    c.reset_estop()

    class Bad:
        n = 0

        def step(self, raw, predict=True):
            raise ValueError('check')
    _fake_trial(c, 0.5, 'hold')
    _wait(lambda: c.mode == 'trial', 2, beat=c)
    with c.lock:
        c.policy, gen = Bad(), c.gen
        c.trial['enq'] += 1
    c.frames_q.put((gen, {'raw': np.zeros((2, 21, 3), np.float32), 'pol_raw': np.zeros((2, 21, 3), np.float32),
                          't': time.perf_counter(), 'wrist': {}, 'patch': None}))
    t_es = _wait(lambda: c.mode == 'estop', 2, beat=c)
    row('error in the policy thread -> E-STOP', 'E-STOP', f'after {t_es:.3f} s ({c.estop_reason})',
        t_es is not None and '策略' in c.estop_reason)
    c.reset_estop()

    # collect page: no station path
    k = _console('collect')
    out = []
    for name, fn in (('connect', lambda: k.connect('sim')), ('test_start', k.test_start)):
        try:
            fn()
            out.append(f'{name} accepted')
        except RuntimeError as e:
            out.append(f'{name}: {e}')
    _wait(lambda: False, 0.2)
    row('collect page has no station path', 'connect and test_start refused; no regulator',
        '; '.join(out) + f'; reg {k.reg}', all('accepted' not in o for o in out) and k.reg is None)
    k.shutdown()

    # the plain SimRegulator through connect('sim')
    c.disconnect()
    c.connect('sim')
    _test(c, 'step', 0.3)
    _wait(lambda: False, 1.5, beat=c)
    meas = c.reg.measured
    _end(c)
    row("connect('sim') and a 30 % step at p_max 100 kPa", 'measured near 30 kPa', f'{meas:.1f} kPa', abs(meas - 30) < 3)
    c.shutdown()
    return rows


# ---------------------------------------------------------------------------
# online = offline
# ---------------------------------------------------------------------------

def check_parts(trials):
    from bgclean import data as DA
    from bgclean.features import PART_KEYS
    from glove_console.online import StateTrace
    rows = []
    for tid in trials:
        with np.load(BC.out_root() / 's1' / f'{tid}.npz') as z:
            raw, wh = z['raw'], (int(z['width']), int(z['height']))
        for c in (0, 1):
            tr = StateTrace(c, wh)
            for f in raw:
                tr.step(f)
            ref = DA.parts(tid, c)
            for k in PART_KEYS:
                if k == 'seq_raw':
                    continue
                on = np.concatenate([r['parts'][k] for r in tr.rows])
                same = on.shape == ref[k].shape and np.array_equal(on, ref[k])
                rows.append({'trial_id': tid, 'c': c, 'part': k, 'frames': len(on), 'identical': same,
                             'max_abs_diff': float(np.abs(on - ref[k]).max()) if on.shape == ref[k].shape else np.nan})
        print(tid, 'identical' if all(r['identical'] for r in rows if r['trial_id'] == tid) else 'DIFFER', flush=True)
    return rows


def check_policies(units, folds=None):
    import pandas as pd
    from bgclean import data as DA
    from bgclean.policy import MODELS, fit_fold
    from glove_console.deploy import paper_k, paper_unit
    from glove_console.online import Policy
    warnings.filterwarnings('ignore')
    rows = []
    for unit in units:
        trials, info = paper_unit(unit)
        k = paper_k(unit)
        with np.load(C.PAPER_S7 / 'pred' / f'{unit}.npz') as z:
            for i in (folds if folds is not None else range(len(trials))):
                fit = fit_fold([t for j, t in enumerate(trials) if j != i], k)
                tid = trials[i]['trial_id']
                with np.load(BC.out_root() / 's1' / f'{tid}.npz') as s1:
                    raw, wh = s1['raw'], (int(s1['width']), int(s1['height']))
                bundle = {'info': {**info, 'c_slot': info['c_slot'], 'wh': wh}, 'fit': fit}
                for m in MODELS:
                    pol = Policy(bundle, m)
                    t0 = time.perf_counter()
                    outs = [pol.step(f) for f in raw]
                    ms = 1000 * (time.perf_counter() - t0) / len(raw)
                    held = next(j for j, o in enumerate(outs) if o is not None)
                    on = np.array([o['y'] for o in outs[held:]])
                    ref = z[f'{tid}_none_pred_{m}'].astype(float)
                    d = float(np.abs(on - ref[held:]).max())
                    rows.append({'unit': unit, 'fold': i, 'trial_id': tid, 'model': m, 'frames': len(raw),
                                 'held_back': held, 'max_abs_diff': d, 'pass': d <= TOL, 'ms_per_frame': round(ms, 2)})
                print(unit, i, tid, 'max diff', max(r['max_abs_diff'] for r in rows[-len(MODELS):]), flush=True)
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('check', choices=('safety', 'parts', 'policies'))
    ap.add_argument('items', nargs='*', help='parts: trial ids; policies: units')
    ap.add_argument('--folds', nargs='*', type=int)
    a = ap.parse_args()
    if a.check == 'safety':
        print('sessions in', C.SESSIONS)
        rows = check_safety()
    elif a.check == 'parts':
        rows = check_parts(a.items or ['p3_bp_02'])
    else:
        rows = check_policies(a.items or ['p2_bp_cL'], a.folds)
    df = pd.DataFrame(rows)
    f = out_dir() / f'{a.check}.csv'
    df.to_csv(f, index=False)
    ok = df['pass'].all() if 'pass' in df else df['identical'].all()
    print(f'{len(df)} rows -> {f}; {"all pass" if ok else "FAILURES"}')


if __name__ == '__main__':
    main()
