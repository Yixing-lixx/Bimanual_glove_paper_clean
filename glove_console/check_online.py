"""Checks of the online console (O1–O6, O7, O9, O12, O13): its safety behaviour with a simulated station, left /
right, online = offline (O3: every trial and unit), the session training flow (O4), the deployment bundles (O5), the
control page's timings (O6), its evaluation mode (O9), the evaluation without the collect page (O12) and the glove
test (O13).

    safety     the output stage and safety mechanisms of console.py (copied from the old console, CO1-1), run in real
               time against a simulated station (regulator.SimRegulator, first-order lag 0.12 s): pressure cap
               min(p_max, 200 kPa), rate limit 150 kPa/s, E-STOP latched until reset, browser heartbeat 2 s, measured
               over-pressure for 0.3 s, serial link lost, station silent for 2 s, STANDALONE blocks pressurising,
               both hands lost (hold / zero), maximum trial duration, errors of the output and policy threads, and no
               station path in the collect page. Sessions go to a temporary folder (GLOVE_SESSIONS).
    parts      per-frame feature parts (online.Parts on online.Keypoints) = bgclean's batch parts of S5, bit for bit,
               on the S1 landmarks of the given trials, both choices of c.
    policies   per-frame policies (online.Policy, every frame predicted) = the stored S7 leave-one-trial-out
               predictions (out/s7/pred, float32), for the given units and folds; criterion <= 1e-6. Direct-LSTM
               (O7) with T10's fine-tuned weights of the fold (<BG_OUT>/s7/lstm_states, scripts/s7_lstm.py
               --states), streamed frame by frame on the CPU: = the whole trial through the same weights at once on
               the CPU (FP32, <= 1e-5), and within LSTM_TOL_T10 of T10's stored prediction, which the GPU computed
               with cuDNN's TF32 (the whole difference: the same weights on the GPU with TF32 give T10 bit for bit).
    vision     the console's live detection (vision.HandTracker.run_file: every frame, one detector; nothing masked
               or excluded, CO2-1b) = the S1 landmarks (out/s1 'raw'), bit for bit, on the trials of the
               participants S1 does not mask (unmasked(): p2, p4, p6, p7). The other participants' trials are run
               too and their agreement with S1 recorded (what S1's offline handling of the experimenter's hand
               changes), without a criterion. (O2, O8)
    hands      left / right in the console (O2), on the S1 landmarks of the given trials: (1) the c-hand lock
               (wrist.locked_input, detections in a random order, the a wrist from a synthetic patch at the a hand's
               S1 wrist) and the colour-wrist input (wrist.WristInput) put the anatomical c hand in slot
               config.c_slot(a_hand), for a = L and a = R; (2) a trial written the old console's way (slots swapped,
               a hand named by MediaPipe's labels, no 'slots' in meta) reads back as the anatomical one
               (session.landmarks, a_hand_of, trial_row), and a new trial reads back unchanged.
    realtime   what the live detection changes (O3, O8): every trial of the given units re-detected with
               vision.HandTracker.run_file (2 detectors, CO9-1a; nothing masked, CO2-1b) and predicted by its fold's
               bundle (bgclean.policy.fit_fold without it, online.Policy); pooled R2 / RMSE (bgclean.evaluation) of
               the 8 models (Direct-LSTM: T10's fold weights) against the target y on the scoring mask, next to
               S7's predictions from the S1 (1-thread)
               landmarks on the same frames; hand detection agreement with S1. For the unmasked participants the
               difference is the 2 threads alone; for the others it also holds S1's masking of the experimenter.
    colour     the colour wrist (wrist.WristInput) on the S1 landmarks, units COLOUR_UNITS (the old console's four and
               p2's two of the online evaluation), all folds, 8 models: w = the a hand's own p0 (must give the
               MediaPipe predictions exactly, also with the slots swapped on 30 % of the two-hand frames), w = p0 + a
               constant error of 0.15 / 0.3 hand lengths s in +-x / +-y, w = p0 + white noise of SD 0.05 s; pooled R2.
    session    control trials of a session run with the colour wrist: wrist.compose(landmarks, patch, offset), what
               deploy trains on, = the policy_input.npy the console used (exactly). Without a session name a
               synthetic one is built in a temporary GLOVE_SESSIONS (make_session): SESSION_UNIT's videos with a
               magenta patch painted at the a wrist (paint_patch), collected with the patch through the collect page,
               a colour model trained (deploy.train), control trials in dry run through the control page.
    training   the session training flow (O4) on the paper data: a session (temporary GLOVE_SESSIONS) whose
               collection trials are every S1 recording of p2 (bare hands, MediaPipe wrist; paper_session), each
               unit trained through deploy.train with leave-one-trial-out = S2's trial set, S6's k and S7's pooled
               R2 / RMSE (original tempo) exactly, and the per-frame predictions of out/s7/pred; training workers
               with 1 BLAS thread as S7 (--threads 2: as the console, R2 / RMSE equal to 1e-12). Direct-LSTM (O7)
               is fine-tuned again from T10's pretrained weights (its own seeds and device, not T10's dropout
               draws): its leave-one-out R2 within LSTM_TRAIN_DR2 of T10's.
    deploy     the p1-p10 deployment bundles (O5, <BG_OUT>/deploy): format, a hand, S2's trials, S6's k, y range,
               S7's R2 attached, Direct-LSTM from T10's pretraining of the unit's participant (O7), the 8 models
               run on the unit's first trial, and the control page loads them.
    latency    the control page's timings (O6): dry run with LATENCY_UNIT's deployment bundle, each of the 8 models
               on 3 of its videos played as a camera (1280 x 720, real time, frames dropped when the 2 detection
               threads fall behind) or, with --camera N, on a camera (both hands in view): frame rate, dropped frames,
               camera frame -> landmarks, policy compute, camera frame -> y-hat, output-tick intervals, the
               machine's CPU load; per trial and per model. One warm-up trial, then per video the 8 models in turn
               (drift of the machine spread over the models). A video played as a camera has no camera exposure /
               transfer delay.

    eval       the control page's evaluation mode (O9, CO9-2; glove_console/eval_mode.py) through the console with the
               simulated station and a p2 video per task played as a camera (temporary GLOVE_SESSIONS): BP and BO
               load p2_bp_cL / p2_cs_cL, model and method locked, a pressurised trial only on an open draw not yet
               run and with its model, dry runs free and not counted, a trial cancelled in the countdown leaves the
               draw open, marks success / failure / void, changing the last mark (void returns the slot), no task
               switch with a draw open, one BO model failed 5 times -> terminated and never drawn again, a
               pressurised trial with the mode off not counted, each trial's meta method = the drawn model. The
               rules themselves over whole runs: tests/test_glove_eval_mode.py. Records (O10): the meta.json
               'eval' block of every trial run on a draw, eval_log.csv and eval_state.json = the draws; the page
               closed with a trial run but not marked (the console ended, a new one opens the session): mode, task,
               model, open draw, tally and remaining slots unchanged, the mark reaches the trial's meta.json, and
               the next draw is the one the evaluation would have drawn without the restart; another session has
               no evaluation, and opening this one again restores it.
    today      the evaluation straight from the control page (O12, CO12-1), from an empty temporary GLOVE_SESSIONS:
               pyserial missing -> the install command; the mode switched off with no session creates nothing,
               switched on it creates and opens today's <date>_p2 and loads p2_bp_cL; 'new / open today's session'
               again opens the same one; colours picked here are saved into it; a draw, a dry run and a pressurised
               trial (simulated station, p2_bp_cL's first video as the camera) and a mark; the console restarted with
               an older session listed first: the page's rule (control.js, mirrored here) opens today's session and
               the evaluation, its mode and the colours come back.
    glovetest  the glove test (O13, CO13-1, CO13-2) with the simulated station, from an empty temporary
               GLOVE_SESSIONS: defaults (sine); ADC at 20 Hz outside a test; refusals (highest above p_max, bad
               period list, period < 0.2 s, lowest >= highest, ADC off); a sine with no session open -> today's
               <date>_p2, NNN_glovetest_sine with adc.csv (~50 Hz, times and seq increasing), output.csv (a row
               every 20 ms, target = the waveform) and meta 'glovetest'; ADC back at 20 Hz, one request at a time;
               a period list with vented pauses and the rate limit (flagged, not lifted); a station answering
               after 30 ms (rate = what it answers, never more than one request waiting); manual live level;
               E-STOP, browser heartbeat and a silent station during a test.

--all runs every trial / unit (parts, hands: the 279 S2 trials; vision: the 286 S1 trials; policies, realtime: the
38 units); --workers N runs them in N processes (one BLAS / OpenMP thread each). session and latency play videos
in real time: run them on an otherwise idle machine.

Output: <BG_OUT>/online_check/<check>.csv (one row per item; not committed); latency also writes its per-model rows
to results/online/latency.csv (table O2, committed; a camera run replaces only the camera rows).

Run:  python -m glove_console.check_online safety
      python -m glove_console.check_online parts p3_bp_02 p9_bp_04
      python -m glove_console.check_online policies p2_bp_cL --folds 0 14
      python -m glove_console.check_online vision p5_bp_02 p2_bp_03
      python -m glove_console.check_online hands p2_bp_03 p5_cs_03
      python -m glove_console.check_online parts --all --workers 8
      python -m glove_console.check_online realtime --all --workers 6
      python -m glove_console.check_online colour --workers 6
      python -m glove_console.check_online session
      python -m glove_console.check_online training --workers 6 [--threads 2]
      python -m glove_console.check_online deploy --workers 6
      python -m glove_console.check_online latency [--camera 0 --seconds 15]
      python -m glove_console.check_online eval
      python -m glove_console.check_online today
      python -m glove_console.check_online glovetest
"""

import argparse
import os
import sys
import tempfile
import time
import warnings

from pathlib import Path

import numpy as np

if __name__ == '__main__' and 'GLOVE_SESSIONS' not in os.environ and len(sys.argv) > 1 and (
        sys.argv[1] in ('safety', 'training', 'latency', 'eval', 'today', 'glovetest')
        or (sys.argv[1] == 'session' and not [a for a in sys.argv[2:] if not a.startswith('-')])):
    os.environ['GLOVE_SESSIONS'] = tempfile.mkdtemp(prefix='glove_sessions_check_')

from bgclean import config as BC  # noqa: E402
from glove_console import config as C  # noqa: E402

TOL = 1e-6
LSTM_TOL = 1e-5                                                       # online Direct-LSTM vs the same weights, CPU
LSTM_TOL_T10 = 1e-3                                                   # vs T10's stored predictions (GPU, TF32)
LSTM_TRAIN_DR2 = 0.05                                                 # session Direct-LSTM vs T10: |dR2| at most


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
    """A glove test at `level` x min(p_max, 200 kPa); duration 0: held until stopped (the manual test, as the old
    console's step with duration 0)."""
    c.set_params(p)
    hi = level * min(c.p['p_max'], C.HARD_MAX_KPA)
    if duration <= 0:
        c.set_params({'test_kind': 'manual', 'test_hi': hi})
    else:
        c.set_params({'test_kind': kind, 'test_lo': 0.0, 'test_hi': hi, 'test_period': duration, 'test_cycles': 1,
                      'test_periods': ''})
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

def _one_thread():
    """Initializer of the check workers: one BLAS / OpenMP thread each, as scripts/s7_models.py. Without it every
    worker's HistGradientBoosting (Direct-GB) uses all cores, and 8 workers oversubscribe the machine many times
    over (and starve the below-normal-priority training workers of deploy.make_pool). Results do not change."""
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    from threadpoolctl import threadpool_limits                      # libraries already loaded, if any
    threadpool_limits(1)


def _map(fn, items, workers):
    """fn over items, in worker processes when workers > 1 (multiprocessing spawn pool, as deploy.make_pool: the
    ProcessPoolExecutor broke on the lab PC when many workers started at once), one thread per worker."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(min(workers, len(items)), initializer=_one_thread) as pool:
        return pool.map(fn, items, chunksize=1)


def _quiet():
    warnings.filterwarnings('ignore')
    os.environ.setdefault('GLOG_minloglevel', '2')


def kept_trials():
    """The trials of the 38 S2 units (279), in S2's order."""
    from bgclean import data as DA
    out = []
    for r in DA.units().itertuples():
        out += [t for t in DA.trial_ids(r._asdict()) if t not in out]
    return out


def all_units():
    from bgclean import data as DA
    return list(DA.units().unit)


def _s1(tid):
    with np.load(BC.out_root() / 's1' / f'{tid}.npz') as z:
        return z['raw'], (int(z['width']), int(z['height']))


def _parts_trial(tid):
    _quiet()
    from bgclean import data as DA
    from bgclean.features import PART_KEYS
    from glove_console.online import StateTrace
    raw, wh = _s1(tid)
    rows = []
    for c in (0, 1):
        tr = StateTrace(c, wh)
        for f in raw:
            tr.step(f)
        ref = DA.parts(tid, c)
        for k in PART_KEYS:                                           # seq_raw: Direct-LSTM's sequence (O7)
            on = np.concatenate([r['parts'][k] for r in tr.rows])
            same = on.shape == ref[k].shape and np.array_equal(on, ref[k])
            rows.append({'trial_id': tid, 'c': c, 'part': k, 'frames': len(on), 'identical': same,
                         'max_abs_diff': float(np.abs(on - ref[k]).max()) if on.shape == ref[k].shape else np.nan})
    print(tid, 'identical' if all(r['identical'] for r in rows) else 'DIFFER', flush=True)
    return rows


def check_parts(trials, workers=1):
    return [r for rows in _map(_parts_trial, trials, workers) for r in rows]


def t10_fold_lstm(unit, q, tid, s):
    """T10's three fine-tuned runs of the fold of `unit` that holds out `tid` (participant q), as a bundle's 'lstm'."""
    from bgclean import sequence as SQ
    runs, pre = [], f'fold|{unit}|{tid}|'
    for r in SQ.SEEDS:
        with np.load(C.LSTM_STATES / f'{q}_s{r}.npz') as z:
            runs.append({'participant': q, 'seed': r, 'n_star': int(z['n_star']), 'xm': z['xm'], 'xs': z['xs'],
                         'ym': float(z['ym']), 'ys': float(z['ys']),
                         'state': {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}})
    return {'runs': runs, 's': float(s), 'dev': 'T10'}


def fold_bundle(unit, trials, info, k, i, wh):
    """Fold i of the unit as S7 and T10 fitted it: bgclean.policy.fit_fold without trial i, and Direct-LSTM with T10's
    fine-tuned weights of the fold (when scripts/s7_lstm.py --states has written them). Pixels at wh."""
    from bgclean import features as F
    from bgclean.policy import fit_fold
    from glove_console.deploy import lstm_available
    bundle = {'info': {**info, 'wh': wh}, 'fit': fit_fold([t for j, t in enumerate(trials) if j != i], k)}
    if lstm_available(info['source']):
        s = F.scale([t['none']['parts'] for j, t in enumerate(trials) if j != i])
        bundle['lstm'] = t10_fold_lstm(unit, info['source'], trials[i]['trial_id'], s)
    return bundle


def _policies_unit(job):
    _quiet()
    from bgclean import sequence as SQ
    from glove_console.deploy import paper_k, paper_unit
    from glove_console.online import Policy
    unit, folds = job
    trials, info = paper_unit(unit)
    k = paper_k(unit)
    rows = []
    with np.load(C.PAPER_S7 / 'pred' / f'{unit}.npz') as z:
        for i in (folds if folds is not None else range(len(trials))):
            tid = trials[i]['trial_id']
            raw, wh = _s1(tid)
            bundle = fold_bundle(unit, trials, info, k, i, wh)
            names = C.methods_of(bundle)
            mask, y = z[f'{tid}_none_mask'].astype(bool), z[f'{tid}_none_y'].astype(float)
            for m in names:
                pol = Policy(bundle, m)
                t0 = time.perf_counter()
                outs = [pol.step(f) for f in raw]
                ms = 1000 * (time.perf_counter() - t0) / len(raw)
                held = next(j for j, o in enumerate(outs) if o is not None)
                on = np.array([o['y'] for o in outs[held:]])
                ref = z[f'{tid}_none_pred_{m}'].astype(float)
                d = float(np.abs(on - ref[held:]).max())
                row = {'unit': unit, 'fold': i, 'trial_id': tid, 'model': m, 'frames': len(raw), 'held_back': held,
                       'max_abs_diff': d, 'pass': d <= TOL, 'ms_per_frame': round(ms, 2)}
                if m == C.LSTM:
                    fp32 = SQ.predict_unit(bundle['lstm'], [trials[i]['none']['parts']['seq_raw']])[0].astype(float)
                    d32 = float(np.abs(on - fp32[held:]).max())
                    sc = mask[held:]
                    row.update(max_abs_diff_fp32=d32, pass_=d32 <= LSTM_TOL and d <= LSTM_TOL_T10,
                               sse_online=float(((on - y[held:])[sc] ** 2).sum()),
                               sse_ref=float(((ref[held:] - y[held:])[sc] ** 2).sum()))
                    row['pass'] = row.pop('pass_')
                rows.append(row)
            print(unit, i, tid, 'held back', held, 'max diff', max(r['max_abs_diff'] for r in rows[-len(names):]),
                  flush=True)
    return rows


def check_policies(units, folds=None, workers=1):
    return [r for rows in _map(_policies_unit, [(u, folds) for u in units], workers) for r in rows]


# ---------------------------------------------------------------------------
# left / right (O2)
# ---------------------------------------------------------------------------

def _video(tid):
    import pandas as pd
    m = pd.read_csv(BC.out_root() / 's0' / 'manifest.csv').set_index('trial_id')
    return BC.video_root() / m.loc[tid, 'path']


def _detect(tid, detectors):
    """Landmarks of a trial video through the console's detection (vision.HandTracker.run_file) and ms per frame."""
    from glove_console.vision import HandTracker
    frames = []
    tr = HandTracker(log=lambda *a: None)
    t0 = time.perf_counter()
    tr.run_file(_video(tid), lambda f: frames.append(f['raw']), detectors)
    return np.stack(frames), 1000 * (time.perf_counter() - t0) / max(len(frames), 1)


def _det(raw):
    return raw.reshape(len(raw), 2, -1).any(2)


def unmasked(p):
    """S1 neither masks nor excludes anything for participant p (CT3-1, CT3-2b, CT3-3), so the live detection must
    give S1's landmarks."""
    from bgclean import landmarks as LM
    fixed = {t.split('_')[0] for t in (*LM.EXCLUDE_BOXES, *LM.MASK_FIRST_FRAME)}
    return p not in LM.MASK_X_MIN and p not in LM.EXCLUDE_X_MIN and p not in fixed


def _vision_trial(job):
    _quiet()
    tid, detectors = job
    p = tid.split('_')[0]
    ref, _ = _s1(tid)
    got, ms = _detect(tid, detectors)
    same_shape = got.shape == ref.shape
    dg, dr = _det(got), _det(ref)
    row = {'trial_id': tid, 's1_unmasked': unmasked(p), 'detectors': detectors,
           'frames': len(got), 'frames_s1': len(ref),
           'identical': bool(same_shape and np.array_equal(got, ref)),
           'max_abs_diff': float(np.abs(got - ref).max()) if same_shape else np.nan,
           'det_agree': float((dg == dr).mean()) if same_shape else np.nan,
           'det_left': float(dg[:, 0].mean()), 'det_right': float(dg[:, 1].mean()),
           'det_left_s1': float(dr[:, 0].mean()), 'det_right_s1': float(dr[:, 1].mean()),
           'ms_per_frame': round(ms, 1)}
    row['expected'] = row['s1_unmasked'] and detectors == 1
    row['pass'] = row['identical'] if row['expected'] else True
    print(tid, 'identical' if row['identical'] else f"differs (agree {row['det_agree']:.3f})", flush=True)
    return row


def check_vision(trials, detectors=1, workers=1):
    return list(_map(_vision_trial, [(t, detectors) for t in trials], workers))


def check_hands(trials):
    import json
    import shutil
    from glove_console import session as SS
    from glove_console import wrist as W
    rng = np.random.default_rng(0)
    rows = []
    for tid in trials:
        raw, wh = _s1(tid)
        sc = np.asarray(wh, float)
        det = _det(raw)
        both = det.all(1)
        # (1) the c-hand lock and the colour-wrist input
        for a_hand in ('L', 'R'):
            c = C.c_slot(a_hand)
            wi = W.WristInput()
            n = {'lock_c': 0, 'lock_none': 0, 'lock_wrong': 0, 'wi_c': 0, 'wi_wrong': 0, 'a_slot_w': 0}
            for t in np.flatnonzero(both):
                w = raw[t, 1 - c, 0, :2] * sc + rng.normal(0, 3, 2)   # patch at the a hand's wrist, 3 px noise
                dets = [raw[t, s] for s in rng.permutation(2)]         # MediaPipe's order carries no side
                lr, pol = W.locked_input(dets, w, wh, c)
                if not lr[c].any():
                    n['lock_none'] += 1
                elif np.array_equal(lr[c], raw[t, c]):
                    n['lock_c'] += 1
                else:
                    n['lock_wrong'] += 1
                n['a_slot_w'] += int(np.allclose(pol[1 - c, 0, :2], w / sc))
                out, c_mp, _ = wi(raw[t], w, wh, c)
                n['wi_c' if np.array_equal(out[c], raw[t, c]) else 'wi_wrong'] += 1
            m = int(both.sum())
            rows.append({'trial_id': tid, 'check': f'lock / colour wrist, a = {a_hand} (c slot {c})', 'frames': m,
                         'observed': f"lock: c hand in slot {c} {n['lock_c']}, none {n['lock_none']}, wrong "
                                     f"{n['lock_wrong']}; a slot = patch {n['a_slot_w']}; WristInput: c hand in "
                                     f"slot {c} {n['wi_c']}, wrong {n['wi_wrong']}",
                         'lock_c': n['lock_c'], 'lock_none': n['lock_none'], 'lock_wrong': n['lock_wrong'],
                         'wi_wrong': n['wi_wrong'],
                         'pass': n['lock_wrong'] == 0 and n['wi_wrong'] == 0 and n['a_slot_w'] == m
                         and n['lock_c'] >= 0.9 * m})
        # (2) an old-console trial and a new one read back
        tmp = Path(tempfile.mkdtemp(prefix='glove_hands_'))
        try:
            for a_hand in ('L', 'R'):
                for kind in ('old', 'new'):
                    d = tmp / f'{kind}_{a_hand}'
                    d.mkdir()
                    meta = {'kind': 'trial', 'role': 'collect', 'a_hand': a_hand, 'task': 'bp', 'n': 1}
                    rate = det.mean(0)                                # anatomical (left, right)
                    if kind == 'old':                                 # slot 0 = right hand, a hand by those labels
                        np.save(d / 'landmarks.npy', raw[:, ::-1])
                        meta['a_hand'] = 'R' if a_hand == 'L' else 'L'
                        meta['c_hand'] = 'L' if meta['a_hand'] == 'R' else 'R'
                        meta['summary'] = {'det_L': float(rate[1]), 'det_R': float(rate[0])}   # by the old slots
                    else:
                        np.save(d / 'landmarks.npy', raw)
                        meta['slots'] = SS.SLOTS
                        meta['c_hand'] = 'L' if a_hand == 'R' else 'R'
                        meta['summary'] = {'det_L': float(rate[0]), 'det_R': float(rate[1])}
                    (d / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
                    back = SS.landmarks(d, meta)
                    row = SS.trial_row(d, meta)
                    c = C.c_slot(a_hand)
                    ok = (np.array_equal(back, raw) and SS.a_hand_of(meta) == a_hand and row['a_hand'] == a_hand
                          and row['det_c'] == float(rate[c]) and row['det_a'] == float(rate[1 - c]))
                    rows.append({'trial_id': tid, 'check': f'{kind} trial read back, a = {a_hand}', 'frames': len(raw),
                                 'observed': f'legacy {SS.legacy(meta)}, a_hand_of {SS.a_hand_of(meta)}, landmarks '
                                             f'{"= S1" if np.array_equal(back, raw) else "differ"}; trial row: a '
                                             f'{row["a_hand"]}, det c / a {row["det_c"]:.3f} / {row["det_a"]:.3f} '
                                             f'(S1 {rate[c]:.3f} / {rate[1 - c]:.3f})',
                                 'pass': bool(ok and SS.legacy(meta) == (kind == 'old'))})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(tid, 'all pass' if all(r['pass'] for r in rows if r['trial_id'] == tid) else 'FAILURES', flush=True)
    return rows


# ---------------------------------------------------------------------------
# realtime and colour (O3)
# ---------------------------------------------------------------------------

def _predict(bundle, model, raw):
    """y-hat of every frame through online.Policy (NaN where it holds frames back)."""
    from glove_console.online import Policy
    pol = Policy(bundle, model)
    return np.array([np.nan if o is None else o['y'] for o in (pol.step(f) for f in raw)])


def _realtime_group(job):
    """The units of one participant x task: every trial re-detected with `detectors` threads (once), predicted by
    its fold's bundle; pooled R2 against the S1 (1-thread) predictions of S7 on the same frames."""
    _quiet()
    from bgclean import evaluation as EV
    from glove_console.deploy import lstm_available, paper_k, paper_unit
    units, detectors = job
    s1_unmasked = unmasked(units[0].split('_')[0])
    live, ms = {}, []
    rows = []
    for unit in units:
        trials, info = paper_unit(unit)
        k = paper_k(unit)
        names = C.LEARNED if lstm_available(info['source']) else C.LEARNED[:-1]
        acc = {m: ([], [], []) for m in names}
        agree, n_frames = [], 0
        with np.load(C.PAPER_S7 / 'pred' / f'{unit}.npz') as z:
            for i, t in enumerate(trials):
                tid = t['trial_id']
                if tid not in live:
                    live[tid], m_ = _detect(tid, detectors)
                    ms.append(m_)
                ref, wh = _s1(tid)
                agree.append((_det(live[tid]) == _det(ref)).sum())
                n_frames += _det(ref).size
                bundle = fold_bundle(unit, trials, info, k, i, wh)
                y, mask = t['none']['y'], t['none']['mask']
                for m in names:
                    y2 = _predict(bundle, m, live[tid])
                    y1 = z[f'{tid}_none_pred_{m}'].astype(float)
                    sel = mask & ~np.isnan(y2) & ~np.isnan(y1)
                    acc[m][0].append(y[sel])
                    acc[m][1].append(y1[sel])
                    acc[m][2].append(y2[sel])
        for m in names:
            y, y1, y2 = (np.concatenate(a) for a in acc[m])
            r1, e1 = EV.r2_rmse(y, y1)
            r2, e2 = EV.r2_rmse(y, y2)
            rows.append({'unit': unit, 'model': m, 'detectors': detectors, 's1_unmasked': s1_unmasked, 'frames': len(y),
                         'det_agree': float(np.sum(agree) / n_frames), 'R2_1thread': r1, f'R2_{detectors}threads': r2,
                         'dR2': r2 - r1, 'RMSE_1thread': e1, f'RMSE_{detectors}threads': e2,
                         'ms_per_frame_detect': round(float(np.mean(ms)), 1),
                         'pass': True})                               # a measurement, no criterion
        print(unit, f'agree {rows[-1]["det_agree"]:.3f}',
              ' '.join(f'{r["model"]} {r["dR2"]:+.3f}' for r in rows[-len(names):]), flush=True)
    return rows


def check_realtime(units, detectors=2, workers=1):
    groups = {}
    for u in units:
        groups.setdefault(u.rsplit('_', 1)[0], []).append(u)
    return [r for rows in _map(_realtime_group, [(g, detectors) for g in groups.values()], workers) for r in rows]


# the old console's four units (old c0 = old slot 0 = anatomical right: p3 bp c0, p5 cs c1, p8 bp c0, p6 cs c0) and
# the two units of the online evaluation (CO9-1b: p2, a = right hand)
COLOUR_UNITS = ['p3_bp_cR', 'p5_cs_cL', 'p8_bp_cR', 'p6_cs_cR', 'p2_bp_cL', 'p2_cs_cL']


def colour_inputs(raw, wh, c, s, rng):
    """Policy inputs of one trial with the a wrist w from the a hand's own S1 p0 (px of the mirrored frame), as the
    colour wrist gives it (wrist.WristInput): exact (w = p0), exact with the slots swapped on 30 % of the two-hand
    frames (WristInput must undo it), a constant error of 0.15 / 0.3 hand lengths s in +-x / +-y, white noise of SD
    0.05 s per axis."""
    from glove_console.wrist import WristInput
    sc = np.asarray(wh, float)
    det = _det(raw)
    p0 = raw[:, 1 - c, 0, :2] * sc
    errs = {'p0': np.zeros((len(raw), 2))}
    for m in (0.15, 0.3):
        for name, d in (('+x', (1, 0)), ('-x', (-1, 0)), ('+y', (0, 1)), ('-y', (0, -1))):
            errs[f'offset {m:.2f} s {name}'] = np.tile(m * s * np.array(d, float), (len(raw), 1))
    errs['noise 0.05 s'] = rng.normal(0, 0.05 * s, (len(raw), 2))
    swap = det.all(1) & (rng.random(len(raw)) < 0.3)
    out = {}
    for name, e in list(errs.items()) + [('p0, slots swapped', None)]:
        wi, seq = WristInput(), []
        for t in range(len(raw)):
            x = raw[t]
            if e is None and swap[t]:
                x = x[::-1]
            w = (p0[t] + (0 if e is None else e[t])) if det[t, 1 - c] else None
            seq.append(wi(x, w, wh, c)[0])
        out[name] = np.stack(seq)
    return out


def _colour_unit(unit):
    _quiet()
    from bgclean import evaluation as EV
    from glove_console.deploy import paper_k, paper_unit
    trials, info = paper_unit(unit)
    k = paper_k(unit)
    c = info['c_slot']
    rng = np.random.default_rng(0)
    acc, exact = {}, {}
    for i, t in enumerate(trials):
        raw, wh = _s1(t['trial_id'])
        bundle = fold_bundle(unit, trials, info, k, i, wh)
        inputs = {'MediaPipe': raw, **colour_inputs(raw, wh, c, bundle['fit']['meta']['s'], rng)}
        y, mask = t['none']['y'], t['none']['mask']
        for m in C.methods_of(bundle):
            pred = {name: _predict(bundle, m, x) for name, x in inputs.items()}
            for name, yh in pred.items():
                sel = mask & ~np.isnan(yh)
                ys, yhs = acc.setdefault((m, name), ([], []))
                ys.append(y[sel])
                yhs.append(yh[sel])
            ok = ~np.isnan(pred['MediaPipe'])
            for name in ('p0', 'p0, slots swapped'):
                same_nan = bool((np.isnan(pred[name]) == ~ok).all())
                d = float(np.abs(pred[name][ok] - pred['MediaPipe'][ok]).max()) if same_nan else np.inf
                exact[(m, name)] = max(exact.get((m, name), 0.0), d)
    rows = []
    for (m, name), (ys, yhs) in acc.items():
        r2, rmse = EV.r2_rmse(np.concatenate(ys), np.concatenate(yhs))
        rows.append({'unit': unit, 'model': m, 'a_wrist': name, 'R2': r2, 'RMSE': rmse,
                     'frames': int(sum(len(v) for v in ys)),
                     'max_abs_diff_vs_mediapipe': exact.get((m, name), np.nan),
                     'pass': exact.get((m, name), 0.0) <= TOL})
    print(unit, 'exact' if all(r['pass'] for r in rows) else 'NOT EXACT',
          ' '.join(f"{n}: {np.median([r['R2'] for r in rows if r['a_wrist'] == n]):.3f}"
                   for n in ('MediaPipe', 'offset 0.30 s +x', 'noise 0.05 s')), flush=True)
    return rows


def check_colour(units, workers=1):
    return [r for rows in _map(_colour_unit, units, workers) for r in rows]


# ---------------------------------------------------------------------------
# session (O3): a recorded session with the colour wrist
# ---------------------------------------------------------------------------

PATCH_BGR = (255, 0, 255)                                             # magenta: not skin, table, lids or clothes
SESSION_UNIT = 'p2_bp_cL'                                             # a = right hand (CO9-1b)


def paint_patch(tid, path, a_slot, below=0.3, radius=0.25):
    """The trial's video with a magenta disc painted at the a hand's wrist, `below` hand lengths ||p9 - p0|| from
    S1's p0 towards the forearm, radius `radius` hand lengths; held where the a hand is not detected (from frame 0
    at its first position). Written as mp4v to `path`; returns the number of frames."""
    import cv2
    raw, (W, H) = _s1(tid)
    first = np.flatnonzero(_det(raw)[:, a_slot])
    pos = None if not len(first) else first[0]
    cap = cv2.VideoCapture(str(_video(tid)))
    fps = cap.get(cv2.CAP_PROP_FPS) or C.FPS
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    last, t = None, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h = raw[min(t, len(raw) - 1), a_slot] if pos is None or t >= pos else raw[pos, a_slot]
        if h.any():
            p0, p9 = h[0, :2] * (W, H), h[9, :2] * (W, H)
            L = float(np.linalg.norm(p9 - p0))
            q = p0 + below * (p0 - p9)                                # mirrored-frame px
            last = (W - q[0], q[1], max(6.0, radius * L))             # original-frame px
        if last is not None:
            cv2.circle(bgr, (int(round(last[0])), int(round(last[1]))), int(round(last[2])), PATCH_BGR, -1,
                       cv2.LINE_AA)
        out.write(bgr)
        t += 1
    cap.release()
    out.release()
    return t


def _run_trial(c, seconds=120.0):
    """Start a trial on the console's video source and stop it when the video has ended."""
    c.camera_start()
    c.start()
    t0 = time.time()
    while time.time() - t0 < seconds and c.cam.running:
        c.heartbeat = time.time()
        time.sleep(0.05)
    c.stop('check')
    t0 = time.time()
    while c.mode != 'idle' and time.time() - t0 < 10:
        c.heartbeat = time.time()
        time.sleep(0.05)
    time.sleep(2.0)                                                   # the recorder closes in a thread


def _pick_patch(c):
    """Freeze the console's current frame and pick the painted patch (its bounding box) as the colour."""
    c.camera_start()
    t0 = time.time()
    while c.last_bgr is None and time.time() - t0 < 10:
        time.sleep(0.1)
    time.sleep(0.5)
    c.colour_freeze()
    img = c.wrist.frozen
    b, g, r = (img[..., i].astype(int) for i in range(3))
    ys, xs = np.nonzero((b > 200) & (r > 200) & (g < 80))
    if not len(xs):
        raise RuntimeError('no painted patch in the frozen frame')
    H, W = img.shape[:2]
    pad = 2
    c.colour_pick(((xs.min() + pad) / W, (ys.min() + pad) / H, (xs.max() - pad) / W, (ys.max() - pad) / H))
    c.colour_done()


def make_session(n_collect=6, n_control=2):
    """A session in GLOVE_SESSIONS from SESSION_UNIT's videos with a painted patch: n_collect collection trials worn
    with the patch, a colour-wrist session model trained on them (deploy.train, no leave-one-out), n_control
    control trials (dry run, a wrist from the patch; the last one with the c-hand lock). Returns the session name."""
    from bgclean import data as DA
    from glove_console import deploy
    from glove_console import session as SS
    from glove_console.console import Console
    row = DA.unit_row(SESSION_UNIT)
    tids = DA.trial_ids(row)[:n_collect + n_control]
    a_hand = C.a_hand_of(int(row['c_slot']))
    vid = Path(tempfile.mkdtemp(prefix='glove_patch_videos_'))
    paths = []
    for tid in tids:
        f = vid / f'{tid}.mp4'
        paint_patch(tid, f, int(row['a_slot']))
        paths.append(f)
    c = Console('collect')
    c.session_open(subject='SYN')
    c.set_params({'camera': str(paths[0]), 'task': row['task'], 'a_hand': a_hand, 'collect_mode': 'patch',
                  'countdown': 0.3, 'detectors': 1})
    _pick_patch(c)
    for f in paths[:n_collect]:
        c.set_params({'camera': str(f)})
        _run_trial(c)
    sess = c.session
    c.shutdown()
    names = [r['name'] for r in SS.trials(sess, kind='collect') if r['use']]
    pool = deploy.make_pool(2)
    try:
        deploy.train([(sess, n) for n in names], row['task'], a_hand, sess, a_input='colour', loo=False, pool=pool)
    finally:
        pool.terminate()
    k = Console('control')
    k.session_open(sess)
    k.load_model('session', sess, row['task'], a_hand)
    time.sleep(3)
    for j, f in enumerate(paths[n_collect:]):
        k.set_params({'camera': str(f), 'countdown': 0.3, 'detectors': 1, 'a_wrist': 'colour', 'dry_run': True,
                      'method': 'Staged-T-Linear', 'lock_c_hand': j == n_control - 1})
        _run_trial(k)
    k.shutdown()
    return sess


def check_session(session):
    """Control trials of `session` run with the colour wrist: the input rebuilt from landmarks.npy + patch.npy +
    the offset (wrist.compose, what deploy trains on) vs the policy_input.npy the console used."""
    import json
    from glove_console import session as SS
    from glove_console.wrist import compose
    rows = []
    folder = SS.folder(session)
    for d in sorted(folder.iterdir()):
        if not (d / 'policy_input.npy').exists() or not (d / 'patch.npy').exists():
            continue
        meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
        a_hand = SS.a_hand_of(meta)
        comp = compose(SS.landmarks(d, meta), np.load(d / 'patch.npy'), meta['a_wrist']['offset'], tuple(meta['wh']),
                       C.c_slot(a_hand), lock_c_hand=meta.get('lock_c_hand', False))
        pol = np.load(d / 'policy_input.npy')
        d_max = float(np.abs(comp - pol).max()) if comp.shape == pol.shape else np.inf
        patch = np.load(d / 'patch.npy')
        rows.append({'session': session, 'trial': d.name, 'frames': len(pol), 'lock_c_hand': meta.get('lock_c_hand'),
                     'offset': meta['a_wrist']['offset'], 'offset_src': meta['a_wrist'].get('offset_src'),
                     'patch_rate': float((~np.isnan(patch).any(1)).mean()),
                     'max_abs_diff': d_max, 'pass': d_max == 0.0})
        print(d.name, 'max |compose - policy_input|', d_max, flush=True)
    for d in sorted(folder.iterdir()):                                # the collection trials, for the record
        meta = SS.read_json(d / 'meta.json') if d.is_dir() else None
        if isinstance(meta, dict) and SS.kind_of(meta) == 'collect':
            s = meta.get('summary') or {}
            rows.append({'session': session, 'trial': d.name, 'frames': s.get('frames'), 'lock_c_hand': None,
                         'offset': None, 'offset_src': None, 'patch_rate': s.get('patch'), 'max_abs_diff': np.nan,
                         'pass': True, 'det_a': s.get('det_a'), 'det_c': s.get('det_c'),
                         'use': meta.get('use_for_training')})
    return rows


# ---------------------------------------------------------------------------
# training (O4): the session training flow on the paper data
# ---------------------------------------------------------------------------

TRAINING_UNITS = ['p2_bp_cL', 'p2_cs_cL', 'p2_bp_cR', 'p2_cs_cR']


def paper_session(units):
    """A session in GLOVE_SESSIONS whose collection trials are every S1 recording of the units' participant x task
    (S0's manifest, in order: also the ones S2 left out), bare hands, landmarks = S1 'raw', written as the collect
    page writes them (meta 'slots': 'anatomical'), once per a hand. Returns (session, {(task, a_hand): {folder:
    trial_id}})."""
    import json
    import pandas as pd
    from glove_console import session as SS
    man = pd.read_csv(BC.out_root() / 's0' / 'manifest.csv')
    p = units[0].split('_')[0]
    sess = SS.new_name(p.upper())
    SS.ensure(sess, p.upper())
    folder, n, names = SS.folder(sess), 0, {}
    for unit in units:
        _, task, c = unit.split('_')
        a_hand = C.a_hand_of(0 if c == 'cL' else 1)
        if (task, a_hand) in names:
            continue
        names[(task, a_hand)] = {}
        for tid in man[(man.participant == p) & (man.task == task)].sort_values('index').trial_id:
            raw, wh = _s1(tid)
            n += 1
            name = f'{n:03d}_{task}_a{a_hand}_collect'
            d = folder / name
            d.mkdir()
            np.save(d / 'landmarks.npy', raw)
            det = _det(raw).mean(0)
            cs = C.c_slot(a_hand)
            meta = {'kind': 'trial', 'role': 'collect', 'n': n, 'session': sess, 'slots': SS.SLOTS,
                    'subject': p.upper(), 'task': task, 'a_hand': a_hand, 'c_hand': 'L' if a_hand == 'R' else 'R',
                    'method': 'Record only', 'patch_worn': False, 'wh': list(wh), 'fps': C.FPS,
                    'use_for_training': True, 'notes': f'S1 landmarks of {tid} (check_online training)',
                    'summary': {'frames': len(raw), 'duration_s': len(raw) / C.FPS, 'det_L': float(det[0]),
                                'det_R': float(det[1]), 'det_c': float(det[cs]), 'det_a': float(det[1 - cs])}}
            (d / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
            names[(task, a_hand)][name] = tid
    return sess, names


def check_training(units, workers=4, threads=1):
    """Each unit trained from the paper session through deploy.train (what the training page runs: trial set as
    S2, k as S6, every leave-one-trial-out fold as S7) and compared with S2, S6 and S7 (original tempo).
    threads: BLAS / OpenMP threads per training worker. 1 as S7: R2 / RMSE must equal S7's exactly. 2 as the
    console (deploy.make_pool, train_worker.THREADS): BLAS sums in another order, so R2 / RMSE may differ in the
    last bits (criterion 1e-12) while the float32 predictions stay equal."""
    import pickle
    import pandas as pd
    from bgclean import data as DA
    from bgclean.policy import MODELS
    from glove_console import deploy
    from glove_console import session as SS
    from glove_console.deploy import paper_k
    sess, names = paper_session(units)
    # S7's per-unit files, read exactly: out/s7/units.csv went through a default (fast, last-bit) CSV parse
    # when S7 merged the units, so its RMSE can be one unit in the last place off
    s7 = pd.concat([pd.read_csv(C.PAPER_S7 / 'units' / f'{u}.csv', float_precision='round_trip') for u in units]
                   + [pd.read_csv(C.PAPER_S7 / 'lstm_units.csv')])           # T10 (Direct-LSTM)
    s7 = s7[s7.unit.isin(units)]
    s7 = s7[s7.tempo == 'none'].set_index(['unit', 'model'])
    rows = []
    if threads == 1:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(workers, initializer=_one_thread)
    else:
        pool = deploy.make_pool(workers)
    tol = 0.0 if threads == 1 else 1e-12
    try:
        for unit in units:
            _, task, c = unit.split('_')
            a_hand = C.a_hand_of(0 if c == 'cL' else 1)
            folders = names[(task, a_hand)]
            t0 = time.time()
            deploy.train([(sess, f) for f in folders], task, a_hand, sess, a_input='hand', loo=True,
                         log=lambda s: None, pool=pool)
            secs = time.time() - t0
            rep = SS.read_json(SS.report_file(sess, task, a_hand))
            loo = pickle.load(open(SS.loo_file(sess, task, a_hand), 'rb'))
            used = [folders[t.split('/', 1)[1]] for t in rep['trials']]
            s2 = DA.trial_ids(DA.unit_row(unit))
            d_pred = 0.0
            d_lstm = np.nan
            with np.load(C.PAPER_S7 / 'pred' / f'{unit}.npz') as z:
                for tr in loo['trials']:
                    tid = folders[tr['tid'].split('/', 1)[1]]
                    for m in MODELS:                                  # the loo file holds the scored frames only
                        ref = z[f'{tid}_none_pred_{m}'][np.asarray(tr['frames'])]
                        d_pred = max(d_pred, float(np.abs(np.asarray(tr['pred'][m], np.float32) - ref).max()))
                    if C.LSTM in tr['pred']:
                        ref = z[f'{tid}_none_pred_{C.LSTM}'][np.asarray(tr['frames'])].astype(float)
                        d_lstm = np.nanmax([d_lstm, float(np.abs(np.asarray(tr['pred'][C.LSTM]) - ref).max())])
            for m in [m for m in C.LEARNED if m in rep['r2']]:
                r2, rmse = rep['r2'][m], rep['rmse'][m]
                ref = s7.loc[(unit, m)]
                row = {'unit': unit, 'model': m, 'recordings': len(folders), 'trials': len(used),
                       'trials_as_S2': used == s2, 'k': rep['k'], 'k_S6': paper_k(unit),
                       'R2': r2, 'R2_S7': ref.R2, 'dR2': r2 - ref.R2, 'RMSE': rmse, 'RMSE_S7': ref.RMSE,
                       'dRMSE': rmse - ref.RMSE, 'max_abs_diff_pred_float32': d_pred, 'seconds': round(secs),
                       'threads': threads,
                       'pass': used == s2 and rep['k'] == paper_k(unit) and abs(r2 - ref.R2) <= tol
                       and abs(rmse - ref.RMSE) <= tol and d_pred == 0.0}
                if m == C.LSTM:                                       # fine-tuned again (own seeds, device): not
                    lstm = rep.get('lstm') or {}                      # T10's dropout draws, so R2 is near T10's
                    row.update(max_abs_diff_pred_float32=d_lstm, lstm_dev=lstm.get('dev'),
                               lstm_n_star=str(lstm.get('n_star')), lstm_pretrained=lstm.get('pretrained'),
                               pass_=used == s2 and abs(r2 - ref.R2) <= LSTM_TRAIN_DR2)
                    row['pass'] = row.pop('pass_')
                rows.append(row)
            n_m = len([m for m in C.LEARNED if m in rep['r2']])
            d7 = max(abs(r['dR2']) for r in rows[-n_m:] if r['model'] in MODELS)
            print(unit, f'{len(used)} of {len(folders)} recordings, as S2: {used == s2}, k {rep["k"]}',
                  f'max |dR2| {d7:.1e}, preds {d_pred:.1e}',
                  f'{C.LSTM} dR2 {rows[-1]["dR2"]:+.4f}' if rows[-1]['model'] == C.LSTM else f'no {C.LSTM}', flush=True)
    finally:
        pool.terminate()
    return rows


# ---------------------------------------------------------------------------
# latency (O6): the control page's timings
# ---------------------------------------------------------------------------

LATENCY_UNIT = 'p2_bp_cL'                                             # the online evaluation's unit (CO9-1b)


def _q(x, q):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


def trial_timings(d):
    """Timings of one recorded control trial (frames.csv, output.csv): frame rate, dropped frames, camera frame ->
    landmarks (detect_ms), policy compute, camera frame -> y-hat (latency_ms), output-tick intervals."""
    import pandas as pd
    fr = pd.read_csv(d / 'frames.csv')
    out = pd.read_csv(d / 'output.csv') if (d / 'output.csv').exists() else None
    pred = fr[fr.predicted == 1]
    dur = float(fr.t.iloc[-1] - fr.t.iloc[0]) if len(fr) > 1 else np.nan
    row = {'trial': d.name, 'frames': len(fr), 'duration_s': round(dur, 2),
           'fps': (len(fr) - 1) / dur if dur > 0 else np.nan, 'lost_share': float(fr.lost.mean()),
           'predicted_share': float(fr.predicted.mean()),
           'detect_ms_median': _q(fr.detect_ms, 50) if 'detect_ms' in fr else np.nan,
           'detect_ms_p95': _q(fr.detect_ms, 95) if 'detect_ms' in fr else np.nan,
           'compute_ms_median': _q(pred.compute_ms, 50), 'compute_ms_p95': _q(pred.compute_ms, 95),
           'latency_ms_median': _q(pred.latency_ms, 50), 'latency_ms_p95': _q(pred.latency_ms, 95),
           'latency_ms_max': _q(pred.latency_ms, 100)}
    if out is not None and len(out) > 2:
        dt = 1000 * np.diff(out.t.to_numpy(float))
        row.update(output_dt_ms_median=_q(dt, 50), output_dt_ms_p95=_q(dt, 95),
                   output_late_share=float((dt > 2000 / C.OUTPUT_HZ).mean()))
    return row


def _cpu_times():
    """(idle, total) CPU time of the whole machine (Windows GetSystemTimes), or None elsewhere."""
    if sys.platform != 'win32':
        return None
    import ctypes
    from ctypes import wintypes
    idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
        return None
    v = [(f.dwHighDateTime << 32) | f.dwLowDateTime for f in (idle, kern, user)]
    return v[0], v[1] + v[2]                                          # kernel time includes idle time


def check_latency(trials=3, detectors=2, wh=(1280, 720), camera=None, seconds=10.0, models=None):
    """The control page (dry run, no station) with LATENCY_UNIT's deployment bundle, each model on the same videos of
    the unit (the first `trials` of S2) played as a camera (vision.HandTracker.emulate_camera: resized to wh, real time,
    frames dropped when the `detectors` detection threads fall behind), or on camera index `camera` for `seconds` per
    trial (both hands in view). Order: one warm-up trial (not counted), then for each video the 8 models one after the
    other, so that a slow drift of the machine (background programs, heat) is spread over all models. Each trial also
    records the whole machine's CPU load (console included). Rows: one per trial, and one per model pooled over its
    trials (trial 'all')."""
    import pandas as pd
    from bgclean import data as DA
    from glove_console import deploy
    from glove_console import session as SS
    from glove_console.console import Console
    row = DA.unit_row(LATENCY_UNIT)
    if not (C.DEPLOY / f'{LATENCY_UNIT}.pkl').exists():
        deploy.build_paper(LATENCY_UNIT)
    import pickle
    models = models or C.methods_of(pickle.load(open(C.DEPLOY / f'{LATENCY_UNIT}.pkl', 'rb')))
    sources = [str(camera)] * trials if camera is not None else [str(_video(t)) for t in DA.trial_ids(row)[:trials]]
    sess = SS.new_name('LAT')
    SS.ensure(sess, 'LAT')
    k = Console('control')
    k.session_open(sess)
    k.load_model('paper', row['participant'], row['task'], C.a_hand_of(int(row['c_slot'])))
    time.sleep(3)                                                     # the model warm-up
    source = 'camera' if camera is not None else 'video as camera'
    rows = []

    def run(m, src):
        k.set_params({'camera': src, 'method': m, 'dry_run': True, 'countdown': 1.0, 'detectors': detectors,
                      'cam_w': wh[0], 'cam_h': wh[1]})
        k.cam.emulate_camera = None if camera is not None else wh
        before = {r['name'] for r in SS.trials(sess)}
        c0 = _cpu_times()
        _run_trial(k, seconds if camera is not None else 120.0)
        c1 = _cpu_times()
        new = [r['name'] for r in SS.trials(sess) if r['name'] not in before]
        if not new:
            print(m, src, 'no trial recorded', flush=True)
            return None
        load = 1 - (c1[0] - c0[0]) / (c1[1] - c0[1]) if c0 and c1 and c1[1] > c0[1] else np.nan
        return SS.folder(sess) / new[-1], load

    run(models[0], sources[0])                                        # warm-up: camera / detector start, caches
    for src in sources:
        for m in models:
            got = run(m, src)
            if got is None:
                continue
            d, load = got
            r = {'model': m, 'source': source, 'video': Path(src).name if camera is None else src,
                 'detectors': detectors, 'wh': f'{wh[0]}x{wh[1]}', **trial_timings(d), 'cpu_load': load}
            rows.append(r)
            print(m, r['video'], f"fps {r['fps']:.1f}, lost {r['lost_share']:.1%}, detect {r['detect_ms_median']:.0f} "
                  f"ms, compute {r['compute_ms_median']:.1f} ms, latency {r['latency_ms_median']:.0f} / "
                  f"{r['latency_ms_p95']:.0f} ms (median / p95), CPU {load:.0%}", flush=True)
    k.shutdown()
    for m in models:
        trial_rows = [r for r in rows if r['model'] == m]
        if not trial_rows:
            continue
        fr = pd.concat([pd.read_csv(SS.folder(sess) / r['trial'] / 'frames.csv') for r in trial_rows])
        pred = fr[fr.predicted == 1]
        rows.append({'model': m, 'source': source, 'video': f'{len(trial_rows)} trials', 'detectors': detectors,
                     'wh': f'{wh[0]}x{wh[1]}', 'trial': 'all', 'frames': len(fr),
                     'duration_s': float(sum(r['duration_s'] for r in trial_rows)),
                     'fps': float(np.mean([r['fps'] for r in trial_rows])), 'lost_share': float(fr.lost.mean()),
                     'predicted_share': float(fr.predicted.mean()),
                     'detect_ms_median': _q(fr.detect_ms, 50), 'detect_ms_p95': _q(fr.detect_ms, 95),
                     'compute_ms_median': _q(pred.compute_ms, 50), 'compute_ms_p95': _q(pred.compute_ms, 95),
                     'latency_ms_median': _q(pred.latency_ms, 50), 'latency_ms_p95': _q(pred.latency_ms, 95),
                     'latency_ms_max': _q(pred.latency_ms, 100),
                     'output_dt_ms_median': float(np.nanmedian([r.get('output_dt_ms_median', np.nan)
                                                                for r in trial_rows])),
                     'output_dt_ms_p95': float(np.nanmax([r.get('output_dt_ms_p95', np.nan) for r in trial_rows])),
                     'output_late_share': float(np.nanmean([r.get('output_late_share', np.nan) for r in trial_rows])),
                     'cpu_load': float(np.nanmedian([r['cpu_load'] for r in trial_rows]))})
    import platform
    for r in rows:
        r['pass'] = True                                              # a measurement, no criterion
        r['machine'] = platform.processor() or platform.machine()
    return rows


LATENCY_RESULT = BC.RESULTS / 'online' / 'latency.csv'               # committed: table O2 (O6)
LATENCY_COLS = ['source', 'model', 'detectors', 'wh', 'trials', 'frames', 'fps', 'lost_share', 'detect_ms_median',
                'detect_ms_p95', 'compute_ms_median', 'compute_ms_p95', 'latency_ms_median', 'latency_ms_p95',
                'latency_ms_max', 'output_dt_ms_median', 'output_dt_ms_p95', 'output_late_share', 'cpu_load', 'machine',
                'date']


def write_latency_result(rows, f=LATENCY_RESULT):
    """Table O2 (results/online/latency.csv): the per-model rows (trial 'all') of one latency run, replacing the
    earlier rows of the same source ('video as camera' / 'camera'), so a camera run is added next to the video run."""
    import datetime
    import pandas as pd
    new = pd.DataFrame([r for r in rows if r['trial'] == 'all'])
    if new.empty:
        return None
    new['trials'] = new.video.str.split(' ').str[0].astype(int)
    new['date'] = datetime.date.today().isoformat()
    for c in new.columns:
        if c.endswith('_ms_median') or c.endswith('_ms_p95') or c.endswith('_ms_max') or c == 'fps':
            new[c] = new[c].round(1)
        elif c.endswith('_share') or c == 'cpu_load':
            new[c] = new[c].round(4)
    new = new[LATENCY_COLS]
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[old.source != new.source.iloc[0]], new], ignore_index=True)
    new.to_csv(f, index=False)
    return f


# ---------------------------------------------------------------------------
# deploy (O5): the p1-p10 deployment bundles
# ---------------------------------------------------------------------------

def _deploy_unit(unit):
    _quiet()
    import pickle
    from bgclean import data as DA
    from bgclean.policy import MODELS
    from glove_console.deploy import FORMAT, offline_results, paper_k, paper_unit
    f = C.DEPLOY / f'{unit}.pkl'
    if not f.exists():
        return {'unit': unit, 'exists': False, 'pass': False}
    b = pickle.load(open(f, 'rb'))
    i = b['info']
    trials, info = paper_unit(unit)
    y = np.concatenate([t['none']['y'][t['none']['mask']] for t in trials])
    y_range = (float(np.percentile(y, 5)), float(np.percentile(y, 95)))
    s2 = DA.trial_ids(DA.unit_row(unit))
    r2 = offline_results(unit)
    tid = s2[0]
    raw, wh = _s1(tid)
    finite = {}
    ms = {}
    names = C.methods_of(b)
    for m in names:
        _predict({**b, 'info': {**i, 'wh': wh}}, m, raw[:30])         # first-call costs (imports: torch) untimed
        t0 = time.perf_counter()
        yh = _predict({**b, 'info': {**i, 'wh': wh}}, m, raw)
        ms[m] = 1000 * (time.perf_counter() - t0) / len(raw)
        ok = ~np.isnan(yh)
        finite[m] = bool(ok.any() and np.isfinite(yh[ok]).all())
    row = {'unit': unit, 'exists': True, 'format': b.get('format'), 'a_hand': i['a_hand'], 'c_slot': i['c_slot'],
           'a_hand_ok': i['a_hand'] == C.a_hand_of(info['c_slot']) and i['c_slot'] == info['c_slot'],
           'trials': len(i['tids']), 'trials_as_S2': list(i['tids']) == s2, 'k': int(i['k']), 'k_S6': paper_k(unit),
           'wh': 'x'.join(map(str, i['wh'])), 's': round(float(b['fit']['meta']['s']), 2),
           'y_lo': b['y_range'][0], 'y_hi': b['y_range'][1],
           'y_range_ok': np.allclose(b['y_range'], y_range),
           'offline_r2_as_S7': i.get('offline_r2') == r2 and len(r2) == len(C.LEARNED),
           'best_model_S7': max(r2, key=r2.get), 'best_r2_S7': max(r2.values()),
           'models': len(names), 'predicts_all_models': all(finite.values()), 'trial_run': tid,
           'ms_per_frame_max': round(max(ms.values()), 2), 'size_kB': round(f.stat().st_size / 1024)}
    lstm = b.get('lstm')
    if lstm:
        import json
        from bgclean import features as F
        t10 = [json.load(open(C.PAPER_S7 / 'lstm' / f'{info["source"]}_s{r}.json'))['n_star'] for r in range(3)]
        row.update(lstm_pretrained=lstm['pretrained'], lstm_n_star=str(lstm['n_star']), lstm_dev=lstm['dev'],
                   lstm_seconds=lstm['seconds'], lstm_ms_per_frame=round(ms[C.LSTM], 2),
                   lstm_ok=lstm['pretrained'] == info['source'] and lstm['n_star'] == t10 and len(lstm['runs']) == 3
                   and lstm['s'] == F.scale([t['none']['parts'] for t in trials]))
    row['pass'] = bool(row['format'] == FORMAT and row['a_hand_ok'] and row['trials_as_S2'] and row['k'] == row['k_S6']
                       and row['y_range_ok'] and row['offline_r2_as_S7'] and row['predicts_all_models']
                       and row['models'] == len(C.LEARNED) and row.get('lstm_ok', False))
    print(unit, 'pass' if row['pass'] else 'FAIL', flush=True)
    return row


def check_deploy(units, workers=1):
    """Every unit's deployment bundle (<BG_OUT>/deploy, glove_console/deploy.py): format, a hand and c slot, the
    trials of S2, k of S6, y range = 5th / 95th percentile of y on the scoring mask over all trials, S7's
    leave-one-out R2 attached, Direct-LSTM from T10's pretraining of the unit's participant (its n*, the S2 trials'
    s), the 8 models run frame by frame on the unit's first trial; then the control page loads
    one bundle per participant x task (Console.load_model 'paper')."""
    rows = _map(_deploy_unit, units, workers)
    from glove_console.console import Console
    k = Console('control')
    seen = set()
    for r in rows:
        p, task, _ = r['unit'].split('_')
        if (p, task) in seen or not r.get('exists'):
            continue
        seen.add((p, task))
        try:
            k.load_model('paper', p, task, r['a_hand'])
            info = k.model_info()
            r['control_page_load'] = f"ok: {info['name']}, a {k.p['a_hand']}, task {k.p['task']}"
            r['pass'] = r['pass'] and info['name'] == r['unit'] and k.p['a_hand'] == r['a_hand']
        except Exception as e:
            r['control_page_load'] = f'error: {e}'
            r['pass'] = False
    k.shutdown()
    return rows


# ---------------------------------------------------------------------------
# eval (O9)
# ---------------------------------------------------------------------------

def check_eval(seconds=2.0):
    """The evaluation mode (O9) through the control page's console: simulated station, the first S2 video of p2_bp_cL
    / p2_cs_cL played as a camera, pressurised trials of `seconds`. One row per checked rule."""
    import json
    from bgclean import data as DA
    from glove_console import eval_mode as EM
    from glove_console import session as SS
    from glove_console import web
    from glove_console.console import Console
    for t in EM.TASKS:
        if not (C.DEPLOY / f'{EM.bundle_name(t)}.pkl').exists():
            raise SystemExit(f'no deployment bundle {EM.bundle_name(t)} (python -m glove_console.deploy {EM.bundle_name(t)})')
    videos = {t: str(_video(DA.trial_ids(DA.unit_row(EM.bundle_name(t)))[0])) for t in EM.TASKS}
    sess = SS.new_name('EVAL')
    SS.ensure(sess, 'EVAL')
    k = Console('control')
    k.session_open(sess)
    _attach(k)
    k.cam.emulate_camera = (1280, 720)
    k.set_params({'countdown': 0.5, 'p_max': 30.0, 'p_min': 0.0, 'detectors': 2, 'cam_w': 1280, 'cam_h': 720,
                  'record': True})
    rows = []

    def row(name, ok, detail=''):
        rows.append({'check': name, 'pass': bool(ok), 'detail': str(detail)})
        print(('ok  ' if ok else 'FAIL'), name, detail, flush=True)

    def raises(fn, *a):
        try:
            fn(*a)
        except RuntimeError as e:
            return str(e)
        return None

    def tally(task, model):
        return next(r for r in k.eval.tally(task) if r['model'] == model)

    def cam(task):
        """The task's video as the camera, from its start (the videos last a few seconds)."""
        k.cam.stop()
        k.set_params({'camera': videos[task]})
        with k.lock:
            k.last_bgr = None
        k.camera_start()
        _wait(lambda: k.cam.running and k.last_bgr is not None, 10)

    def driven(trial):
        """The trial drove the outlet (output rows with a command) and its model predicted frames."""
        import pandas as pd
        f = SS.folder(sess) / trial
        if not (f / 'output.csv').exists() or not (f / 'frames.csv').exists():
            return False, 'no output.csv / frames.csv'
        o, fr = pd.read_csv(f / 'output.csv'), pd.read_csv(f / 'frames.csv')
        n_cmd, n_pred = int(o.loc[o['mode'] == 'trial', 'p_cmd'].notna().sum()), int(fr['predicted'].sum())
        return n_cmd > 0 and n_pred > 0, f'{n_cmd} output ticks with a command, {n_pred} frames predicted'

    def run(task, dry=False, cancel=False):
        """One trial on the task's video; returns the new trial folder's name (None if none was written)."""
        k.set_params({'dry_run': dry})
        cam(task)
        before = {r['name'] for r in SS.trials(sess)}
        if cancel:
            k.set_params({'countdown': 3.0})
            k.start()
            time.sleep(0.3)
            k.stop('check')
            k.set_params({'countdown': 0.5})
        else:
            k.start()
            _wait(lambda: k.mode == 'trial', 5, beat=k)
            _wait(lambda: False, seconds, beat=k)
            k.stop('check')
        _wait(lambda: k.mode in ('idle', 'estop'), 10, beat=k)
        _wait(lambda: {r['name'] for r in SS.trials(sess)} - before, 10)
        new = sorted({r['name'] for r in SS.trials(sess)} - before)
        return new[-1] if new else None

    # --- BP
    k.eval_set(on=True, task='bp')
    st = SS.read_json(SS.eval_state_file(sess), {})
    row('on: p2_bp_cL loaded, seed in eval_state.json', k.bundle_name == 'p2_bp_cL' and k.p['a_hand'] == 'R'
        and isinstance(st.get('seed'), int) and st['seed'] == k.eval.seed, f"seed {st.get('seed')}")
    other = next(m for m in C.LEARNED if m != k.p['method'])
    e1, e2 = raises(k.set_params, {'method': other}), raises(k.load_model, 'paper', 'p3', 'bp', 'R')
    row('model and method locked', e1 is not None and e2 is not None, f'{e1} | {e2}')
    k.set_params({'dry_run': False})
    cam('bp')
    e = raises(k.start)
    row('pressurised trial needs a draw', e is not None and '下一个' in e, e)
    d0 = run('bp', dry=True)
    row('dry run without a draw: free, not counted', d0 is not None and k.eval.draws == [], d0)
    d1 = k.eval_next()
    e = raises(k.eval_next)
    row('draw: its model chosen; no second draw while open', k.p['method'] == d1['model'] and e is not None,
        f"#{d1['n']} {d1['model']} | {e}")
    e = raises(k.eval_mark, 'success')
    row('a draw not run can only be voided', e is not None, e)
    dd = run('bp', dry=True)
    row('dry run with a draw open: not counted, draw still open', dd is not None and d1['state'] == 'drawn'
        and json.loads(Path(SS.folder(sess) / dd / 'meta.json').read_text(encoding='utf-8'))['method'] == d1['model'],
        dd)
    dc = run('bp', cancel=True)
    row('trial cancelled in the countdown: draw still open', d1['state'] == 'drawn' and k.mode == 'idle', dc)
    t1 = run('bp')
    m1 = SS.read_json(SS.folder(sess) / t1 / 'meta.json', {})
    ok, why = driven(t1)
    row('pressurised trial runs the drawn model; draw waits for the mark',
        d1['state'] == 'ran' and d1['trial'] == t1 and m1.get('method') == d1['model'] and not m1.get('dry_run')
        and ok, f'{t1}: {why}')
    k.set_params({'dry_run': False})
    cam('bp')
    e = raises(k.start)
    row('no pressurised trial before the mark', e is not None and '标记' in e, e)
    k.eval_mark('success')
    r = tally('bp', d1['model'])
    row('mark success', (r['success'], r['counted'], r['remaining']) == (1, 1, 9), r)
    k.eval_mark('failure')
    r = tally('bp', d1['model'])
    ok = (r['success'], r['failure'], r['counted'], r['remaining']) == (0, 1, 1, 9)
    k.eval_mark('void')
    r2 = tally('bp', d1['model'])
    ok2 = (r2['counted'], r2['void'], r2['remaining']) == (0, 1, 10)
    k.eval_mark('success')
    r3 = tally('bp', d1['model'])
    row('change the last mark: success -> failure -> void (slot back) -> success',
        ok and ok2 and (r3['success'], r3['counted'], r3['remaining']) == (1, 1, 9), f'{r} | {r2} | {r3}')
    d2 = k.eval_next()
    t2 = run('bp')
    k.eval_mark('failure')
    d3 = k.eval_next()
    k.eval_mark('void')
    r = tally('bp', d3['model'])
    row('failure counted; a draw voided before running returns its slot', d2['mark'] == 'failure'
        and d2['trial'] == t2 and d3['trial'] is None and r['pending'] == 0
        and r['remaining'] == 10 - r['counted'], f"#{d2['n']} {d2['model']} failure, #{d3['n']} {d3['model']} void")
    # --- task switch
    d4 = k.eval_next()
    e = raises(k.eval_set, True, 'cs')
    row('no task switch with a draw open', e is not None and k.eval_task == 'bp', e)
    k.eval_mark('void')
    k.eval_set(task='cs')
    row('task BO: p2_cs_cL loaded', k.bundle_name == 'p2_cs_cL' and k.eval_task == 'cs', k.bundle_name)
    # --- BO: one model failed 5 times -> terminated
    target, fails, successes, n_draws = None, 0, 0, 0
    while fails < EM.STOP_AFTER and n_draws < 400:
        d = k.eval_next()
        n_draws += 1
        if target is None:
            target = d['model']
        if d['model'] == target:
            run('cs')
            k.eval_mark('failure')
            fails += 1
        elif successes < 2:
            run('cs')
            k.eval_mark('success')
            successes += 1
        else:
            k.eval_mark('void')
    r = tally('cs', target)
    row('BO: 5 failures -> terminated (0 / 5)', r['terminated'] and r['remaining'] == 0
        and (r['success'], r['counted']) == (0, EM.STOP_AFTER), f'{target}: {r}, {n_draws} draws')
    k.eval_mark('success')
    r = tally('cs', target)
    k.eval_mark('failure')
    row('BO: changing the 5th mark lifts / restores the termination', not r['terminated'] and r['remaining'] == 5
        and tally('cs', target)['terminated'], r)
    drawn = []
    for _ in range(60):
        drawn.append(k.eval_next()['model'])
        k.eval_mark('void')
    row('terminated model never drawn again', target not in drawn and len(set(drawn)) == len(C.LEARNED) - 1,
        f'{len(drawn)} draws, {len(set(drawn))} models')
    ran = [d for d in k.eval.draws if d['trial']]
    bad = [d['trial'] for d in ran if SS.read_json(SS.folder(sess) / d['trial'] / 'meta.json', {}).get('method')
           != d['model'] or not driven(d['trial'])[0]]
    row('every trial run on a draw: its meta method = the drawn model, outlet driven, frames predicted', not bad,
        f'{len(ran)} trials' + (f'; bad {bad}' if bad else ''))
    tot = {t: sum(r['counted'] for r in k.eval.tally(t)) for t in EM.TASKS}
    row('tally per task', tot == {'bp': 2, 'cs': EM.STOP_AFTER + successes}
        and all(r['remaining'] + r['counted'] == EM.QUOTA for t in EM.TASKS for r in k.eval.tally(t)
                if not r['terminated']), tot)
    # --- mode off: free choice, not counted
    n = len(k.eval.draws)
    k.eval_set(on=False)
    k.load_model('paper', 'p2', 'cs', 'R')
    k.set_params({'method': 'Direct-GB'})
    t = run('cs')
    row('mode off: model free, pressurised trial not counted', t is not None and len(k.eval.draws) == n
        and k.eval.open() is None, t)
    k.eval_set(on=True, task='bp')
    row('mode on again: same draws and tally', len(k.eval.draws) == n and k.bundle_name == 'p2_bp_cL', n)
    snap = json.dumps(web.clean(k.snapshot()), ensure_ascii=False)
    row('page state carries the evaluation', '"eval"' in snap and json.loads(snap)['eval']['seed'] == k.eval.seed)

    # --- O10: records
    import copy
    import pandas as pd

    def meta_eval(trial):
        return (SS.read_json(SS.folder(sess) / trial / 'meta.json', {}) or {}).get('eval')

    def state():
        e = k.eval
        return (k.eval_on, k.eval_task, k.bundle_name, k.p['method'], e.seed, len(e.draws), e.open(),
                {t: e.tally(t) for t in EM.TASKS})

    k._eval_save(sync=True)
    ran = [d for d in k.eval.draws if d['trial']]
    bad = [d['trial'] for d in ran if (lambda b: not b or (b['task'], b['model'], b['mark'], b['draw'], b['n'], b['seed'])
                                       != (d['task'], d['model'], d['mark'], d['i'], d['n'], k.eval.seed))(meta_eval(d['trial']))]
    row('O10 meta.json eval of every trial run on a draw = its draw and mark (changed marks included)', not bad,
        f'{len(ran)} trials' + (f'; bad {bad}' if bad else ''))
    b = meta_eval(dc)
    row('O10 trial cancelled in the countdown: eval block without a mark; dry runs and mode-off trials: none',
        b is not None and b['mark'] is None and b['draw'] == d1['i'] and all(meta_eval(x) is None for x in (d0, dd, t)),
        f'{dc}: {b}')
    log = pd.read_csv(SS.eval_log_file(sess), keep_default_na=False)
    row('O10 eval_log.csv: one row per trial run on a draw, marks as in the state',
        list(log.trial) == [d['trial'] for d in ran] and list(log['mark']) == [d['mark'] for d in ran]
        and set(log.seed) == {k.eval.seed}, f'{len(log)} rows')
    st = SS.read_json(SS.eval_state_file(sess), {})
    row('O10 eval_state.json: seed, draws, remaining slots, terminated models, mode and task',
        st['seed'] == k.eval.seed and st['draws'] == k.eval.draws and st['on'] and st['task'] == k.eval_task
        and st['remaining'] == {t: {r['model']: r['remaining'] for r in k.eval.tally(t)} for t in EM.TASKS}
        and st['terminated'] == {'bp': [], 'cs': [target]}, f"terminated {st['terminated']}")
    # close the page with a trial run but not marked; a new console opens the session
    d5 = k.eval_next()
    t5 = run('bp')
    before = state()
    expect = EM.Evaluation(k.eval.seed, k.eval.models, copy.deepcopy(k.eval.draws))
    expect.mark('failure')
    expect_next = expect.draw('bp')['model']
    k.shutdown()
    time.sleep(1.0)
    k = Console('control')
    k.session_open(sess)
    _attach(k)
    k.cam.emulate_camera = (1280, 720)
    k.set_params({'countdown': 0.5, 'p_max': 30.0, 'p_min': 0.0, 'detectors': 2, 'cam_w': 1280, 'cam_h': 720})
    after = state()
    row('O10 page reopened: mode, task, model, seed, open draw, tally and remaining unchanged', before == after,
        f"open #{after[6]['n']} {after[6]['model']} {after[6]['state']} ({t5})" if after[6] else 'no open draw')
    k.eval_mark('failure')
    row("O10 mark after reopening reaches the trial's meta.json", (meta_eval(t5) or {}).get('mark') == 'failure'
        and d5['i'] == meta_eval(t5)['draw'], meta_eval(t5))
    nxt = k.eval_next()
    row('O10 the draws continue as without the restart', nxt['model'] == expect_next, f"#{nxt['n']} {nxt['model']}")
    k.eval_mark('void')
    before = state()
    other = SS.new_name('EVAL2')
    SS.ensure(other, 'EVAL2')
    k.session_open(other)
    no_eval = k.eval is None and not k.eval_on and not SS.eval_state_file(other).exists()
    k.session_open(sess)
    row('O10 another session has no evaluation; opening this one again restores it', no_eval and state() == before)
    k.shutdown()
    return rows


def check_today(seconds=2.0):
    """The evaluation straight from the control page (O12, CO12-1) in an empty GLOVE_SESSIONS: simulated station,
    p2_bp_cL's first S2 video as the camera. One row per checked rule."""
    from bgclean import data as DA
    from glove_console import eval_mode as EM
    from glove_console import regulator as RG
    from glove_console import session as SS
    from glove_console.console import Console
    if not (C.DEPLOY / f"{EM.bundle_name('bp')}.pkl").exists():
        raise SystemExit(f"no deployment bundle {EM.bundle_name('bp')} (python -m glove_console.deploy p2_bp_cL p2_cs_cL)")
    video = str(_video(DA.trial_ids(DA.unit_row(EM.bundle_name('bp')))[0]))
    rows = []

    def row(name, ok, detail=''):
        rows.append({'check': name, 'pass': bool(ok), 'detail': str(detail)})
        print(('ok  ' if ok else 'FAIL'), name, detail, flush=True)

    def folders():
        return sorted(f.name for f in C.SESSIONS.iterdir() if f.is_dir()) if C.SESSIONS.exists() else []

    def console():
        k = Console('control')
        _attach(k)
        k.cam.emulate_camera = (1280, 720)
        k.set_params({'countdown': 0.5, 'p_max': 30.0, 'p_min': 0.0, 'detectors': 2, 'cam_w': 1280, 'cam_h': 720,
                      'camera': video})
        return k

    def run(k, dry):
        k.set_params({'dry_run': dry})
        k.cam.stop()
        with k.lock:
            k.last_bgr = None
        k.camera_start()
        _wait(lambda: k.cam.running and k.last_bgr is not None, 10)
        before = {r['name'] for r in SS.trials(k.session)}
        k.start()
        _wait(lambda: k.mode == 'trial', 5, beat=k)
        _wait(lambda: False, seconds, beat=k)
        k.stop('check')
        _wait(lambda: k.mode in ('idle', 'estop'), 10, beat=k)
        _wait(lambda: {r['name'] for r in SS.trials(k.session)} - before, 10)
        new = sorted({r['name'] for r in SS.trials(k.session)} - before)
        return new[-1] if new else None

    # pyserial missing: the page's message
    saved = sys.modules.get('serial', False)
    sys.modules['serial'] = None                                      # import serial raises ImportError
    msgs = []
    for fn in (RG.list_ports, lambda: RG.Regulator('COM_CHECK')):
        try:
            fn()
            msgs.append('no error')
        except RuntimeError as e:
            msgs.append(str(e))
    if saved is False:
        del sys.modules['serial']
    else:
        sys.modules['serial'] = saved
    row('pyserial missing: ports and connect say how to install it', all(m == RG.NO_PYSERIAL for m in msgs), msgs[0])

    today = SS.new_name(EM.SOURCE)
    row('sessions folder empty at the start', folders() == [], folders())
    k = console()
    k.eval_set(on=False)
    row('evaluation mode off with no session: nothing created', folders() == [] and k.session is None, folders())
    k.eval_set(on=True, task='bp')
    _wait(lambda: (SS.read_json(SS.eval_state_file(today), {}) or {}).get('on'), 3)   # written in a thread
    st = SS.read_json(SS.eval_state_file(today), {})
    row(f"evaluation mode on with no session: today's {today} created and opened, p2_bp_cL loaded",
        folders() == [today] and k.session == today and (SS.folder(today) / 'session.json').exists()
        and SS.info(today).get('subject') == EM.SOURCE and k.bundle_name == 'p2_bp_cL' and k.eval_on
        and st.get('seed') == k.eval.seed and st.get('on'), f'{folders()}; seed {st.get("seed")}')
    r = k.session_today('p2')
    row("'new / open today's session' with p2 again: the same session, nothing new", r == {'name': today, 'new': False}
        and folders() == [today] and k.eval_on and k.session == today, r)
    # colours picked here go into the session
    k.cam.stop()
    k.camera_start()
    _wait(lambda: k.cam.running and k.last_bgr is not None, 10)
    k.colour_freeze()
    k.colour_pick((0.45, 0.45, 0.55, 0.55))
    k.colour_done()
    row('colours picked on the control page saved into the session (and as the last colour set)',
        SS.colours_file(today).exists() and C.COLOURS.exists(), SS.rel(SS.colours_file(today)))
    # draw, dry run, pressurised trial, mark
    d = k.eval_next()
    dry = run(k, True)
    t = run(k, False)
    meta = SS.read_json(SS.folder(today) / t / 'meta.json', {}) if t else {}
    k.eval_mark('success')
    ok = (dry is not None and dry.endswith('_dry') and t is not None and meta.get('method') == d['model']
          and not meta.get('dry_run') and (meta.get('eval') or {}).get('model') == d['model'])
    row('draw, dry run and pressurised trial in the new session; mark success', ok and d['mark'] == 'success',
        f"#{d['n']} {d['model']}: {dry}, {t}")
    before = (k.eval.seed, len(k.eval.draws), k.eval_task, {tk: k.eval.tally(tk) for tk in EM.TASKS})
    # the page closed and opened again (console running): unchanged
    row('page reopened, console running: session and evaluation unchanged',
        k.snapshot()['session'] == today and k.snapshot()['eval']['on'], today)
    k.shutdown()
    time.sleep(1.0)
    # an older session; the console restarted: the page opens today's session only (CO12-2)
    old = time.strftime('%Y%m%d', time.localtime(time.time() - 86400)) + '_p2'
    SS.ensure(old, 'p2')
    SS.write_json(SS.folder(old) / 'session.json', {'name': old, 'subject': 'p2', 'created': time.strftime(
        '%Y-%m-%d %H:%M:%S', time.localtime(time.time() + 60))})          # listed first (created later)
    k = console()
    sessions = SS.list_sessions()
    picks = [s for s in sessions if s['date'] == k.snapshot()['today']]   # control.js: today's only
    pick = (next((s for s in picks if s['models']), None) or picks[0])['name'] if picks else None
    k.session_open(pick)
    after = (k.eval.seed, len(k.eval.draws), k.eval_task, {tk: k.eval.tally(tk) for tk in EM.TASKS}) if k.eval else None
    row("console restarted: the page's rule opens today's session (not the newer-listed older one); evaluation, mode "
        'and colours restored', sessions[0]['name'] == old and pick == today and k.eval_on and after == before
        and k.bundle_name == 'p2_bp_cL' and k.colours_from == 'session', f'listed first {sessions[0]["name"]}; opened {pick}')
    k.shutdown()
    return rows


def check_glovetest():
    """The glove test (O13, CO13-1, CO13-2) with the simulated station in an empty GLOVE_SESSIONS: one row per checked
    rule."""
    import pandas as pd
    from glove_console import console as CN
    from glove_console import session as SS
    from glove_console.regulator import ADC_TIMEOUT_S
    rows = []

    def row(name, ok, detail=''):
        rows.append({'check': name, 'pass': bool(ok), 'detail': str(detail)})
        print(('ok  ' if ok else 'FAIL'), name, detail, flush=True)

    def raises(fn, *a):
        try:
            fn(*a)
        except RuntimeError as e:
            return str(e)
        return None

    def run(c, timeout=60.0):
        """Wait until the running test has ended and its files are written; returns its folder."""
        name = c.test['rec'].folder
        _wait(lambda: c.mode in ('idle', 'estop'), timeout, beat=c)
        _wait(lambda: 'end_reason' in (SS.read_json(name / 'meta.json', {}) or {}), 10)
        return name

    def files(d):
        return (pd.read_csv(d / 'adc.csv'), pd.read_csv(d / 'output.csv'), SS.read_json(d / 'meta.json', {}))

    def adc_rate(reg, seconds=1.0):
        n0 = reg.adc_n
        time.sleep(seconds)
        return (reg.adc_n - n0) / seconds

    class CountSim(_sim_class()):
        """CheckSim that counts requests sent and the most left unanswered at once."""
        sent = outstanding_max = 0

        def _request_adc(self):
            self.sent += 1
            self.outstanding_max = max(self.outstanding_max, self.sent - self.adc_n)
            super()._request_adc()

    c = _console('control')
    reg = CountSim(log=c.log)
    with c.lock:
        c.reg, c.out_on, c.last_mv = reg, False, None
    row('page defaults: sine, 0-50 kPa, period 4 s x 5, ADC 50 Hz during a test',
        (c.p['test_kind'], c.p['test_lo'], c.p['test_hi'], c.p['test_period'], c.p['test_cycles'], c.p['test_adc_hz'])
        == ('sine', 0.0, 50.0, 4.0, 5, C.ADC_TEST_HZ), {k: c.p[k] for k in CN.DEFAULTS if k.startswith('test_')})
    r0 = adc_rate(reg)
    row('ADC polled at 20 Hz outside a test', abs(r0 - C.ADC_HZ) <= 1.5, f'{r0:.1f} replies/s')

    # refusals
    c.set_params({'p_max': 60.0})
    e1 = raises(lambda: (c.set_params({'test_hi': 80.0}), c.test_start()))
    c.set_params({'test_hi': 50.0})
    e2 = raises(c.set_params, {'test_periods': '4, x'})
    c.set_params({'test_periods': '1, 0.1'})
    e3 = raises(c.test_start)
    c.set_params({'test_periods': '', 'test_lo': 50.0})
    e4 = raises(c.test_start)
    c.set_params({'test_lo': 0.0})
    reg.poll_adc = False
    e5 = raises(c.test_start)
    reg.poll_adc = True
    row('refused: highest above p_max, a list that does not parse, a period < 0.2 s, lowest >= highest, ADC off',
        all(e is not None for e in (e1, e2, e3, e4, e5)) and c.mode == 'idle' and c.session is None, ' | '.join(
            str(e)[:30] for e in (e1, e2, e3, e4, e5)))

    # one sine, no session open
    c.set_params({'p_max': 100.0, 'test_kind': 'sine', 'test_lo': 10.0, 'test_hi': 40.0, 'test_period': 2.0,
                  'test_cycles': 3, 'test_periods': ''})
    reg.sent = reg.outstanding_max = 0
    c.test_start()
    today = SS.new_name('p2')
    during = adc_rate(reg, 2.0)
    d1 = run(c)
    a, o, m = files(d1)
    g = m.get('glovetest') or {}
    row("no session open: today's <date>_p2 created, the test recorded into NNN_glovetest_sine",
        c.session == today and d1.parent.name == today and d1.name.endswith('_glovetest_sine')
        and sorted(x.name for x in d1.iterdir()) == ['adc.csv', 'meta.json', 'output.csv'], f'{today}/{d1.name}')
    dt = a.t.diff().dropna()
    row('adc.csv: one row per reply, ~50 Hz, times and seq increasing, no gap (99 % of intervals < 25 ms, all < 60 ms)',
        abs(g['adc']['hz_reached'] - 50) <= 1.0 and a.t.is_monotonic_increasing and a.seq.is_monotonic_increasing
        and a.seq.diff().dropna().eq(1).all() and len(a) == g['adc']['n'] and dt.quantile(0.99) < 0.025
        and dt.max() < 0.06,
        f"{len(a)} rows, {g['adc']['hz_reached']} Hz, interval median {dt.median() * 1000:.1f} ms, "
        f"99 % {dt.quantile(0.99) * 1000:.1f} ms, max {dt.max() * 1000:.1f} ms")
    ot = o.t.diff().dropna()
    wave = o[o['mode'] == 'test']
    expect = 10.0 + 30.0 * (0.5 - 0.5 * np.cos(2 * np.pi * (wave.t % 2.0) / 2.0))
    row('output.csv complete: a row every 20 ms over 6 s, target = the sine 10-40 kPa (max slope 47 kPa/s < 150: '
        'command = target after the first ramp)', abs(len(wave) - 300) <= 3 and ot.max() < 0.03
        and float((wave.p_target - expect).abs().max()) < 0.01                 # t is stored to 0.1 ms
        and float((wave.p_cmd - wave.p_target).abs()[wave.t > 0.2].max()) < 0.01,
        f"{len(wave)} test rows, tick median {ot.median() * 1000:.1f} ms, max {ot.max() * 1000:.1f} ms, "
        f"|target - sine(t)| max {float((wave.p_target - expect).abs().max()):.4f} kPa, "
        f"|cmd - target| after 0.2 s max {float((wave.p_cmd - wave.p_target).abs()[wave.t > 0.2].max()):.4f} kPa")
    row('meta glovetest: waveform, kPa, periods, outlet, rate limit, ADC set and reached',
        (g['kind'], g['lo_kpa'], g['hi_kpa'], g['periods_s'], g['cycles'], g['outlet'], g['rate_kpa_s'],
         g['adc']['hz_set'], g['adc']['hz_normal']) == ('sine', 10.0, 40.0, [2.0], 3, C.OUTLET, 150.0, 50.0, C.ADC_HZ)
        and g['rate_limited_periods_s'] == [] and abs(g['max_slope_kpa_s'][0] - np.pi * 30 / 2) < 1e-9
        and m['end_reason'] == '测试完成', {k: g[k] for k in ('kind', 'lo_kpa', 'hi_kpa', 'periods_s', 'max_slope_kpa_s')})
    after = adc_rate(reg)
    row('ADC back at 20 Hz after the test; one request at a time at 50 Hz',
        abs(during - 50) <= 2 and abs(after - C.ADC_HZ) <= 1.5 and reg.adc_hz == C.ADC_HZ and reg.adc_sink is None
        and reg.outstanding_max == 0, f'during {during:.1f}/s, after {after:.1f}/s, requests unanswered when the next '
        f'was sent: max {reg.outstanding_max}')

    # a list of periods: segments, vented pauses, the rate limit
    c.set_params({'test_lo': 0.0, 'test_hi': 60.0, 'test_cycles': 2, 'test_periods': '2, 1, 0.5'})
    n_log = c.log_seq
    c.test_start()
    warn = [x[2] for x in c.logs if x[0] > n_log and '超过速率限制' in x[2]]
    d2 = run(c)
    a, o, m = files(d2)
    g = m['glovetest']
    segs = g['segments']
    ok_seg = [(s['period_s'], s['t0'], s['t1']) for s in segs] == [(2.0, 0.0, 4.0), (1.0, 6.0, 8.0), (0.5, 10.0, 11.0)]
    w = o[o['mode'] == 'test']
    vent = w[((w.t >= 4.0) & (w.t < 6.0)) | ((w.t >= 8.0) & (w.t < 10.0))]
    row('period list 2, 1, 0.5 s x 2: segments with 2 s vented between (target 0 kPa, u empty), 11 s in all',
        ok_seg and g['duration_s'] == 11.0 and g['pause_s'] == C.TEST_PAUSE_S and len(vent) >= 195
        and (vent.p_target == 0).all() and vent.u.isna().all() and abs(len(w) - 550) <= 4,
        f'{len(w)} test rows, {len(vent)} vented; segments {[(s["period_s"], s["t0"], s["t1"]) for s in segs]}')
    steps = w.p_cmd.diff().abs().dropna()
    lim = [round(np.pi * 60 / per, 1) for per in (2.0, 1.0, 0.5)]
    row('rate limit unchanged (<= 3 kPa per tick); periods whose sine slope exceeds 150 kPa/s are flagged (log, meta)',
        steps.max() <= 150.0 / C.OUTPUT_HZ + 1e-9 and g['rate_limited_periods_s'] == [1.0, 0.5] and len(warn) == 1,
        f'max {steps.max():.3f} kPa per tick; slopes {lim} kPa/s; flagged {g["rate_limited_periods_s"]}')
    gap = a.t.diff().dropna()
    row('adc.csv over the whole list: ~50 Hz, increasing, no gap (as above)', abs(g['adc']['hz_reached'] - 50) <= 1.0
        and a.t.is_monotonic_increasing and gap.quantile(0.99) < 0.025 and gap.max() < 0.06,
        f"{len(a)} rows, {g['adc']['hz_reached']} Hz, 99 % {gap.quantile(0.99) * 1000:.1f} ms, "
        f"max {gap.max() * 1000:.1f} ms")

    # a station that answers slowly: polled as fast as it answers, never more than one request waiting
    reg.adc_delay = 0.03
    reg.sent = reg.outstanding_max = 0
    c.set_params({'test_periods': '', 'test_period': 2.0, 'test_cycles': 2})
    c.test_start()
    d3 = run(c)
    g = SS.read_json(d3 / 'meta.json', {})['glovetest']
    reg.adc_delay = 0.0
    row('station answering after 30 ms: ADC rate = what it answers (<= 33 Hz), never a request sent before the last '
        'was answered, recorded', 20 <= g['adc']['hz_reached'] <= 34 and reg.outstanding_max == 0,
        f"{g['adc']['hz_reached']} Hz reached of {g['adc']['hz_set']:g} set, requests unanswered when the next was "
        f"sent: "
        f"max {reg.outstanding_max}, timeout {ADC_TIMEOUT_S} s")

    # manual: the level follows the page
    c.set_params({'test_kind': 'manual', 'test_hi': 20.0})
    c.test_start()
    _wait(lambda: abs((c.p_out or 0) - 20) < 0.01, 3, beat=c)
    c.set_params({'test_hi': 45.0})
    t45 = _wait(lambda: abs((c.p_out or 0) - 45) < 0.01, 3, beat=c)
    c.stop('check')
    d4 = run(c)
    row('manual: held at the highest pressure, which follows the page live; recorded as glovetest_manual',
        t45 is not None and d4.name.endswith('_glovetest_manual'), f'20 -> 45 kPa in {t45:.2f} s' if t45 else 'no')

    # E-STOP and browser heartbeat during a test
    c.set_params({'test_kind': 'sine', 'test_lo': 0.0, 'test_hi': 50.0, 'test_period': 4.0, 'test_cycles': 5})
    c.test_start()
    _wait(lambda: False, 1.0, beat=c)
    c.estop('check')
    ok = c.mode == 'estop' and reg.mv is None and not c.out_on
    _wait(lambda: False, 1.0)
    d5 = sorted(x for x in SS.folder(today).iterdir() if x.is_dir())[-1]
    m5 = SS.read_json(d5 / 'meta.json', {})
    r5 = adc_rate(reg)
    c.reset_estop()
    row('E-STOP during a test: valves off at once, latched; the test recorded with the reason; ADC back to 20 Hz',
        ok and '急停' in (m5.get('end_reason') or '') and (d5 / 'adc.csv').exists() and abs(r5 - C.ADC_HZ) <= 1.5
        and reg.adc_sink is None, f"{d5.name}: {m5.get('end_reason')}; ADC {r5:.1f}/s")
    c.test_start()
    _wait(lambda: False, 1.0, beat=c)
    t_last = time.time()
    with c.lock:
        c.heartbeat = t_last
    t_end = _wait(lambda: c.mode != 'test', 5)
    d6 = run(c)
    m6 = SS.read_json(d6 / 'meta.json', {})
    row('browser heartbeat stops during a test: ending after 2 s, outlet off, recorded with the reason',
        t_end is not None and 2.0 <= t_end <= 2.15 and c.mode == 'idle' and not c.out_on and reg.mv is None
        and m6.get('end_reason') == '浏览器断开' and reg.adc_hz == C.ADC_HZ,
        f'ending after {t_end:.2f} s; {d6.name}: {m6.get("end_reason")}')

    # a silent station at the raised rate
    c.test_start()
    _wait(lambda: False, 0.5, beat=c)
    reg.silent = True
    t_es = _wait(lambda: c.mode == 'estop', 4, beat=c)
    reg.silent = False
    row('station silent during a test at 50 Hz: E-STOP 2.0-2.1 s after its last reply',
        t_es is not None and 1.95 <= t_es <= 2.15 and '无应答' in c.estop_reason, f'after {t_es:.2f} s ({c.estop_reason})')
    c.reset_estop()
    c.shutdown()
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('check', choices=('safety', 'parts', 'policies', 'vision', 'hands', 'realtime', 'colour',
                                      'session', 'training', 'latency', 'deploy', 'eval', 'today', 'glovetest'))
    ap.add_argument('items', nargs='*', help='parts, vision, hands: trial ids; policies, realtime, colour: units; '
                                             'session: a session name (none: build a synthetic one)')
    ap.add_argument('--all', action='store_true', help='every trial / unit (vision: all 286 S1 trials)')
    ap.add_argument('--folds', nargs='*', type=int)
    ap.add_argument('--detectors', type=int, default=None, help='vision: 1 (default); realtime: 2 (default)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--trials', type=int, default=3, help='latency: videos per model')
    ap.add_argument('--camera', type=int, help='latency: a camera index instead of the videos (both hands in view)')
    ap.add_argument('--seconds', type=float, default=10.0, help='latency with --camera: seconds per trial')
    ap.add_argument('--threads', type=int, default=1, choices=(1, 2),
                    help='training: BLAS threads per training worker (1 as S7, exact; 2 as the console)')
    a = ap.parse_args()
    if a.check == 'safety':
        print('sessions in', C.SESSIONS)
        rows = check_safety()
    elif a.check == 'parts':
        rows = check_parts(kept_trials() if a.all else a.items or ['p3_bp_02'], a.workers)
    elif a.check == 'policies':
        rows = check_policies(all_units() if a.all else a.items or ['p2_bp_cL'], a.folds, a.workers)
    elif a.check == 'vision':
        import pandas as pd_
        trials = list(pd_.read_csv(BC.out_root() / 's0' / 'manifest.csv').trial_id) if a.all else a.items or ['p2_bp_03']
        rows = check_vision(trials, a.detectors or 1, a.workers)
    elif a.check == 'hands':
        rows = check_hands(kept_trials() if a.all else a.items or ['p2_bp_03'])
    elif a.check == 'realtime':
        rows = check_realtime(all_units() if a.all else a.items or ['p2_bp_cL'], a.detectors or 2, a.workers)
    elif a.check == 'colour':
        rows = check_colour(a.items or COLOUR_UNITS, a.workers)
    elif a.check == 'training':
        print('sessions in', C.SESSIONS)
        rows = check_training(a.items or TRAINING_UNITS, max(a.workers, 2), a.threads)
    elif a.check == 'deploy':
        rows = check_deploy(all_units() if a.all or not a.items else a.items, a.workers)
    elif a.check == 'eval':
        print('sessions in', C.SESSIONS)
        rows = check_eval()
    elif a.check == 'today':
        print('sessions in', C.SESSIONS)
        rows = check_today()
    elif a.check == 'glovetest':
        print('sessions in', C.SESSIONS)
        rows = check_glovetest()
    elif a.check == 'latency':
        print('sessions in', C.SESSIONS)
        rows = check_latency(a.trials, a.detectors or 2, camera=a.camera, seconds=a.seconds)
        print('table O2 ->', write_latency_result(rows))
    else:
        session = a.items[0] if a.items else make_session()
        print('session', session, 'in', C.SESSIONS)
        rows = check_session(session)
    df = pd.DataFrame(rows)
    f = out_dir() / f'{a.check}.csv'
    df.to_csv(f, index=False)
    ok = df['pass'].all() if 'pass' in df else df['identical'].all() if 'identical' in df else True
    print(f'{len(df)} rows -> {f}; {"all pass" if ok else "FAILURES"}')


if __name__ == '__main__':
    main()
