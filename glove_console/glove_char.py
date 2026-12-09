"""Glove characterisation from the control page's sine glove tests (PO2; decisions CPO2-1, CPO2-2a).

A glove test is a session folder NNN_glovetest_sine (O13, recorder.py):
    meta.json   'glovetest': lo_kpa, hi_kpa, periods_s, cycles, segments, duration_s, p_max, rate_kpa_s, smooth_tau,
                adc (rate reached); 'end_reason'
    output.csv  one row per 50 Hz output tick: t (s from the test's start), p_target, p_cmd (sent, after the rate
                limit), ...
    adc.csv     every ADC reply of the station: t when it arrived (same clock), seq, p_meas (kPa of the outlet)
The command c(t) is p_cmd, linear between the ticks; the measured pressure m is used at its own sample times (no
resampling except for the cross-correlation and the cycle profile).

Used tests: sine, a single segment (one period), that ran to the planned end (the last tick within two ticks of
duration_s). Others are listed with the reason (stopped, E-stop). Cycles: the whole periods after the first,
k = 1 .. cycles - 1, window [kT, (k + 1)T); the first cycle starts from an empty glove.

Per test
    rest        the pressure in the glove at rest: median of m over t < REST_S (the command is below 1 % of its
                range there and the glove has not responded yet); real pressure, not a sensor offset (the user
                checked, CPO2-2b), so the reported overshoot and RMSE are the raw ones
    delay       lag of m behind c: peak of their circular cross-correlation (means removed) over the used cycles,
                both linearly interpolated onto a GRID_HZ grid, lags 0 .. MAX_LAG_S, parabola through the peak
                (CPO2-1). For a sine command this is the delay of m's fundamental.
    rmse        sqrt(mean((m - c)^2)) over the samples of the used cycles, c interpolated at the sample times
                (CPO2-1); rmse_rest the same for m - rest (kept in the csv only, CPO2-2b)
    adc         replies in the used cycles, their rate and intervals
Per cycle
    peak, trough            max and min of m in the window (kPa)
    overshoot               peak - hi (kPa; % of hi - lo)
    overshoot_rest          peak - rest - (hi - lo): the same relative to the pressure at rest (csv only)
    trough_rest             trough - rest: what is left in the glove at the command's minimum
    gain                    (peak - trough) / (hi - lo)
    level delays            time from the command crossing a level of its range to m crossing the same level of
                            its own swing (trough + q (peak - trough)), linear interpolation between samples,
                            searched within a quarter period of the command's crossing; a pure delay d gives d for
                            every level:
                              onset_delay    rising, q = 0.1 (the glove starts to fill after the minimum)
                              rise_delay     rising, q = 0.5
                              release_delay  falling, q = 0.9 (the glove starts to empty after the maximum)
                              fall_delay     falling, q = 0.5
    hyst_mid                m on the falling branch minus m on the rising branch, both at the times the command
                            crosses its mid level (kPa); a pure delay d gives g (hi - lo) sin(2 pi d / T)
    over_run                longest stretch with m above the console's over-pressure limit p_max + margin (each
                            sample held until the next); the console E-stops after 0.3 s above it

The ADC sample is taken by the station between the request and the reply; m is timed when the reply arrived, so
the delays include part of the reply's transmission (at most the reply interval, about 30 ms on the station).

Run:  python scripts/po2_glove_char.py  (reads glove_sessions/, writes results/online/glove_char*.csv, out/po2/)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REST_S = 0.2              # rest window at the start of a test (s)
GRID_HZ = 1000.0          # grid of the cross-correlation and the cycle profile
MAX_LAG_S = 1.0           # delay search range (s)
PROFILE_HZ = 50.0         # cycle profile grid (s within the cycle)
MARGIN_KPA = 15.0         # over-pressure margin of the console (console.DEFAULTS['margin'])
OVER_HOLD_S = 0.3         # the console E-stops after this long above p_max + margin


def load(folder):
    """(meta, output ticks t / c, adc samples t / m) of one glove test folder."""
    folder = Path(folder)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    o = pd.read_csv(folder / 'output.csv')
    o = o[o['mode'] == 'test'].dropna(subset=['t', 'p_cmd'])
    a = pd.read_csv(folder / 'adc.csv').dropna(subset=['t', 'p_meas'])
    return (meta, o['t'].to_numpy(float), o['p_cmd'].to_numpy(float), o['p_target'].to_numpy(float),
            a['t'].to_numpy(float), a['p_meas'].to_numpy(float))


def usable(meta, tc):
    """'' if the test is analysed, else the reason it is not."""
    g = meta.get('glovetest') or {}
    if g.get('kind') != 'sine':
        return f"kind {g.get('kind')}"
    if len(g.get('segments') or []) != 1:
        return 'several periods'
    if int(g.get('cycles') or 0) < 2:
        return 'fewer than 2 cycles'
    if len(tc) == 0 or tc[-1] < float(g['duration_s']) - 2 / 50.0:
        end = f'{tc[-1]:.2f}' if len(tc) else '0'
        return f"ended at {end} s of {float(g['duration_s']):g} s: {meta.get('end_reason', '')}"
    return ''


def crossing(t, x, level, t0, t1, rising):
    """First time in [t0, t1] where x crosses level upwards (rising) or downwards, linear between samples."""
    s = np.flatnonzero((t >= t0) & (t <= t1))
    if len(s) < 2:
        return np.nan
    ts, xs = t[s], x[s] - level
    hit = (xs[:-1] < 0) & (xs[1:] >= 0) if rising else (xs[:-1] > 0) & (xs[1:] <= 0)
    if not hit.any():
        return np.nan
    i = int(np.argmax(hit))
    return float(ts[i] + (0 - xs[i]) / (xs[i + 1] - xs[i]) * (ts[i + 1] - ts[i]))


def xcorr_delay(tc, c, tm, m, t0, t1, max_lag=MAX_LAG_S, fs=GRID_HZ):
    """Lag (s) of m behind c: peak of the circular cross-correlation over [t0, t1) (whole periods)."""
    g = np.arange(t0, t1, 1 / fs)
    a, b = np.interp(g, tc, c), np.interp(g, tm, m)
    a, b = a - a.mean(), b - b.mean()
    r = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), len(a))     # r[k] = sum_j a[j] b[j + k]
    L = min(int(round(max_lag * fs)), len(a) // 2)
    k = int(np.argmax(r[:L + 1]))
    off = 0.0
    if 0 < k < L:
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (k + off) / fs


def longest_above(tm, m, level, t0, t1):
    """Longest stretch (s) in [t0, t1) with m above level, each sample held until the next sample."""
    s = np.flatnonzero((tm >= t0) & (tm < t1))
    if not len(s):
        return np.nan
    nxt = np.append(tm[s[1:]], tm[s[-1] + 1] if s[-1] + 1 < len(tm) else tm[s[-1]])
    best = run = 0.0
    for dt, up in zip(nxt - tm[s], m[s] > level):
        run = run + dt if up else 0.0
        best = max(best, run)
    return float(best)


def analyse(folder, session=''):
    """(test row, cycle rows, data) of one glove test folder; data: the arrays for traces and profiles, None if the
    test is not used."""
    folder = Path(folder)
    meta, tc, c, ct, tm, m = load(folder)
    g = meta.get('glovetest') or {}
    lo, hi = float(g.get('lo_kpa', np.nan)), float(g.get('hi_kpa', np.nan))
    T = float((g.get('periods_s') or [np.nan])[0])
    adc = g.get('adc') or {}
    row = {'session': session or folder.parent.name, 'test': folder.name, 'kind': g.get('kind'), 'lo_kpa': lo,
           'hi_kpa': hi, 'period_s': T, 'cycles': g.get('cycles'), 'p_max': g.get('p_max'),
           'rate_kpa_s': g.get('rate_kpa_s'), 'max_slope_kpa_s': (g.get('max_slope_kpa_s') or [np.nan])[0],
           'smooth_tau': g.get('smooth_tau'), 'station_sim': adc.get('station_sim'), 'adc_hz_set': adc.get('hz_set'),
           'end_reason': meta.get('end_reason'), 'm_max_kpa': float(np.max(m)) if len(m) else np.nan}
    why = usable(meta, tc)
    row['used'], row['excluded'] = not why, why
    if why:
        return row, [], None
    A = hi - lo
    n = int(g['cycles'])
    t0, t1 = T, n * T
    rest = float(np.median(m[tm < REST_S])) if (tm < REST_S).any() else np.nan
    over = float(g['p_max']) + MARGIN_KPA
    sel = (tm >= t0) & (tm < t1)
    cm = np.interp(tm[sel], tc, c)
    dt = np.diff(tm[sel]) * 1000
    row.update({
        'rest_kpa': rest, 'cycles_used': n - 1,
        'delay_s': xcorr_delay(tc, c, tm, m, t0, t1),
        'rmse_kpa': float(np.sqrt(np.mean((m[sel] - cm) ** 2))),
        'rmse_rest_kpa': float(np.sqrt(np.mean((m[sel] - rest - cm) ** 2))),
        'rate_limited_kpa': float(np.max(np.abs(ct - c))),             # target - sent: 0 if the limit never acted
        'adc_n': int(sel.sum()), 'adc_hz': float((sel.sum() - 1) / (tm[sel][-1] - tm[sel][0])),
        'adc_dt_ms_median': float(np.median(dt)), 'adc_dt_ms_p95': float(np.percentile(dt, 95)),
        'adc_dt_ms_max': float(dt.max()), 'over_limit_kpa': over})
    cyc = []
    for k in range(1, n):
        w = (tm >= k * T) & (tm < (k + 1) * T)
        if not w.any():
            continue
        peak, trough = float(m[w].max()), float(m[w].min())

        def level_delay(q, rising):
            half = (k * T, k * T + T / 2) if rising else (k * T + T / 2, (k + 1) * T)
            tcx = crossing(tc, c, lo + q * A, *half, rising)
            return crossing(tm, m, trough + q * (peak - trough), tcx - T / 4, tcx + T / 4, rising) - tcx, tcx

        onset, _ = level_delay(0.1, True)
        rise, cr = level_delay(0.5, True)
        release, _ = level_delay(0.9, False)
        fall, cf = level_delay(0.5, False)
        cyc.append({'session': row['session'], 'test': folder.name, 'lo_kpa': lo, 'hi_kpa': hi, 'period_s': T,
                    'cycle': k + 1, 't0_s': k * T, 'peak_kpa': peak, 'trough_kpa': trough,
                    'overshoot_kpa': peak - hi, 'overshoot_pct': 100 * (peak - hi) / A,
                    'overshoot_rest_kpa': peak - rest - A, 'overshoot_rest_pct': 100 * (peak - rest - A) / A,
                    'trough_rest_kpa': trough - rest, 'gain': (peak - trough) / A,
                    'onset_delay_s': onset, 'rise_delay_s': rise, 'release_delay_s': release, 'fall_delay_s': fall,
                    'hyst_mid_kpa': float(np.interp(cf, tm, m) - np.interp(cr, tm, m)),
                    'over_run_s': longest_above(tm, m, over, k * T, (k + 1) * T)})
    data = {'tc': tc, 'c': c, 'tm': tm, 'm': m, 'T': T, 'n': n, 'lo': lo, 'hi': hi, 'rest': rest}
    return row, cyc, data


def profile(datas, fs=PROFILE_HZ):
    """Cycle profile of one amplitude: the used cycles of all its tests on a grid of s within the cycle; command,
    and mean, min, max of m (each cycle interpolated onto the grid)."""
    T = datas[0]['T']
    ph = np.arange(0, T + 1e-9, 1 / fs)
    ms = []
    for d in datas:
        for k in range(1, d['n']):
            ms.append(np.interp(k * T + ph, d['tm'], d['m']))
    ms = np.array(ms)
    d0 = datas[0]
    cmd = np.interp(d0['T'] + ph, d0['tc'], d0['c'])
    return pd.DataFrame({'t_in_cycle_s': ph, 'cmd_kpa': cmd, 'meas_mean_kpa': ms.mean(0),
                         'meas_min_kpa': ms.min(0), 'meas_max_kpa': ms.max(0), 'cycles': len(ms)})


def summary(tests, cycles):
    """Per amplitude (lo, hi, period): tests and cycles used; per-test metrics as median [min, max] over the tests,
    per-cycle metrics over the pooled cycles."""
    u = tests[tests.used]
    keys = ['lo_kpa', 'hi_kpa', 'period_s']
    rows = []
    for key, gt in u.groupby(keys):
        gc = cycles.merge(gt[['session', 'test']], on=['session', 'test'])
        r = dict(zip(keys, key))
        r.update({'tests': len(gt), 'cycles': len(gc), 'sessions': ' '.join(sorted(gt.session.unique()))})
        for col in ('rest_kpa', 'delay_s', 'rmse_kpa', 'rmse_rest_kpa', 'adc_hz', 'adc_dt_ms_median'):
            r[col], r[col + '_min'], r[col + '_max'] = gt[col].median(), gt[col].min(), gt[col].max()
        for col in ('peak_kpa', 'trough_kpa', 'overshoot_kpa', 'overshoot_pct', 'overshoot_rest_kpa',
                    'overshoot_rest_pct', 'trough_rest_kpa', 'gain', 'onset_delay_s', 'rise_delay_s',
                    'release_delay_s', 'fall_delay_s', 'hyst_mid_kpa', 'over_run_s'):
            r[col], r[col + '_min'], r[col + '_max'] = gc[col].median(), gc[col].min(), gc[col].max()
        r['cycles_over_hold'] = int((gc.over_run_s > OVER_HOLD_S).sum())
        rows.append(r)
    return pd.DataFrame(rows)
