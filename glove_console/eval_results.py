"""PO3: results of the online evaluation sessions (decisions CO9-1a, CO9-1c, CO9-1d, CO9-2); description only.

A session in evaluation mode keeps three records of every draw: the row of eval_log.csv, the draw in
eval_state.json (with the page's tally and the terminated models) and the 'eval' entry of the trial's meta.json.
check() compares them and lists every disagreement; nothing is corrected here.

Counting (CO9-1c, CO9-2): per task and model, the trials marked success or failure count (void does not, its quota
is returned); quota 10; a model is terminated in a task when its first 5 counted trials are all failures.
A pressurised trial is a trial folder whose meta carries 'eval' and that has frames (a countdown cancelled before the
go leaves a folder with meta.json and an empty video only; it is listed, not counted).

Per trial (trial_row):
  duration_s      go to the stop (last output row in mode 'trial'); the release after it ('ending') is not counted
  estop           an E-stop ended the trial or happened in it (end_reason or events containing '急停')
  patch_lost      share of the frames in which colours were looked for and no patch was found (frames.csv)
  c_undetected    share of the frames without the c hand in the policy input (frames.csv det_c). Not meta's
                  summary det_c: that is read from landmarks.npy, whose slots are MediaPipe's own when only one
                  hand is seen (the gloved a hand is mostly not), so it swaps between trials
  p_cmd_med/max   command pressure (output.csv p_cmd, kPa) over the trial and its release, median and maximum
  p_meas_max      measured pressure (output.csv p_meas: the last ADC reply held, kPa), maximum
Event times of a trial (event_times, figures O4-O7), with p_max of the trial's mapping; rule 'first' (tasks.md):
  open    0.3 s after the go (glove released)
  close   the command first above 50 % of p_max (start of closing)
  peak    the measured pressure's maximum
  release after the peak, the command first below 50 % of p_max
rule 'grasp' (the command can touch 50 % briefly before the grasp, and the measured maximum can fall just before the
release): open as above; grasp / hold / grasp_end = start, middle and end of the longest stretch with the command
above 50 % of p_max (end: its first sample below, or the last sample).
rule 'state' (state_times, CPO3-1c; figures O4, O5): representative open / closed moments, from y-hat and the pressure:
  open    y-hat maximum before the command first exceeds 50 % of p_max
  hold    middle of the longest stretch with the command above 50 % of p_max
  partial y-hat maximum between the end of that stretch and the next stretch of at least HOLD_S; kept only when it is
          at least MIN_GAP x the trial's duration from every other moment
  reopen  after the command last falls below 50 % of p_max and the measured pressure is below it too (the glove
          deflates later than the command falls), the y-hat maximum
Crop box (crop_box, figures O4, O5): the bounding box, over the whole trial, of the c hand in the policy input, the
a hand when MediaPipe found it and the patch, plus a margin; in px of the video (not mirrored).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

QUOTA, STOP_AFTER = 10, 5
COUNTED = ('success', 'failure')
OPEN_S = 0.3                       # event 'open': this long after the go
HOLD_S = 0.5                       # rule 'state': a stretch above CLOSE_FRAC this long is a hold
MIN_GAP = 0.15                     # rule 'state': smallest distance of two moments, share of the duration
CLOSE_FRAC = 0.5                   # events 'close' / 'release': command crossing this share of p_max
TASK_LABEL = {'bp': 'BP', 'cs': 'BO'}


def is_eval_session(folder: Path) -> bool:
    """A session with an evaluation log and at least one draw."""
    f = Path(folder) / 'eval_state.json'
    return (Path(folder) / 'eval_log.csv').exists() and f.exists() and bool(read_json(f).get('draws'))


def read_json(f: Path) -> dict:
    return json.load(open(f, encoding='utf-8'))


def load(folder: Path):
    """(state, log, metas): eval_state.json, eval_log.csv and {trial folder name: meta} of every trial with 'eval'."""
    folder = Path(folder)
    state = read_json(folder / 'eval_state.json')
    log = pd.read_csv(folder / 'eval_log.csv', dtype={'trial': str})
    metas = {}
    for f in sorted(folder.glob('[0-9][0-9][0-9]_*/meta.json')):
        m = read_json(f)
        if isinstance(m.get('eval'), dict):
            metas[f.parent.name] = m
    return state, log, metas


def has_frames(folder: Path) -> bool:
    f = Path(folder) / 'frames.csv'
    return f.exists() and f.stat().st_size > 0 and len(pd.read_csv(f, usecols=['t'])) > 0


def counted_runs(log: pd.DataFrame) -> dict:
    """{(task, model): [marks of the counted trials in draw order]} from eval_log.csv."""
    out = {}
    for (task, model), g in log.sort_values('draw').groupby(['task', 'model']):
        out[(task, model)] = [m for m in g['mark'] if m in COUNTED]
    return out


def terminated(marks: list) -> bool:
    """CO9-1c: the first STOP_AFTER counted trials are all failures."""
    return len(marks) >= STOP_AFTER and all(m == 'failure' for m in marks[:STOP_AFTER])


def check(folder: Path) -> list:
    """Disagreements between eval_log.csv, eval_state.json and the trials' meta 'eval'; quota and termination rule.
    One dict per finding: {'session', 'what', 'detail'}; empty when all agree."""
    folder = Path(folder)
    state, log, metas = load(folder)
    s = folder.name
    out = []

    def bad(what, detail):
        out.append({'session': s, 'what': what, 'detail': detail})

    draws = {d['i']: d for d in state.get('draws', [])}
    for _, r in log.iterrows():
        d = draws.get(int(r['draw']))
        if d is None:
            bad('log draw not in state', f"draw {r['draw']}")
        else:
            for k_log, k_st in (('task', 'task'), ('model', 'model'), ('mark', 'mark'), ('trial', 'trial'), ('n', 'n')):
                if str(r[k_log]) != str(d.get(k_st)):
                    bad('log vs state', f"draw {r['draw']} {k_log}: log {r[k_log]} state {d.get(k_st)}")
        m = metas.get(str(r['trial']))
        if m is None:
            bad('log trial without meta eval', f"draw {r['draw']} trial {r['trial']}")
            continue
        e = m['eval']
        for k in ('task', 'model', 'mark', 'draw', 'n'):
            if str(r[k]) != str(e.get(k)):
                bad('log vs meta', f"draw {r['draw']} {k}: log {r[k]} meta {e.get(k)}")
        if m.get('method') != r['model']:
            bad('meta method vs model', f"trial {r['trial']}: method {m.get('method')} model {r['model']}")
        if not has_frames(folder / str(r['trial'])):
            bad('counted trial without frames', f"trial {r['trial']}")
    logged = set(log['trial'].astype(str))
    for name, m in metas.items():
        if name not in logged:
            why = 'cancelled before the go (no frames)' if not has_frames(folder / name) else 'has frames'
            bad('meta eval not in log', f"trial {name} (draw {m['eval'].get('draw')}, mark {m['eval'].get('mark')}): "
                                        f"{why}, end {m.get('end_reason')}")
    for i, d in draws.items():
        if d.get('mark') is None:
            bad('draw not marked', f"draw {i} {d['task']} {d['model']} ({d.get('state')})")
    runs = counted_runs(log)
    quota = int(state.get('quota', QUOTA))
    for task in ('bp', 'cs'):
        tally = {t['model']: t for t in state.get('tally', {}).get(task, [])}
        term = set(state.get('terminated', {}).get(task, []))
        for model in state.get('models', []):
            marks = runs.get((task, model), [])
            if len(marks) > quota:
                bad('over quota', f'{task} {model}: {len(marks)} counted > {quota}')
            if terminated(marks) != (model in term):
                bad('termination rule', f'{task} {model}: first {STOP_AFTER} counted {marks[:STOP_AFTER]}, '
                                        f"state terminated {model in term}")
            if terminated(marks) and len(marks) > STOP_AFTER:
                bad('ran past termination', f'{task} {model}: {len(marks)} counted')
            t = tally.get(model, {})
            ours = {'success': marks.count('success'), 'failure': marks.count('failure'),
                    'void': int(((log.task == task) & (log.model == model) & (log.mark == 'void')).sum()),
                    'counted': len(marks)}
            for k, v in ours.items():
                if t and int(t.get(k, -1)) != v:
                    bad('tally vs log', f'{task} {model} {k}: state {t.get(k)} log {v}')
    return out


def complete(state: dict) -> bool:
    """Every quota of both tasks used up (finished or terminated) and no draw left unmarked."""
    rem = state.get('remaining', {})
    return (bool(rem) and all(v == 0 for t in rem.values() for v in t.values())
            and all(d.get('mark') is not None for d in state.get('draws', [])))


def read_trial(folder: Path):
    """(meta, frames, output) of one trial folder."""
    folder = Path(folder)
    return (read_json(folder / 'meta.json'), pd.read_csv(folder / 'frames.csv'), pd.read_csv(folder / 'output.csv'))


def duration(out: pd.DataFrame) -> float:
    tr = out[out['mode'] == 'trial']
    return float(tr.t.iloc[-1]) if len(tr) else float('nan')


def is_estop(meta: dict) -> bool:
    return ('急停' in str(meta.get('end_reason') or '')
            or any('急停' in str(e.get('label', '')) for e in meta.get('events', [])))


def trial_row(folder: Path, log_row: pd.Series) -> dict:
    """One row of eval_trials.csv (see the module docstring)."""
    folder = Path(folder)
    meta, fr, out = read_trial(folder)
    looked = fr['n_colours'].notna() if 'n_colours' in fr else pd.Series(False, index=fr.index)
    p_cmd = out['p_cmd'].astype(float)
    return {'session': meta['session'], 'trial': folder.name, 'task': log_row['task'],
            'task_label': TASK_LABEL[log_row['task']], 'draw': int(log_row['draw']), 'draw_in_task': int(log_row['n']),
            'model': log_row['model'], 'mark': log_row['mark'], 'counted': log_row['mark'] in COUNTED,
            'duration_s': duration(out), 'estop': is_estop(meta), 'end_reason': meta.get('end_reason'),
            'events': '; '.join(str(e.get('label')) for e in meta.get('events', [])),
            'frames': len(fr), 'frames_lost': float(fr['lost'].mean()) if 'lost' in fr else float('nan'),
            'patch_lost': float(fr.loc[looked, 'patch_x'].isna().mean()) if looked.any() else float('nan'),
            'c_undetected': float(1 - fr['det_c'].mean()),
            'p_max_kpa': float(meta['mapping']['p_max']),
            'p_cmd_med_kpa': float(np.nanmedian(p_cmd)) if p_cmd.notna().any() else float('nan'),
            'p_cmd_max_kpa': float(np.nanmax(p_cmd)) if p_cmd.notna().any() else float('nan'),
            'p_meas_max_kpa': float(out['p_meas'].max()), 'video': (folder / 'video.mp4').exists(),
            'notes': meta.get('notes') or ''}


def summary(trials: pd.DataFrame, models: list) -> pd.DataFrame:
    """eval_summary.csv: per session x task x model, in the fixed model order."""
    rows = []
    for (s, task), g in trials.groupby(['session', 'task'], sort=False):
        for model in models:
            d = g[g.model == model].sort_values('draw')
            marks = list(d.loc[d.counted, 'mark'])
            n, k = len(marks), marks.count('success')
            rows.append({'session': s, 'task': task, 'task_label': TASK_LABEL[task], 'model': model,
                         'success': k, 'counted': n, 'rate': k / n if n else float('nan'),
                         'terminated': terminated(marks), 'void': int((d['mark'] == 'void').sum()),
                         'estop': int(d['estop'].sum()), 'patch_lost_median': float(d['patch_lost'].median()),
                         'c_undetected_median': float(d['c_undetected'].median()),
                         'duration_median_s': float(d.loc[d.counted, 'duration_s'].median())})
    return pd.DataFrame(rows)


def first_cross(t: np.ndarray, x: np.ndarray, level: float, above: bool, after: float = -np.inf):
    """First t >= after at which x is above (or below) level; NaN of x counts as 0 (output off). None if never."""
    x = np.nan_to_num(np.asarray(x, float), nan=0.0)
    ok = (t >= after) & ((x > level) if above else (x < level))
    return float(t[ok][0]) if ok.any() else None


def longest_run(t: np.ndarray, x: np.ndarray, level: float):
    """(start, end) of the longest stretch with x above level (NaN = 0); end = t of its first sample below, or the
    last t. None if x never exceeds level."""
    above = np.nan_to_num(np.asarray(x, float), nan=0.0) > level
    if not above.any():
        return None
    d = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)        # ends: index after the run
    i = int(np.argmax(t[np.minimum(ends, len(t) - 1)] - t[starts]))
    return float(t[starts[i]]), float(t[min(ends[i], len(t) - 1)])


def event_times(out: pd.DataFrame, p_max: float, rule: str = 'first') -> dict:
    """Rule 'first': {'open', 'close', 'peak', 'release'}; rule 'grasp': {'open', 'grasp', 'hold', 'grasp_end'};
    s from the go (see the module docstring); None when not found."""
    t = out.t.values.astype(float)
    cmd = out.p_cmd.values.astype(float)
    lvl = CLOSE_FRAC * p_max
    if rule == 'grasp':
        r = longest_run(t, cmd, lvl)
        return {'open': OPEN_S, 'grasp': None if r is None else r[0], 'hold': None if r is None else (r[0] + r[1]) / 2,
                'grasp_end': None if r is None else r[1]}
    close = first_cross(t, cmd, lvl, True)
    meas = out.p_meas.values.astype(float)
    peak = float(t[np.nanargmax(meas)]) if np.isfinite(meas).any() else None
    release = None if peak is None else first_cross(t, cmd, lvl, False, after=peak)
    return {'open': OPEN_S, 'close': close, 'peak': peak, 'release': release}


def runs_above(t: np.ndarray, x: np.ndarray, level: float) -> list:
    """[(start, end)] of every stretch with x > level (end: its first sample not above, or the last sample)."""
    a = np.concatenate([[0], (x > level).astype(int), [0]])
    e = np.flatnonzero(np.diff(a)).reshape(-1, 2)
    return [(float(t[i]), float(t[min(j, len(t) - 1)])) for i, j in e]


def state_times(fr: pd.DataFrame, out: pd.DataFrame, p_max: float) -> dict:
    """Rule 'state': {'open', 'hold', 'partial', 'reopen'}, s from the go (see the module docstring); None when not
    found. y-hat is read at the frames that are in video.mp4."""
    t = out.t.values.astype(float)
    lvl = CLOSE_FRAC * p_max
    res = dict.fromkeys(('open', 'hold', 'partial', 'reopen'))
    runs = runs_above(t, out.p_cmd.values.astype(float), lvl)
    if not runs:
        return res
    kept = fr[(fr['lost'] == 0) & fr.y_hat.notna()] if 'lost' in fr else fr[fr.y_hat.notna()]

    def y_max(lo, hi):
        q = kept[(kept.t >= lo) & (kept.t <= hi)]
        return float(q.t[q.y_hat.idxmax()]) if len(q) else None

    main = max(runs, key=lambda r: r[1] - r[0])
    res['open'] = y_max(0, runs[0][0])
    res['hold'] = (main[0] + main[1]) / 2
    low = t[(t >= runs[-1][1]) & (out.p_meas.values.astype(float) < lvl)]
    if len(low):
        res['reopen'] = y_max(low[0], t[-1])
    later = [r for r in runs if r[0] >= main[1] and r[1] - r[0] >= HOLD_S]
    if later:
        p = y_max(main[1], later[0][0])
        others = [v for v in res.values() if v is not None]
        if p is not None and min(abs(p - v) for v in others) >= MIN_GAP * duration(out):
            res['partial'] = p
    return res


def video_frame_of(fr: pd.DataFrame, t: float) -> tuple:
    """(video frame index, its t): video.mp4 holds the frames of frames.csv with lost == 0, in order."""
    kept = fr[fr['lost'] == 0] if 'lost' in fr else fr
    i = int(np.argmin(np.abs(kept.t.values - t)))
    return i, float(kept.t.values[i])


def hands_px(folder: Path, a_hand: str, wh) -> tuple:
    """Per frame, in px of the video (mirrored x undone): c hand (n, 21, 2) of the policy input (NaN when absent),
    a hand (n, 21, 2) of MediaPipe (the detected landmark slot that is not the c hand; NaN when absent)."""
    folder = Path(folder)
    raw = np.load(folder / 'landmarks.npy')
    pol = np.load(folder / 'policy_input.npy') if (folder / 'policy_input.npy').exists() else raw
    c = 1 if a_hand == 'L' else 0
    W, H = float(wh[0]), float(wh[1])

    def px(p):
        return np.stack([(1.0 - p[..., 0]) * W, p[..., 1] * H], -1)

    cp = px(pol[:, c, :, :2])
    cp[~pol[:, c].reshape(len(pol), -1).any(1)] = np.nan
    ap = np.full_like(cp, np.nan)
    for s in (0, 1):
        det = raw[:, s].reshape(len(raw), -1).any(1)
        same = np.all(np.isclose(raw[:, s], pol[:, c]), axis=(1, 2))
        use = det & ~same & np.isnan(ap[:, 0, 0])
        ap[use] = px(raw[use, s, :, :2])
    return cp, ap


def patch_px(fr: pd.DataFrame, wh) -> np.ndarray:
    """(n, 2) patch position in px of the video (mirrored x undone); NaN when not found."""
    return np.stack([float(wh[0]) - fr['patch_x'].values.astype(float), fr['patch_y'].values.astype(float)], -1)


def crop_box(points: np.ndarray, wh, margin: float, aspect: float = None) -> tuple:
    """(x0, y0, x1, y1) int px: bounding box of points (n, 2; NaN ignored) widened by margin px on every side, then
    (aspect = width / height) grown about its centre to that aspect, clipped to the frame."""
    p = points[np.isfinite(points).all(1)]
    x0, y0 = p.min(0) - margin
    x1, y1 = p.max(0) + margin
    if aspect:
        w, h = x1 - x0, y1 - y0
        if w / h < aspect:
            cx, w = (x0 + x1) / 2, h * aspect
            x0, x1 = cx - w / 2, cx + w / 2
        else:
            cy, h = (y0 + y1) / 2, w / aspect
            y0, y1 = cy - h / 2, cy + h / 2
    W, H = wh
    return (int(max(0, np.floor(x0))), int(max(0, np.floor(y0))), int(min(W, np.ceil(x1))), int(min(H, np.ceil(y1))))
