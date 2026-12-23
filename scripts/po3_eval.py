"""PO3: online evaluation results (decisions CO9-1a, CO9-1c, CO9-1d, CO9-2): success counts, per-trial description,
and the inputs of table O3 and figures O3-O7. Description only, no tests (CO9-1a).

Sessions: every session folder with eval_log.csv and at least one draw, or those given. The paper's sessions (column
in_paper, table O3, figures O3-O7) are --formal, by default the complete ones (every quota used up, no draw left
unmarked). For each session the three records of the draws are compared (glove_console.eval_results.check) and every
disagreement is listed in eval_checks.csv; nothing is corrected.

Figure inputs (p/figures.py), from the formal sessions:
  O4, O5  example trial per task: the successful trial with video.mp4 whose duration is the median (closest to it;
          the earlier draw of a tie), or --trial-bp / --trial-bo. Frame times: --events state (default, CPO3-1c):
          open before closing, middle of the longest hold, open again after the release, and a partial release
          between two holds when it is far enough from the others (eval_results.state_times). Earlier rules:
          --events first (4 frames): 1 open (0.3 s after the
          go), 2 close (command first above 50 % of p_max), 3 peak (measured pressure maximum), 4 release (after 3,
          command first below 50 % of p_max); --events grasp: 2-4 = start, middle and end of the longest stretch
          with the command above 50 % of p_max; --n-frames 3 drops 3; --frames-bp / --frames-bo give times (s). Each
          frame is the video frame nearest the time, cropped to one box for the trial: the bounding box of the c hand
          (policy input), the a hand (MediaPipe, when found) and the patch over the whole trial, widened on every
          side by --margin x the frame height (the glove reaches about a glove length beyond the wrist patch, which
          a margin in c-hand lengths does not cover when the c hand is seen edge-on), clipped to the frame; --aspect
          grows it to a width / height. Written as png crops of the video (not mirrored) and the overlay points in
          crop px; p/figures.py draws the overlay.
  O6, O7  the command pressure of the counted trials of the models of a task with 10 / 10 successes (--model-bp /
          --model-bo, one or more; default: every one), aligned at the trial's close time ('close') or over the
          trial's duration ('norm'); the median over trials on a grid, drawn where at least half of the trials have
          data.
Figures O4-O7 stay drafts (written to <BG_OUT>/po3/drafts/ by p/figures.py) until --confirmed: the user has checked
the example frames and crop and chosen the models and the alignment (tasks.md PO3).

Input:  glove_sessions/<session>/ (eval_log.csv, eval_state.json, NNN_*/meta.json, frames.csv, output.csv,
        landmarks.npy, policy_input.npy, video.mp4); committed except video.mp4 (CT0-3)
Output: results/online/eval_trials.csv     one row per pressurised evaluation trial (see eval_results.trial_row)
        results/online/eval_summary.csv    per session x task x model: successes, counted, rate, terminated, ...
        results/online/eval_checks.csv     disagreements between the records (empty: none)
        <BG_OUT>/po3/params.json, example_<task>_trace.csv, example_<task>_frames.csv, example_<task>_overlay.csv,
        example_<task>_<k>.png, commands_<task>.csv, commands_<task>_median.csv

Run:  python scripts/po3_eval.py
      python scripts/po3_eval.py --align norm --trial-bo 20261209_p2test2/075_cs_aR_Staged-rel-GMR \\
          --frames-bo 0.3,4.24,6.22,11.0 --confirmed      (the paper's figures: CPO3-1b, CPO3-1c, CPO3-1d)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from glove_console import config as GC  # noqa: E402
from glove_console import eval_results as E  # noqa: E402

MODELS = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-GMR', 'Staged-T-GMR', 'Staged-rel-GMR',
          'Direct-GB', 'Direct-LSTM']
EVENTS = {'state': ('open', 'hold', 'partial', 'reopen'),
          'first': ('open', 'close', 'peak', 'release'),
          'grasp': ('open', 'grasp', 'hold', 'grasp_end')}
GRID = {'close': 0.02, 'norm': 0.005}        # median grid step: s (aligned at close) / share of the duration


def fmt_times(s):
    return None if s is None else [float(v) for v in s.split(',')]


def pick_example(trials: pd.DataFrame, task: str) -> pd.Series:
    """The successful trial with video of the task whose duration is closest to their median (earlier draw on a tie)."""
    d = trials[(trials.task == task) & (trials['mark'] == 'success') & trials.video & trials.in_paper]
    d = d.assign(gap=(d.duration_s - d.duration_s.median()).abs()).sort_values(['gap', 'session', 'draw'])
    return d.iloc[0]


def read_frames(video: Path, idx: list) -> dict:
    cap = cv2.VideoCapture(str(video))
    out, i = {}, 0
    want = set(idx)
    while want - set(out):
        ok, img = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = img
        i += 1
    cap.release()
    return out


def example(root: Path, row: pd.Series, n_frames: int, times, margin: float, aspect: float, rule: str,
            out: Path) -> dict:
    """Writes the inputs of figure O4 / O5 for one trial; returns what was chosen (for params.json)."""
    folder = root / row.session / row.trial
    meta, fr, op = E.read_trial(folder)
    op = op[op['mode'] == 'trial']
    p_max = float(meta['mapping']['p_max'])
    ev = E.state_times(fr, op, p_max) if rule == 'state' else E.event_times(op, p_max, rule)
    missing = []
    if times is None:
        names = [e for e in EVENTS[rule] if not (rule != 'state' and n_frames == 3 and e in ('peak', 'hold'))]
        missing = [e for e in names if ev[e] is None]
        sel = [(e, ev[e]) for e in names if ev[e] is not None]
    else:
        sel = [(f'given {i + 1}', float(t)) for i, t in enumerate(times)]
    wh = meta['wh']
    cp, ap = E.hands_px(folder, meta['a_hand'], wh)
    pp = E.patch_px(fr, wh)
    box = E.crop_box(np.concatenate([cp.reshape(-1, 2), ap.reshape(-1, 2), pp]), wh, margin * wh[1], aspect)
    x0, y0, x1, y1 = box
    vid = [E.video_frame_of(fr, t) for _, t in sel]
    imgs = read_frames(folder / 'video.mp4', [v for v, _ in vid])
    kept = fr[fr['lost'] == 0].index.values
    task = row.task
    for f in out.glob(f'example_{task}_[0-9].png'):         # an earlier run may have written more frames
        f.unlink()
    frames, overlay = [], []
    for k, ((name, t), (vi, vt)) in enumerate(zip(sel, vid), 1):
        cv2.imwrite(str(out / f'example_{task}_{k}.png'), imgs[vi][y0:y1, x0:x1])
        fi = int(kept[vi])                                   # row of frames.csv (and of the landmark arrays)
        frames.append({'k': k, 'event': name, 't_event_s': t, 't_frame_s': vt, 'video_frame': vi, 'frames_row': fi,
                       'file': f'example_{task}_{k}.png', 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})
        for part, pts in (('c', cp[fi]), ('a', ap[fi])):
            if np.isfinite(pts).all():
                overlay += [{'k': k, 'part': part, 'joint': j, 'x': float(p[0] - x0), 'y': float(p[1] - y0)}
                            for j, p in enumerate(pts)]
        if np.isfinite(pp[fi]).all():
            overlay.append({'k': k, 'part': 'patch', 'joint': 0, 'x': float(pp[fi, 0] - x0),
                            'y': float(pp[fi, 1] - y0)})
    pd.DataFrame(frames).to_csv(out / f'example_{task}_frames.csv', index=False)
    pd.DataFrame(overlay).to_csv(out / f'example_{task}_overlay.csv', index=False, float_format='%.2f')
    trace = pd.concat([pd.DataFrame({'signal': 'y_hat', 't_s': fr.t, 'value': fr.y_hat}),
                       pd.DataFrame({'signal': 'p_cmd', 't_s': op.t, 'value': op.p_cmd}),
                       pd.DataFrame({'signal': 'p_meas', 't_s': op.t, 'value': op.p_meas})], ignore_index=True)
    trace.assign(p_max_kpa=p_max).to_csv(out / f'example_{task}_trace.csv', index=False, float_format='%.5g')
    return {'session': row.session, 'trial': row.trial, 'model': row.model, 'draw': int(row.draw),
            'duration_s': float(row.duration_s), 'p_max_kpa': p_max, 'events': ev,
            'frames': [f['event'] for f in frames],
            'not_found': missing, 'box_px': list(box)}


def commands(root: Path, trials: pd.DataFrame, task: str, models: list, out: Path) -> dict:
    """Writes the command pressure of the counted trials of each model (long) and the medians; returns per model the
    trials without a close time."""
    rows, meds, none = [], [], {}
    for model in models:
        d = trials[(trials.task == task) & (trials.model == model) & trials.counted & trials.in_paper]
        curves = []
        for _, r in d.sort_values(['session', 'draw']).iterrows():
            meta, _, op = E.read_trial(root / r.session / r.trial)
            op = op[op['mode'] == 'trial']
            t, p = op.t.values.astype(float), op.p_cmd.values.astype(float)
            dur = E.duration(op)
            tc = E.event_times(op, float(meta['mapping']['p_max']))['close']
            if tc is None:
                none.setdefault(model, []).append(r.trial)
            rows.append(pd.DataFrame({'model': model, 'session': r.session, 'trial': r.trial, 'draw': int(r.draw),
                                      'mark': r['mark'], 't_s': t, 't_close_s': tc,
                                      't_rel_s': t - tc if tc is not None else np.nan, 't_norm': t / dur,
                                      'p_cmd_kpa': p}))
            curves.append((t, p, tc, dur))
        for align in ('close', 'norm'):
            xs = [(t - tc) if align == 'close' else t / dur for t, _, tc, dur in curves
                  if align == 'norm' or tc is not None]
            ps = [p for _, p, tc, _ in curves if align == 'norm' or tc is not None]
            if not xs:
                continue
            step = GRID[align]
            g = np.arange(np.floor(min(x[0] for x in xs) / step) * step, max(x[-1] for x in xs) + step / 2, step)
            m = np.full((len(xs), len(g)), np.nan)
            for i, (x, p) in enumerate(zip(xs, ps)):
                ok = (g >= x[0]) & (g <= x[-1])
                m[i, ok] = np.interp(g[ok], x, p)
            n = np.isfinite(m).sum(0)
            med = np.full(len(g), np.nan)
            ok = n >= len(xs) / 2
            med[ok] = np.nanmedian(m[:, ok], axis=0)
            meds.append(pd.DataFrame({'model': model, 'align': align, 'x': g, 'median_kpa': med, 'n': n,
                                      'n_trials': len(xs)}))
    pd.concat(rows, ignore_index=True).to_csv(out / f'commands_{task}.csv', index=False, float_format='%.5g')
    pd.concat(meds, ignore_index=True).to_csv(out / f'commands_{task}_median.csv', index=False, float_format='%.5g')
    return none


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--session', nargs='*', help='session folder names (default: every evaluation session)')
    ap.add_argument('--formal', nargs='*', help="the paper's sessions (default: the complete ones)")
    ap.add_argument('--root', default=str(GC.SESSIONS), help='sessions folder')
    ap.add_argument('--trial-bp', help='example trial of BP (figure O4) as <session>/<trial>')
    ap.add_argument('--trial-bo', help='example trial of BO (figure O5) as <session>/<trial>')
    ap.add_argument('--frames-bp', type=fmt_times, help='frame times (s) of figure O4, comma separated')
    ap.add_argument('--frames-bo', type=fmt_times, help='frame times (s) of figure O5, comma separated')
    ap.add_argument('--n-frames', type=int, choices=(3, 4), default=4, help="rules 'first' and 'grasp': frames per example (3 drops frame 3)")
    ap.add_argument('--events', choices=tuple(EVENTS), default='state',
                    help='rule of the frame times of figures O4, O5 (eval_results docstring)')
    ap.add_argument('--margin', type=float, default=0.15, help='crop margin, share of the frame height')
    ap.add_argument('--aspect', type=float, help='crop width / height (default: as the box)')
    ap.add_argument('--model-bp', nargs='+', help='models of figure O6 (10 / 10 models of BP; default: every one)')
    ap.add_argument('--model-bo', nargs='+', help='models of figure O7 (10 / 10 models of BO; default: every one)')
    ap.add_argument('--align', choices=('close', 'norm'), default='close', help='time axis of figures O6, O7')
    ap.add_argument('--confirmed', action='store_true', help='the user confirmed frames, crop, models and alignment')
    a = ap.parse_args()
    root = Path(a.root)
    sessions = a.session or sorted(d.name for d in root.iterdir() if d.is_dir() and E.is_eval_session(d))
    states = {s: E.load(root / s)[0] for s in sessions}
    formal = a.formal if a.formal is not None else [s for s in sessions if E.complete(states[s])]
    checks, trials = [], []
    for s in sessions:
        checks += E.check(root / s)
        _, log, _ = E.load(root / s)
        for _, r in log.sort_values('draw').iterrows():
            row = E.trial_row(root / s / str(r['trial']), r)
            _, _, op = E.read_trial(root / s / str(r['trial']))
            ev = E.event_times(op[op['mode'] == 'trial'], row['p_max_kpa'])
            trials.append({**row, **{f't_{k}_s': v for k, v in ev.items() if k != 'open'}})
    trials = pd.DataFrame(trials)
    trials['in_paper'] = trials.session.isin(formal)
    summ = E.summary(trials, MODELS)
    summ['in_paper'] = summ.session.isin(formal)
    res = C.RESULTS / 'online'
    res.mkdir(parents=True, exist_ok=True)
    trials.to_csv(res / 'eval_trials.csv', index=False, float_format='%.6g')
    summ.to_csv(res / 'eval_summary.csv', index=False, float_format='%.6g')
    pd.DataFrame(checks, columns=['session', 'what', 'detail']).to_csv(res / 'eval_checks.csv', index=False)

    print('sessions:')
    for s in sessions:
        t = trials[trials.session == s]
        n = {k: int(v) for k, v in t[t.counted].groupby('task_label').size().items()}
        print(f"  {s}: complete {E.complete(states[s])}, paper {s in formal}, draws {len(states[s]['draws'])}, "
              f'counted {n}, void {int((t["mark"] == "void").sum())}')
    print('checks:', 'none' if not checks else '')
    for c in checks:
        print(f"  {c['session']}: {c['what']}: {c['detail']}")

    out = C.out_root() / 'po3'
    out.mkdir(parents=True, exist_ok=True)
    params = {'sessions': sessions, 'formal': formal, 'confirmed': a.confirmed, 'n_frames': a.n_frames,
              'events': a.events, 'margin_frame_height': a.margin, 'aspect': a.aspect, 'align': a.align,
              'example': {}, 'commands': {},
              'rules': {'example': 'successful trial with video, duration closest to the median '
                                   '(earlier draw on a tie)',
                        'events': {'open': f'{E.OPEN_S} s after the go', 'close': 'command first above 50 % of p_max',
                                   'peak': 'measured pressure maximum',
                                   'release': 'after the peak, command first below 50 % of p_max',
                                   'grasp': 'start of the longest stretch with the command above 50 % of p_max',
                                   'hold': 'middle of that stretch', 'grasp_end': 'end of that stretch'},
                        'state': 'open: y-hat maximum before the first closing; hold: middle of the longest '
                                 'stretch with the command above 50 % of p_max; partial: y-hat maximum between two '
                                 f'holds, only if {E.MIN_GAP:g} x the duration from the others; reopen: y-hat maximum '
                                 'after the last release once the measured pressure is below 50 % of p_max',
                        'commands': 'counted trials of a 10 / 10 model; median where at least half have data'}}
    paper = summ[summ.in_paper]
    for task, tl in (('bp', 'BP'), ('cs', 'BO')):
        given = getattr(a, f'trial_{tl.lower()}')
        if given:
            s, t = given.split('/')
            row = trials[(trials.session == s) & (trials.trial == t)].iloc[0]
        else:
            row = pick_example(trials, task)
        params['example'][task] = example(root, row, a.n_frames, getattr(a, f'frames_{tl.lower()}'), a.margin,
                                          a.aspect, a.events, out)
        ex = params['example'][task]
        print(f"example {tl}: {ex['session']}/{ex['trial']} ({ex['model']}, {ex['duration_s']:.2f} s), frames "
              f"{ex['frames']}" + (f", not found {ex['not_found']}" if ex['not_found'] else '')
              + f", box {ex['box_px']}")
        full = paper[(paper.task == task) & (paper.success == E.QUOTA) & (paper.counted == E.QUOTA)]
        cands = [m for m in MODELS if m in set(full.model)]
        chosen = getattr(a, f'model_{tl.lower()}') or cands
        if set(chosen) - set(cands):
            raise SystemExit(f'{sorted(set(chosen) - set(cands))}: not a 10 / 10 model of {tl} ({cands})')
        none = commands(root, trials, task, chosen, out) if chosen else {}
        params['commands'][task] = {'candidates': cands, 'models': chosen, 'no_close': none}
        print(f'10 / 10 models {tl}: {cands or "none"}; drawn {chosen}' + (f'; no close time {none}' if none else ''))
    json.dump(params, open(out / 'params.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    pd.set_option('display.width', 250)
    print(paper[['task_label', 'model', 'success', 'counted', 'terminated', 'void', 'estop', 'patch_lost_median',
                 'c_undetected_median', 'duration_median_s']].round(3).to_string(index=False))
    print('->', res / 'eval_trials.csv', res / 'eval_summary.csv', out)


if __name__ == '__main__':
    main()
