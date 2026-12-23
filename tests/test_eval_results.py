"""Tests of glove_console.eval_results (PO3) on a synthetic evaluation session with a known answer.

The session has one model terminated after 5 failures, one with 10 counted trials and a void one, and a countdown
cancelled before the go; then check() reports only the cancelled folder, until a record is changed on purpose.
Event times, the longest stretch above 50 % of p_max, video frame mapping and the crop box are checked on small
hand-made traces.

Run:  python tests/test_eval_results.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glove_console import eval_results as E  # noqa: E402

MODELS = ['A', 'B']


def trial(folder: Path, name: str, ev: dict, frames: bool = True):
    f = folder / name
    f.mkdir()
    json.dump({'session': folder.name, 'method': ev['model'], 'eval': ev, 'mapping': {'p_max': 60.0},
               'end_reason': '按钮', 'events': []}, open(f / 'meta.json', 'w', encoding='utf-8'))
    if frames:
        t = np.arange(0, 3, 0.1)
        pd.DataFrame({'t': t, 'lost': 0, 'det_c': 1, 'n_colours': 1, 'patch_x': 1.0, 'y_hat': 1.5}).to_csv(
            f / 'frames.csv', index=False)
        pd.DataFrame({'t': t, 'mode': 'trial', 'p_cmd': 40.0 * (t > 1), 'p_meas': 50.0 * (t > 1.1)}).to_csv(
            f / 'output.csv', index=False)


def make_session(root: Path) -> Path:
    s = root / 'S'
    s.mkdir()
    plan = [('A', 'failure')] * 5 + [('B', 'success')] * 4 + [('B', 'void')] + [('B', 'success')] * 5 + \
        [('B', 'failure')]
    log, draws, n = [], [], 0
    for i, (model, mark) in enumerate(plan, 1):
        name = f'{i:03d}_bp_aR_{model}'
        ev = {'task': 'bp', 'task_label': 'BP', 'model': model, 'mark': mark, 'draw': i, 'n': i}
        trial(s, name, ev)
        log.append({'draw': i, 'task': 'bp', 'task_label': 'BP', 'n': i, 'model': model, 'mark': mark, 'trial': name})
        draws.append({'i': i, 'task': 'bp', 'n': i, 'model': model, 'state': 'marked', 'mark': mark, 'trial': name})
        n = i
    trial(s, f'{n + 1:03d}_bp_aR_B', {'task': 'bp', 'model': 'B', 'mark': None, 'draw': n + 1, 'n': n + 1}, False)
    pd.DataFrame(log).to_csv(s / 'eval_log.csv', index=False)
    tally = {'bp': [{'model': 'A', 'success': 0, 'failure': 5, 'void': 0, 'counted': 5},
                    {'model': 'B', 'success': 9, 'failure': 1, 'void': 1, 'counted': 10}], 'cs': []}
    json.dump({'quota': 10, 'models': MODELS, 'draws': draws, 'tally': tally, 'terminated': {'bp': ['A'], 'cs': []},
               'remaining': {'bp': {'A': 0, 'B': 0}}}, open(s / 'eval_state.json', 'w', encoding='utf-8'))
    return s


def test_check_and_summary():
    with tempfile.TemporaryDirectory() as d:
        s = make_session(Path(d))
        assert E.is_eval_session(s)
        state, log, _ = E.load(s)
        assert E.complete(state)
        found = E.check(s)
        assert [c['what'] for c in found] == ['meta eval not in log'], found
        assert 'cancelled before the go' in found[0]['detail']
        rows = pd.DataFrame([E.trial_row(s / r.trial, r) for _, r in log.iterrows()])
        summ = E.summary(rows, MODELS).set_index('model')
        assert (summ.loc['A', 'success'], summ.loc['A', 'counted'], summ.loc['A', 'terminated']) == (0, 5, True)
        assert (summ.loc['B', 'success'], summ.loc['B', 'counted'], summ.loc['B', 'void']) == (9, 10, 1)
        assert abs(rows.duration_s.iloc[0] - 2.9) < 1e-9 and rows.patch_lost.max() == 0
        st = json.load(open(s / 'eval_state.json', encoding='utf-8'))      # a disagreement is reported, not fixed
        st['terminated']['bp'] = []
        st['draws'][0]['mark'] = 'success'
        json.dump(st, open(s / 'eval_state.json', 'w', encoding='utf-8'))
        what = {c['what'] for c in E.check(s)}
        assert {'termination rule', 'log vs state'} <= what, what


def test_events():
    t = np.arange(0, 6, 0.01)
    cmd = np.where((t > 1.0) & (t < 1.1), 35, 0) + np.where((t > 2) & (t < 4), 50, 0)   # a blip, then the grasp
    meas = np.where((t > 2.1) & (t < 3.95), 55, 10) + np.where((t >= 3.9) & (t < 3.95), 10, 0)
    out = pd.DataFrame({'t': t, 'p_cmd': cmd, 'p_meas': meas})
    first = E.event_times(out, 60.0)
    assert abs(first['close'] - 1.01) < 1e-6 and abs(first['peak'] - 3.9) < 1e-6 and abs(first['release'] - 4.0) < 1e-6
    grasp = E.event_times(out, 60.0, 'grasp')
    assert abs(grasp['grasp'] - 2.01) < 1e-6 and abs(grasp['grasp_end'] - 4.0) < 1e-6
    assert abs(grasp['hold'] - 3.005) < 1e-6
    assert E.event_times(out.assign(p_cmd=10.0), 60.0)['close'] is None


def test_state_times():
    """Two holds: open / hold / reopen follow y-hat and the measured pressure; partial needs the minimum distance."""
    t = np.arange(0, 20, 0.02)
    cmd = np.where(((t >= 3) & (t < 7)) | ((t >= 11) & (t < 14)), 50.0, 10.0)
    meas = np.where(((t >= 3) & (t < 7)) | ((t >= 11) & (t < 15)), 50.0, 10.0)     # deflates 1 s after the command
    out = pd.DataFrame({'t': t, 'mode': 'trial', 'p_cmd': cmd, 'p_meas': meas})
    y = np.ones(len(t))
    for at, v in ((1, 2.0), (9, 1.8), (14.5, 3.0), (17, 2.5)):                     # 14.5: glove still pressurised
        y[int(round(at / 0.02))] = v
    fr = pd.DataFrame({'t': t, 'y_hat': y, 'lost': 0})
    s = E.state_times(fr, out, 60.0)
    assert np.allclose([s[k] for k in ('open', 'hold', 'partial', 'reopen')], [1, 5, 9, 17], atol=0.03), s
    y[int(round(9 / 0.02))], y[int(round(7.5 / 0.02))] = 1.0, 1.8                  # 2.5 s from hold < 15 % of 20 s
    assert E.state_times(fr.assign(y_hat=y), out, 60.0)['partial'] is None
    assert E.state_times(fr, out.assign(p_cmd=10.0), 60.0)['hold'] is None


def test_video_frame_and_box():
    fr = pd.DataFrame({'t': [0.0, 0.1, 0.2, 0.3], 'lost': [0, 1, 0, 0]})
    assert E.video_frame_of(fr, 0.19) == (1, 0.2)           # the lost frame has no video frame
    pts = np.array([[100, 200], [300, 260], [np.nan, np.nan]])
    assert E.crop_box(pts, (1280, 720), 50) == (50, 150, 350, 310)
    x0, y0, x1, y1 = E.crop_box(pts, (1280, 720), 0, aspect=2.0)
    assert (x1 - x0) / (y1 - y0) == 2.0 and (x0, x1) == (100, 300)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
