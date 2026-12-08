"""Session folders: the only interface between the three pages (collect, train, control).

glove_sessions/
  console_last.json              last camera settings (the collect and control pages open the camera with them)
  colours_last.json              last colour set of the wrist patches (only to load it again quickly)
  <YYYYMMDD>_<subject>/          a session
    session.json                 subject, created, camera (source, wh, detectors), notes
    colours.json                 the patch colours of this session: the collect page writes it, the control page reads it
    eval_state.json              the control page's evaluation mode (glove_console/eval_mode.py, O9, O10): seed, draws,
                                 mode and task, remaining slots, terminated models; read back when the session opens
    eval_log.csv                 one row per pressurised trial of the evaluation mode: draw, task, model, mark (O10)
    NNN_<task>_a<hand>_collect/  a collection trial (bare c hand and bare a hand, patches worn or not)
    NNN_<task>_a<hand>_<method>[_dry]/   a control trial
    NNN_test_<kind>/             a pressure test
    models/<task>_a<hand>.pkl    the session model (glove_console/deploy.py train), with _report.json and _loo.pkl

Each trial folder is written by glove_console/recorder.py; its meta.json is what counts (folder names of older
sessions, e.g. '001_bp_aR_Record only', are read the same way). A trial's kind: 'collect', 'control' or 'test'
(meta 'role'; older trials: 'Record only' = collect). JSON files are written atomically (temporary file, then
rename), so an interrupted write never leaves an empty meta.json.

Left / right are anatomical (CT2-1b): landmarks.npy has slot 0 = left hand, slot 1 = right hand (as S1), and
a_hand 'L' / 'R' is the participant's left / right hand; meta.json says so with 'slots': 'anatomical'. Trials of the
old console (no 'slots' key) kept MediaPipe's labels of the mirrored frame, slot 0 = 'Left' = the right hand, and
their a_hand named the hand by those labels; `landmarks` swaps their slots and `a_hand_of` their a hand, so they are
read like new ones (O2).
"""

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from glove_console import config as C

NAME_RE = re.compile(r'^\d{8}_[A-Za-z0-9_-]+$')
TRIAL_RE = re.compile(r'^\d{3}_[\w\- ]+$')
LAST = C.SESSIONS / 'console_last.json'
MIN_DET_A = 0.5            # a-hand detection below this: left out of training (paper data: 1 % of hand-trials)
WARN_DET_A = 0.8           # below this: flagged only (paper data: 20 % of hand-trials, all used in the paper)
MIN_PATCH = 0.3            # = deploy.MIN_PATCH: patch found on fewer frames: left out (the patch model drops it too)
MIN_FPS = 25.0             # recorded below this: flagged (the pipeline's time constants assume 30 fps)
MAX_LOST = 0.05            # frames the hand detectors skipped (they were behind) above this: flagged (D30)
SLOTS = 'anatomical'       # meta.json 'slots' of trials written by this console (slot 0 = left hand)


# ---------------------------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------------------------

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return default


def rel(path):
    """Path for display: relative to the repository when inside it."""
    try:
        return str(Path(path).relative_to(C.ROOT))
    except ValueError:
        return str(path)


def clean_subject(subject):
    return ''.join(ch for ch in str(subject) if ch.isalnum() or ch in '-_') or 'anon'


def new_name(subject):
    return time.strftime('%Y%m%d') + '_' + clean_subject(subject)


def folder(name):
    if not NAME_RE.match(str(name)):
        raise RuntimeError(f'无效的会话名 {name}（应为 日期_受试者，例如 20261120_S01）')
    return C.SESSIONS / name


def trial_dir(name, trial):
    if not TRIAL_RE.match(str(trial)):
        raise RuntimeError(f'无效的 trial 名 {trial}')
    d = folder(name) / trial
    if not d.is_dir():
        raise RuntimeError(f'没有 trial {name}/{trial}')
    return d


def info(name):
    return read_json(folder(name) / 'session.json', {}) or {}


def update_info(name, **kw):
    d = info(name)
    d.update(kw)
    write_json(folder(name) / 'session.json', d)
    return d


def ensure(name, subject=None):
    """Create the session folder and its session.json if missing."""
    f = folder(name)
    f.mkdir(parents=True, exist_ok=True)
    if not (f / 'session.json').exists():
        write_json(f / 'session.json', {'name': name, 'subject': subject if subject is not None else name.split('_', 1)[1],
                                        'created': time.strftime('%Y-%m-%d %H:%M:%S')})
    return f


def next_number(f):
    nums = [int(p.name[:3]) for p in Path(f).glob('[0-9][0-9][0-9]_*') if p.is_dir()] if Path(f).exists() else []
    return max(nums, default=0) + 1


def colours_file(name):
    return folder(name) / 'colours.json'


def eval_state_file(name):
    return folder(name) / 'eval_state.json'


def eval_log_file(name):
    return folder(name) / 'eval_log.csv'


def models_dir(name):
    return folder(name) / 'models'


def model_file(name, task, a_hand):
    return models_dir(name) / f'{task}_a{a_hand}.pkl'


def report_file(name, task, a_hand):
    return models_dir(name) / f'{task}_a{a_hand}_report.json'


def loo_file(name, task, a_hand):
    return models_dir(name) / f'{task}_a{a_hand}_loo.pkl'


def last_camera():
    return read_json(LAST, {}) or {}


def save_camera(**kw):
    write_json(LAST, {**last_camera(), **kw})


# ---------------------------------------------------------------------------------------------------------------
# trials
# ---------------------------------------------------------------------------------------------------------------

c_slot = C.c_slot


def legacy(meta):
    """A trial of the old console: slots by MediaPipe's labels (slot 0 = right hand), a_hand named by them."""
    return meta.get('slots') != SLOTS


def a_hand_of(meta):
    """The anatomical assisted hand of a trial ('L' / 'R'), or None."""
    a = meta.get('a_hand')
    if a not in ('L', 'R'):
        return None
    return {'L': 'R', 'R': 'L'}[a] if legacy(meta) else a


def landmarks(d, meta):
    """landmarks.npy of a trial folder in the anatomical slots (slot 0 = left hand)."""
    raw = np.load(Path(d) / 'landmarks.npy')
    return np.ascontiguousarray(raw[:, ::-1]) if legacy(meta) else raw


def kind_of(meta):
    if meta.get('kind') == 'test':
        return 'test'
    if meta.get('role') in ('collect', 'control'):
        return meta['role']
    return 'collect' if meta.get('method') == 'Record only' else 'control'


def y_curve(raw, wh, a_slot):
    """Target y of the a hand per frame from raw landmarks (no filtering; NaN where the a hand is not detected):
    mean thumb–four-finger tip distance / palm size, in pixels as the pipeline. For quality checks and plots only;
    training uses the offline-filtered keypoints (deploy.unit_trial)."""
    P = np.asarray(raw, float)[:, a_slot] * np.array([wh[0], wh[1], wh[0]], float)
    det = np.abs(raw[:, a_slot]).reshape(len(raw), -1).sum(1) > 0
    palm = np.mean([np.linalg.norm(P[:, j] - P[:, 0], axis=-1) for j in (5, 9, 13, 17)], axis=0)
    tips = np.linalg.norm(P[:, [8, 12, 16, 20]] - P[:, [4]], axis=-1).mean(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        y = tips / palm
    y[~det | (palm < 1e-6)] = np.nan
    return y


def quality(raw, wh, a_hand, patch=None):
    """Summary of a recorded trial: detection of the c and a hand, patch found (when looked for), y percentiles."""
    c = c_slot(a_hand)
    det = np.abs(raw).reshape(len(raw), 2, -1).sum(-1) > 0
    out = {'det_c': round(float(det[:, c].mean()), 3) if len(raw) else 0.0,
           'det_a': round(float(det[:, 1 - c].mean()), 3) if len(raw) else 0.0}
    if patch is not None and len(patch):
        out['patch'] = round(float((~np.isnan(patch).any(1)).mean()), 3)
    y = y_curve(raw, wh, 1 - c) if len(raw) else np.array([])
    y = y[~np.isnan(y)]
    if len(y):
        out.update(y_p5=round(float(np.percentile(y, 5)), 3), y_p95=round(float(np.percentile(y, 95)), 3),
                   y_med=round(float(np.median(y)), 3))
    return out


def problems(q, patch_worn):
    """Why a collection trial should not be used for training (empty: fine); the recorder unticks it."""
    out = []
    if q.get('det_a') is not None and q['det_a'] < MIN_DET_A:
        out.append(f'a 手检出 {q["det_a"]:.0%} < {MIN_DET_A:.0%}')
    if patch_worn and q.get('patch') is not None and q['patch'] < MIN_PATCH:
        out.append(f'色块检出 {q["patch"]:.0%} < {MIN_PATCH:.0%}')
    if not q.get('frames'):
        out.append('没有帧')
    return out


def warnings_of(q):
    """Worth a look but still used for training."""
    out = []
    if q.get('det_a') is not None and MIN_DET_A <= q['det_a'] < WARN_DET_A:
        out.append(f'a 手检出 {q["det_a"]:.0%}（偏低，目标 y 有缺帧）')
    if q.get('det_c') is not None and q['det_c'] < WARN_DET_A:
        out.append(f'c 手检出 {q["det_c"]:.0%}（偏低）')
    if q.get('fps') and q['fps'] < MIN_FPS:
        out.append(f'只有 {q["fps"]:.0f} fps（时间特征按 30 fps 算）')
    if q.get('lost') and q['lost'] > MAX_LOST:
        out.append(f'{q["lost"]:.0%} 的帧来不及做手部检测（电脑太忙：关掉其他程序）')
    return out


def trial_row(d, meta):
    s = meta.get('summary') or {}
    a_hand = a_hand_of(meta)
    c = c_slot(a_hand) if a_hand in ('L', 'R') else 0
    det = (s.get('det_L'), s.get('det_R')) if not legacy(meta) else (s.get('det_R'), s.get('det_L'))
    aw = meta.get('a_wrist') or {}
    patch_worn = meta.get('patch_worn')
    if patch_worn is None:                                            # older trials: colours were set
        patch_worn = s.get('patch') is not None
    probs = meta.get('problems')
    if probs is None and kind_of(meta) == 'collect':                  # older trials: from their summary
        probs = problems({'det_a': s.get('det_a', det[1 - c]), 'patch': s.get('patch'), 'frames': s.get('frames')},
                         patch_worn)
    return {'name': d.name, 'n': meta.get('n'), 'kind': kind_of(meta), 'task': meta.get('task'), 'a_hand': a_hand,
            'method': meta.get('method'), 'dry_run': bool(meta.get('dry_run')), 'start': meta.get('start'),
            'duration': s.get('duration_s'), 'frames': s.get('frames'),
            'det_c': s.get('det_c', det[c]), 'det_a': s.get('det_a', det[1 - c]), 'patch': s.get('patch'),
            'patch_worn': bool(patch_worn), 'a_wrist': aw.get('source'), 'y_p5': s.get('y_p5'), 'y_p95': s.get('y_p95'),
            'use': bool(meta.get('use_for_training', False)), 'end': meta.get('end_reason'),
            'problems': probs or [], 'has_landmarks': (d / 'landmarks.npy').exists(),
            'warnings': warnings_of({'det_a': s.get('det_a', det[1 - c]), 'det_c': s.get('det_c', det[c]), 'fps': s.get('fps'),
                                     'lost': s.get('lost')})
            if kind_of(meta) == 'collect' else [],
            'p_cmd_max': s.get('p_cmd_max'), 'model': (meta.get('model') or {}).get('name')}


def trials(name, kind=None, task=None, a_hand=None):
    """Rows of the trials in a session (oldest first), filtered by kind / task / a hand. Collection rows get
    'short' when shorter than half the median duration of the listed collection trials (training leaves them out,
    as the paper's trial set)."""
    f = folder(name)
    rows = []
    for d in sorted(f.iterdir()) if f.exists() else []:
        if not d.is_dir() or not TRIAL_RE.match(d.name):
            continue
        meta = read_json(d / 'meta.json')
        if not isinstance(meta, dict):
            continue
        r = trial_row(d, meta)
        if (kind and r['kind'] != kind) or (task and r['task'] != task) or (a_hand and r['a_hand'] != a_hand):
            continue
        rows.append(r)
    durs = [r['duration'] for r in rows if r['kind'] == 'collect' and r['duration']]
    med = float(np.median(durs)) if durs else None
    for r in rows:
        r['short'] = bool(med and r['kind'] == 'collect' and r['duration'] and r['duration'] < 0.5 * med)
    return rows


def trial_colours(name):
    """The colour set of the latest collection trial of a session that had the patches (meta 'a_wrist'), or None."""
    for r in reversed(trials(name, kind='collect')):
        aw = (read_json(folder(name) / r['name'] / 'meta.json', {}) or {}).get('a_wrist') or {}
        if aw.get('colours'):
            return {k: aw[k] for k in ('colours', 'margins', 'min_area') if k in aw}
    return None


def set_use(name, trial, use):
    d = trial_dir(name, trial)
    meta = read_json(d / 'meta.json')
    if not isinstance(meta, dict):
        raise RuntimeError(f'{trial} 的 meta.json 无法读取')
    if use and kind_of(meta) != 'collect':
        raise RuntimeError('只有采集 trial 能用于训练（控制 trial 是戴手套录的）')
    meta['use_for_training'] = bool(use)
    write_json(d / 'meta.json', meta)


def trial_curve(name, trial, n_max=600):
    """y of the a hand over time for plots: {'t': s, 'y': (NaN -> None)}, at most n_max points."""
    d = trial_dir(name, trial)
    meta = read_json(d / 'meta.json', {}) or {}
    if not (d / 'landmarks.npy').exists() or a_hand_of(meta) is None:
        return {'t': [], 'y': []}
    raw = landmarks(d, meta)
    y = y_curve(raw, meta.get('wh') or (1280, 720), 1 - c_slot(a_hand_of(meta)))
    step = max(1, int(np.ceil(len(y) / n_max)))
    t = np.arange(len(y)) / C.FPS
    return {'t': t[::step].round(3).tolist(), 'y': [None if np.isnan(v) else round(float(v), 4) for v in y[::step]]}


def _csv(path):
    import csv
    if not path.exists():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def control_result(name, trial, n_max=600):
    """Result card of a control trial (or pressure test): ŷ and u per frame, commanded and measured pressure per
    output tick (downsampled to n_max points), and summary numbers: duration, patch rate, median latency, mean
    |command − measured| where both exist, end reason."""
    d = trial_dir(name, trial)
    meta = read_json(d / 'meta.json', {}) or {}
    fr, out = _csv(d / 'frames.csv'), _csv(d / 'output.csv')

    def cols(rows, keys):
        step = max(1, int(np.ceil(len(rows) / n_max)))
        return {k: [_num(r.get(k)) for r in rows[::step]] for k in keys}
    lat = [x for x in (_num(r.get('latency_ms')) for r in fr) if x is not None]
    looked = [r for r in fr if 'n_colours' in r and r.get('n_colours') not in (None, '')]
    pairs = [(a, b) for a, b in ((_num(r.get('p_cmd')), _num(r.get('p_meas'))) for r in out) if a is not None and b is not None]
    s = meta.get('summary') or {}
    return {'name': trial, 'kind': kind_of(meta), 'method': meta.get('method'), 'dry_run': meta.get('dry_run'),
            'model': (meta.get('model') or {}).get('name'), 'end': meta.get('end_reason'), 'start': meta.get('start'),
            'duration': s.get('duration_s'), 'frames': s.get('frames'), 'y_range': meta.get('y_range'),
            'p_max': (meta.get('mapping') or {}).get('p_max'), 'a_wrist': (meta.get('a_wrist') or {}).get('source'),
            'patch': float(np.mean([r.get('patch_x') not in (None, '') for r in looked])) if looked else None,
            'latency_med': float(np.median(lat)) if lat else None,
            'track_err': float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None,
            'p_cmd_max': s.get('p_cmd_max'),
            'frames_ts': cols(fr, ('t', 'y_hat', 'u_model')), 'output_ts': cols(out, ('t', 'p_cmd', 'p_meas'))}


# ---------------------------------------------------------------------------------------------------------------
# sessions and models
# ---------------------------------------------------------------------------------------------------------------

def list_sessions():
    """All session folders, newest first (created time; folder time for sessions without session.json): name,
    subject, created, trial counts per kind and per task / a hand, colours, models."""
    out = []
    for f in C.SESSIONS.iterdir() if C.SESSIONS.exists() else []:
        if not f.is_dir() or not NAME_RE.match(f.name):
            continue
        rows = trials(f.name)
        groups = {}
        for r in rows:
            if r['kind'] == 'collect':
                g = groups.setdefault(f'{r["task"]}_a{r["a_hand"]}', {'task': r['task'], 'a_hand': r['a_hand'],
                                                                       'n': 0, 'use': 0, 'patch': 0})
                g['n'] += 1
                g['use'] += int(r['use'] and r['has_landmarks'])
                g['patch'] += int(r['use'] and r['patch'] is not None and r['patch'] >= MIN_PATCH)
        i = read_json(f / 'session.json', {}) or {}
        created = i.get('created') or time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(f.stat().st_mtime))
        out.append({'name': f.name, 'subject': i.get('subject', f.name.split('_', 1)[1]), 'created': created,
                    'date': f.name[:8], 'n_collect': sum(r['kind'] == 'collect' for r in rows),
                    'n_control': sum(r['kind'] == 'control' for r in rows), 'groups': list(groups.values()),
                    'colours': (f / 'colours.json').exists(), 'models': session_models(f.name)})
    return sorted(out, key=lambda s: s['created'], reverse=True)


def session_models(name):
    """Models in a session's models/ folder, summarised from their report (no unpickling); models of the old
    console (another bundle layout, report without 'format') cannot be run here and are left out."""
    out = []
    d = models_dir(name)
    for f in sorted(d.glob('*_a[LR].pkl')) if d.exists() else []:
        task, a = f.stem.rsplit('_a', 1)
        rep = read_json(f.with_name(f.stem + '_report.json'), {}) or {}
        if not str(rep.get('format', '')).startswith('bgclean'):
            continue
        out.append({'kind': 'session', 'session': name, 'task': task, 'a_hand': a, 'file': rel(f),
                    'fitted': rep.get('fitted'), 'n_trials': rep.get('n_trials'), 'best': rep.get('best'),
                    'best_r2': rep.get('best_r2'), 'a_input': rep.get('a_input'), 'sessions': rep.get('sessions'),
                    'loo_done': bool(rep.get('r2')), 'reliable': rep.get('reliable')})
    return out


def paper_models():
    """The p1–p10 deployment bundles in <BG_OUT>/deploy (glove_console/deploy.py, O5): <p>_<task>_c<L/R>.pkl."""
    out = []
    for f in sorted(C.DEPLOY.glob('p*_*_c[LR].pkl')) if C.DEPLOY.exists() else []:
        p, task, h = f.stem.rsplit('_', 2)
        if p in C.PEOPLE:
            out.append({'kind': 'paper', 'session': p, 'task': task, 'unit': f.stem,
                        'a_hand': C.a_hand_of(0 if h == 'cL' else 1), 'file': rel(f)})
    return sorted(out, key=lambda m: (int(m['session'][1:]), m['task'], m['a_hand']))


def all_models():
    return [m for s in list_sessions() for m in s['models']] + paper_models()
