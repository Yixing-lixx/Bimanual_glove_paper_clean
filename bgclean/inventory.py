"""S0: inventory of the raw trial videos (method section 1.1).

One video file is one trial. For every video under BG_VIDEO_ROOT/<participant>/<task>/ named
'<task> (<n>).mp4' this records the container properties and the number of frames that actually decode.
The layout is checked strictly (participants, tasks, file names, contiguous numbering, total count); any
deviation raises an error instead of being skipped silently.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import pandas as pd

from . import config as C

NAME = re.compile(r'^(bp|cs) \((\d+)\)\.mp4$')


def trial_id(participant: str, task: str, index: int) -> str:
    """Canonical trial id used in every later file, e.g. 'p1_bp_02'."""
    return f'{participant}_{task}_{index:02d}'


def find_videos(root: Path) -> list[dict]:
    """List the trial videos and check the folder layout; raises ValueError on any deviation."""
    errors, rows = [], []
    for p in C.PARTICIPANTS:
        for task in C.TASKS:
            folder = root / p / task
            if (p, task) in C.MISSING_GROUPS:
                if folder.exists() and any(folder.glob('*.mp4')):
                    errors.append(f'{p}/{task}: expected no videos')
                continue
            if not folder.is_dir():
                errors.append(f'{p}/{task}: folder missing')
                continue
            idx = []
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() != '.mp4':
                    continue
                m = NAME.match(f.name)
                if not m or m.group(1) != task:
                    errors.append(f'{p}/{task}: unexpected file name {f.name!r}')
                    continue
                n = int(m.group(2))
                idx.append(n)
                rows.append({'trial_id': trial_id(p, task, n), 'participant': p, 'task': task, 'index': n,
                             'path': f.relative_to(root).as_posix()})
            if sorted(idx) != list(range(1, len(idx) + 1)):
                errors.append(f'{p}/{task}: numbering is not 1..{len(idx)}: {sorted(idx)}')
    if len(rows) != C.N_VIDEOS:
        errors.append(f'found {len(rows)} videos, expected {C.N_VIDEOS}')
    if errors:
        raise ValueError('Video layout check failed:\n  ' + '\n  '.join(errors))
    order = {p: i for i, p in enumerate(C.PARTICIPANTS)}
    rows.sort(key=lambda r: (order[r['participant']], C.TASKS.index(r['task']), r['index']))
    return rows


def probe(path: Path) -> dict:
    """Container properties and the number of frames that decode (counted by grabbing every frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f'cannot open {path}')
    info = {'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps_container': float(cap.get(cv2.CAP_PROP_FPS)),
            'n_frames_header': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    if n == 0:
        raise IOError(f'no decodable frames in {path}')
    info['n_frames'] = n
    info['duration_s'] = n / C.FPS
    return info


def build_manifest(root: Path) -> pd.DataFrame:
    rows = find_videos(root)
    for r in rows:
        r.update(probe(root / r['path']))
    return pd.DataFrame(rows)


def group_summary(m: pd.DataFrame) -> pd.DataFrame:
    """One row per participant × task: trial count, resolutions, fps range and duration range."""
    g = m.groupby(['participant', 'task'], sort=False)
    out = g.agg(n_trials=('trial_id', 'size'),
                fps_min=('fps_container', 'min'), fps_max=('fps_container', 'max'),
                dur_min=('duration_s', 'min'), dur_median=('duration_s', 'median'), dur_max=('duration_s', 'max'))
    out['resolutions'] = g.apply(lambda d: ', '.join(f'{w}x{h}: {n}' for (w, h), n in
                                                     d.groupby(['width', 'height']).size().items()))
    return out.reset_index()
