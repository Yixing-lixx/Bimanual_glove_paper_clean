"""Evaluation mode of the control page (task O9; decisions CO9-2, CO9-1c, CO9-1d): which of the eight models of
p2's cL deployment bundle runs the next pressurised trial, the experimenter's mark of each trial, and the tally.

Models: the eight policies (config.LEARNED) of the p1–p10 deployment bundle p2_<task>_cL (O5; c = left hand,
a = right hand, CO9-1b), for task bp (shown as BP) or cs (shown as BO, CT14-3). The colour patch is the a wrist
with offset 0 (CO9-1d: the console's handling of a MediaPipe-trained model, D32).

Draws: per task, each model has QUOTA = 10 counted trials. `draw` picks one of the task's remaining slots at
random, uniform over the slots (a model with more slots left is drawn more often); a drawn slot is used up (without
replacement). Draw n of a task (n = 1, 2, ..., voided draws included) uses numpy.random.default_rng([seed, t, n]),
t = 0 for bp and 1 for cs, so the draws follow from the seed and the marks alone. The seed is drawn once per session
when the evaluation mode is first switched on.

Marks: after the pressurised trial the experimenter marks it success, failure or void. A void trial does not count
and returns its slot. A model whose first STOP_AFTER = 5 counted trials in a task are all failures is terminated in
that task (CO9-1c, recorded as 0 / 5) and not drawn again. Dry runs neither count nor draw.

A draw is 'drawn' (its model loaded, its pressurised trial not run: a trial cancelled in the countdown leaves it so),
'ran' (the trial ran; waiting for the mark) or 'marked'. One draw is open (not marked) at a time, over both tasks:
the next draw needs it marked. A draw whose trial has not run can only be marked void (the way to give it up). The
last mark can be changed until the next draw. (Decision CO9-3.)

Records (task O10): the session's eval_state.json holds the seed, every draw, whether the mode was on and its task,
and, derived from the draws for reading, the tally, the remaining slots and the terminated models; the evaluation
is rebuilt from the seed and the draws alone (`from_state`), so the draws continue as they would have. eval_log.csv
has one row per pressurised trial run on a draw (`log_rows`); the trial's meta.json carries the same block
(`meta_block`).
"""

import csv
import os
import secrets
import time
from pathlib import Path

import numpy as np

from glove_console import config as C

TASKS = ('bp', 'cs')
QUOTA = 10                                    # counted trials per model and task (CO9-1c)
STOP_AFTER = 5                                # first counted trials all failures -> terminated (CO9-1c)
MARKS = ('success', 'failure', 'void')
LABEL = {'bp': 'BP', 'cs': 'BO'}             # task names shown (CT14-3)
MARK_LABEL = {'success': '成功', 'failure': '失败', 'void': '不算'}
SOURCE, A_HAND = 'p2', 'R'                    # the p2 cL units: a = right hand (CO9-1b, CO9-1d)


def bundle_name(task):
    """Stem of the deployment bundle the evaluation runs for `task` (p2_bp_cL / p2_cs_cL)."""
    return C.unit_name(SOURCE, task, C.c_slot(A_HAND))


def new_seed():
    return secrets.randbelow(2 ** 32)


class Evaluation:
    """The draws of one session. draws: list of dicts (draw order) with 'i' (1-based over both tasks), 'task',
    'n' (1-based within the task), 'model', 'state', 'mark', 'trial' (folder name of the pressurised trial, once it
    ran), 't_draw', 't_mark'."""

    def __init__(self, seed, models=None, draws=None):
        self.seed = int(seed)
        self.models = list(models or C.LEARNED)
        self.draws = [dict(d) for d in (draws or [])]

    # ------------------------------------------------------------------ derived state

    def _of(self, task, model):
        return [d for d in self.draws if d['task'] == task and d['model'] == model]

    def model_tally(self, task, model):
        ds = self._of(task, model)
        counted = [d['mark'] for d in ds if d['state'] == 'marked' and d['mark'] in ('success', 'failure')]
        first = counted[:STOP_AFTER]
        terminated = len(first) == STOP_AFTER and 'success' not in first
        pending = sum(d['state'] != 'marked' for d in ds)
        remaining = 0 if terminated else QUOTA - len(counted) - pending
        return {'model': model, 'success': counted.count('success'), 'failure': counted.count('failure'),
                'void': sum(d['state'] == 'marked' and d['mark'] == 'void' for d in ds), 'counted': len(counted),
                'pending': pending, 'remaining': remaining, 'terminated': terminated}

    def tally(self, task):
        return [self.model_tally(task, m) for m in self.models]

    def remaining(self, task):
        return sum(r['remaining'] for r in self.tally(task))

    def open(self):
        """The draw not marked yet, or None."""
        return next((d for d in self.draws if d['state'] != 'marked'), None)

    def last(self):
        """The last draw if it is marked (its mark can still be changed), else None."""
        return self.draws[-1] if self.draws and self.draws[-1]['state'] == 'marked' else None

    # ------------------------------------------------------------------ actions

    def draw(self, task):
        if task not in TASKS:
            raise RuntimeError(f'未知任务 {task}')
        if self.open() is not None:
            raise RuntimeError('先标记当前抽到的 trial（成功 / 失败 / 不算）')
        slots = [r['model'] for r in self.tally(task) for _ in range(max(r['remaining'], 0))]
        if not slots:
            raise RuntimeError(f'{task}：所有模型的名额都已用完或已终止')
        n = sum(d['task'] == task for d in self.draws) + 1
        rng = np.random.default_rng([self.seed, TASKS.index(task), n])
        d = {'i': len(self.draws) + 1, 'task': task, 'n': n, 'model': slots[int(rng.integers(len(slots)))],
             'state': 'drawn', 'mark': None, 'trial': None, 't_draw': time.strftime('%Y-%m-%d %H:%M:%S'),
             't_mark': None}
        self.draws.append(d)
        return d

    def ran(self, trial):
        """The open draw's pressurised trial ran (folder name `trial`)."""
        d = self.open()
        if d is None or d['state'] != 'drawn':
            raise RuntimeError('没有待运行的抽取')
        d.update(state='ran', trial=trial)
        return d

    def mark(self, mark):
        """Mark the open draw; without an open draw, change the mark of the last one."""
        if mark not in MARKS:
            raise RuntimeError(f'未知标记 {mark}')
        d = self.open()
        if d is None:
            d = self.last()
            if d is None:
                raise RuntimeError('还没有抽取')
        if mark != 'void' and d['trial'] is None:
            raise RuntimeError('这次抽取还没有运行加压 trial：只能标「不算」')
        d.update(state='marked', mark=mark, t_mark=time.strftime('%Y-%m-%d %H:%M:%S'))
        return d

    # ------------------------------------------------------------------ records (O10)

    def meta_block(self, d):
        """The 'eval' block of draw d's trial in meta.json."""
        return {'task': d['task'], 'task_label': LABEL[d['task']], 'model': d['model'], 'mark': d['mark'],
                'draw': d['i'], 'n': d['n'], 'seed': self.seed, 't_draw': d['t_draw'], 't_mark': d['t_mark']}

    def to_state(self, on, task):
        """Content of eval_state.json."""
        tallies = {t: self.tally(t) for t in TASKS}
        return {'seed': self.seed, 'on': bool(on), 'task': task, 'quota': QUOTA, 'stop_after': STOP_AFTER,
                'models': self.models, 'source': {t: bundle_name(t) for t in TASKS},
                'remaining': {t: {r['model']: r['remaining'] for r in tallies[t]} for t in TASKS},
                'terminated': {t: [r['model'] for r in tallies[t] if r['terminated']] for t in TASKS},
                'tally': tallies, 'draws': self.draws, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')}

    @classmethod
    def from_state(cls, st):
        """Rebuilt from an eval_state.json (seed and draws; the rest is derived again)."""
        return cls(st['seed'], st.get('models') or C.LEARNED, st.get('draws') or [])

    def log_rows(self):
        """eval_log.csv: one row per pressurised trial run on a draw (draws given up before running have no trial
        and are only in eval_state.json)."""
        return [{'draw': d['i'], 'task': d['task'], 'task_label': LABEL[d['task']], 'n': d['n'], 'model': d['model'],
                 'mark': d['mark'] or '', 'trial': d['trial'], 'seed': self.seed, 't_draw': d['t_draw'],
                 't_mark': d['t_mark'] or ''} for d in self.draws if d['trial']]

    # ------------------------------------------------------------------ view

    def view(self):
        return {'seed': self.seed, 'quota': QUOTA, 'stop_after': STOP_AFTER, 'n_draws': len(self.draws),
                'open': self.open(), 'last': self.last(),
                'tally': {t: self.tally(t) for t in TASKS}, 'remaining': {t: self.remaining(t) for t in TASKS}}


LOG_COLS = ['draw', 'task', 'task_label', 'n', 'model', 'mark', 'trial', 'seed', 't_draw', 't_mark']


def write_log(path, rows):
    """eval_log.csv, written whole and atomically (a changed mark rewrites its row)."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
