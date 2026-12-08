"""② Training page: trains a session model from collection trials of any sessions, or shows the paper's results.

Run (from the repository root):  python -m glove_console.train [--port 8766] [--no-browser]

No camera. Reads the collection trials (glove_console/session.py); glove_console/deploy.py train fits the seven
models of bgclean.policy in worker processes (started when the page starts, so they are warm by the time training is
asked for) and saves models/<task>_a<hand>.pkl, _report.json and _loo.pkl in the chosen session. Source 'paper': the
p1–p10 leave-one-trial-out results of S7 (out/s7, original tempo; no training; the deployment bundle of the unit,
<BG_OUT>/deploy/<unit>.pkl, can be built for the control page). a hand: anatomical (CT2-1b).
"""

import os
import pickle
import threading
import time
from collections import deque

from glove_console import config as C
from glove_console import deploy
from glove_console import session as SS
from glove_console import web


class Trainer:
    def __init__(self):
        self.lock = threading.RLock()
        self.logs, self.log_seq = deque(maxlen=600), 0
        self.state = {'busy': False, 'stage': None, 'done': 0, 'n': 0, 'msg': ''}
        self.pool, self.pool_lock, self.pool_ready = None, threading.Lock(), False
        n_cpu = os.cpu_count() or 4
        self.workers = max(2, min(12, (n_cpu - 2) // 2))
        threading.Thread(target=self._warm, daemon=True).start()

    def log(self, msg):
        with self.lock:
            self.log_seq += 1
            self.logs.append((self.log_seq, time.strftime('%H:%M:%S'), str(msg)))

    def _warm(self):
        with self.pool_lock:
            if self.pool is None:
                t0 = time.time()
                self.pool = deploy.make_pool(self.workers)
                self.pool.apply(os.getpid)                            # returns once a worker's imports are done
                self.pool_ready = True
                self.log(f'[train] {self.workers} 个训练进程已就绪（{time.time() - t0:.0f} s）')

    def train(self, body):
        trials = [(s, t) for s, t in body.get('trials', [])]
        task, a_hand, out = body.get('task'), body.get('a_hand'), body.get('out_session')
        if task not in C.TASKS or a_hand not in ('L', 'R'):
            raise RuntimeError('先选任务和 a 手')
        if len(trials) < C.MIN_TRIALS:
            raise RuntimeError(f'选了 {len(trials)} 个 trial，至少要 {C.MIN_TRIALS} 个')
        SS.folder(out)
        if out not in {s for s, _ in trials}:
            raise RuntimeError('模型要存进所选 trial 所在的某个会话')
        a_input = body.get('a_input', 'auto')
        if a_input not in ('auto', 'colour', 'hand'):
            raise RuntimeError(f'a 手腕输入只能是 auto / colour / hand，不是 {a_input}')
        loo = bool(body.get('loo', True))
        with self.lock:
            if self.state['busy']:
                raise RuntimeError('已有训练在进行')
            self.state = {'busy': True, 'stage': 'prep', 'done': 0, 'n': 0, 't0': time.time(), 'task': task,
                          'a_hand': a_hand, 'session': out, 'n_selected': len(trials), 'model': None, 'msg': '',
                          'loo': loo}
        self.log(f'[train] {out} {task} a={a_hand}：{len(trials)} 个 trial'
                 f'（{len({s for s, _ in trials})} 个会话），a 手腕输入 {a_input}，留一评估 {"开" if loo else "关"}')

        def upd(**kw):
            with self.lock:
                self.state.update(kw)

        def run():
            try:
                with self.pool_lock:                                  # waits for the warm-up
                    if self.pool is None:
                        self.pool = deploy.make_pool(self.workers)
                    pool = self.pool
                deploy.train(trials, task, a_hand, out, a_input, loo, log=lambda s: self.log(f'[train] {s}'),
                             on_model=lambda f, b: upd(model=f.name, t_model=time.time()),
                             on_progress=lambda s, d, n: upd(stage=s, done=d, n=n), pool=pool)
                upd(busy=False, stage='done', t1=time.time())
            except Exception as e:
                self.log(f'[train] 失败：{e!r}')
                upd(busy=False, stage='error', msg=str(e), t1=time.time())
                with self.pool_lock:                                  # a timed-out pool may hold a dead worker
                    if self.pool is not None:
                        self.pool.terminate()
                    self.pool, self.pool_ready = None, False
                threading.Thread(target=self._warm, daemon=True).start()
        threading.Thread(target=run, daemon=True).start()

    def snapshot(self, sample_after=0, log_after=0):
        with self.lock:
            return {'role': 'train', 'state': dict(self.state), 'pool_ready': self.pool_ready,
                    'workers': self.workers, 'min_trials': C.MIN_TRIALS, 'threshold': deploy.RELIABLE_R2,
                    'samples': [], 'logs': [x for x in self.logs if x[0] > log_after]}

    def shutdown(self):
        with self.pool_lock:
            if self.pool is not None:
                self.pool.terminate()


def model_result(q):
    """Report and leave-one-out predictions of a session model, or the paper's results of a unit."""
    task, a_hand = q['task'], q['a_hand']
    if q.get('kind') == 'paper':
        rep, loo = deploy.paper_results(C.unit_name(q['source'], task, C.c_slot(a_hand)))
        return {'report': rep, 'loo': loo}
    s = q['source']
    rep = SS.read_json(SS.report_file(s, task, a_hand))
    if rep is None:
        return {'report': None, 'loo': None}
    f = SS.loo_file(s, task, a_hand)
    return {'report': rep, 'loo': pickle.load(open(f, 'rb')) if f.exists() else None}


def paper_units(q):
    return deploy.paper_units()


def paper_build(body):
    unit = C.unit_name(body['source'], body['task'], C.c_slot(body['a_hand']))
    if unit not in {u['unit'] for u in deploy.paper_units()}:
        raise RuntimeError(f'没有单位 {unit} 的离线结果（先跑 S1–S7，见 docs/steps.md）')
    return str(deploy.build_paper(unit))


def main():
    t = Trainer()

    def trial_use(body):
        SS.set_use(body['session'], body['name'], body['use'])

    actions = {
        'train': t.train,
        'trial_use': trial_use,
        'paper_build': paper_build,
    }
    gets = {
        'state': lambda q: t.snapshot(),
        'sessions': lambda q: SS.list_sessions(),
        'trials': lambda q: SS.trials(q['session'], kind='collect'),
        'curve': lambda q: SS.trial_curve(q['session'], q['name']),
        'result': model_result,
        'paper_units': paper_units,
    }
    web.serve(web.App('训练', 'train', 8766, actions, gets, t.snapshot, t.log, shutdown=t.shutdown))


if __name__ == '__main__':
    main()
