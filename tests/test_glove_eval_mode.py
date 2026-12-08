"""Unit tests of the control page's evaluation mode (glove_console/eval_mode.py, O9): draws without replacement from
the quota, marks, void returning the slot, the termination rule, changing the last mark, reproducibility from the
seed. Run: python -m unittest tests.test_glove_eval_mode -v"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glove_console import eval_mode as EM  # noqa: E402

MODELS = ['Direct-Linear', 'Direct-GMR', 'Direct-GB', 'Staged-T-Linear', 'Staged-T-GMR', 'Staged-rel-Linear',
          'Staged-rel-GMR', 'Direct-LSTM']


def run_task(ev, task, p_success, rng, p_void=0.1, max_draws=1000):
    """Draw and mark until the task has no slot left; p_success: {model: probability}. Returns the draws made."""
    made = []
    while ev.remaining(task) and len(made) < max_draws:
        d = ev.draw(task)
        made.append(dict(d))
        u = rng.random()
        if u < p_void:
            if rng.random() < 0.5:
                ev.mark('void')                                       # given up before running
                continue
            ev.ran(f'trial_{d["i"]}')
            ev.mark('void')
            continue
        ev.ran(f'trial_{d["i"]}')
        ev.mark('success' if rng.random() < p_success[d['model']] else 'failure')
    return made


class TestEvalMode(unittest.TestCase):
    def setUp(self):
        self.p = {m: p for m, p in zip(MODELS, (0.9, 0.7, 0.5, 0.0, 0.3, 0.1, 0.0, 0.8))}

    def test_full_run_quota_and_termination(self):
        for seed in range(20):
            ev, rng = EM.Evaluation(seed, MODELS), np.random.default_rng(seed)
            for task in EM.TASKS:
                run_task(ev, task, self.p, rng)
                self.assertEqual(ev.remaining(task), 0)
                for r in ev.tally(task):
                    counted = [d['mark'] for d in ev.draws if d['task'] == task and d['model'] == r['model']
                               and d['mark'] in ('success', 'failure')]
                    first = counted[:EM.STOP_AFTER]
                    if r['terminated']:                               # 0 / 5, never drawn again
                        self.assertEqual(counted, ['failure'] * EM.STOP_AFTER)
                        marked = [d['i'] for d in ev.draws if d['task'] == task and d['model'] == r['model']
                                  and d['mark'] in ('success', 'failure')]
                        self.assertTrue(all(d['model'] != r['model'] for d in ev.draws
                                            if d['task'] == task and d['i'] > marked[EM.STOP_AFTER - 1]))
                    else:
                        self.assertIn('success', first)
                        self.assertEqual(r['counted'], EM.QUOTA)
                    self.assertEqual(r['success'] + r['failure'], r['counted'])
                    self.assertEqual(r['pending'], 0)
                # models that never succeed end terminated
                for m in ('Staged-T-Linear', 'Staged-rel-GMR'):
                    self.assertTrue(next(r for r in ev.tally(task) if r['model'] == m)['terminated'])
            self.assertIsNone(ev.open())

    def test_reproducible_from_seed_and_marks(self):
        a, b = EM.Evaluation(7, MODELS), EM.Evaluation(7, MODELS)
        ma = run_task(a, 'bp', self.p, np.random.default_rng(1))
        mb = run_task(b, 'bp', self.p, np.random.default_rng(1))
        self.assertEqual([d['model'] for d in ma], [d['model'] for d in mb])
        c = EM.Evaluation(8, MODELS)
        mc = run_task(c, 'bp', self.p, np.random.default_rng(1))
        self.assertNotEqual([d['model'] for d in ma][:20], [d['model'] for d in mc][:20])
        # restored from its draws, an evaluation continues the same way
        d = EM.Evaluation(7, MODELS)
        run_task(d, 'bp', self.p, np.random.default_rng(1), max_draws=10)
        e = EM.Evaluation(7, MODELS, draws=d.draws)
        self.assertEqual(d.draw('cs')['model'], e.draw('cs')['model'])

    def test_draw_uniform_over_slots(self):
        """First draws of many seeds: every model about equally often (all have 10 slots)."""
        n = 4000
        first = [EM.Evaluation(s, MODELS).draw('bp')['model'] for s in range(n)]
        counts = np.array([first.count(m) for m in MODELS])
        self.assertTrue(np.all(np.abs(counts - n / 8) < 4 * np.sqrt(n / 8)), counts)

    def test_rules(self):
        ev = EM.Evaluation(3, MODELS)
        with self.assertRaises(RuntimeError):
            ev.mark('success')                                        # nothing drawn
        d = ev.draw('bp')
        with self.assertRaises(RuntimeError):
            ev.draw('bp')                                             # open draw
        with self.assertRaises(RuntimeError):
            ev.draw('cs')                                             # one open draw over both tasks
        with self.assertRaises(RuntimeError):
            ev.mark('success')                                        # not run: void only
        self.assertEqual(next(r for r in ev.tally('bp') if r['model'] == d['model'])['remaining'], EM.QUOTA - 1)
        ev.ran('001_bp_aR_x')
        with self.assertRaises(RuntimeError):
            ev.ran('again')
        ev.mark('success')
        r = next(r for r in ev.tally('bp') if r['model'] == d['model'])
        self.assertEqual((r['success'], r['counted'], r['remaining']), (1, 1, EM.QUOTA - 1))
        ev.mark('void')                                               # change the last mark: slot returned
        r = next(r for r in ev.tally('bp') if r['model'] == d['model'])
        self.assertEqual((r['success'], r['counted'], r['void'], r['remaining']), (0, 0, 1, EM.QUOTA))
        ev.mark('failure')
        r = next(r for r in ev.tally('bp') if r['model'] == d['model'])
        self.assertEqual((r['failure'], r['counted'], r['void'], r['remaining']), (1, 1, 0, EM.QUOTA - 1))
        d2 = ev.draw('bp')                                            # after the next draw the mark applies to it
        with self.assertRaises(RuntimeError):
            ev.mark('success')
        ev.mark('void')                                               # given up: never ran, the last mark is it
        self.assertEqual(d2['state'], 'marked')
        with self.assertRaises(RuntimeError):
            ev.mark('failure')                                        # it never ran
        with self.assertRaises(RuntimeError):
            ev.mark('maybe')

    def test_state_round_trip(self):
        """eval_state.json (O10): saved as JSON and read back, the evaluation has the same tally, open draw and
        next draws; the derived fields match; the log has one row per trial run on a draw."""
        import json
        ev, rng = EM.Evaluation(11, MODELS), np.random.default_rng(5)
        run_task(ev, 'bp', self.p, rng, max_draws=30)
        d = ev.draw('cs')
        ev.ran('t_open')
        st = json.loads(json.dumps(ev.to_state(True, 'cs')))
        back = EM.Evaluation.from_state(st)
        for t in EM.TASKS:
            self.assertEqual(back.tally(t), ev.tally(t))
            self.assertEqual(st['remaining'][t], {r['model']: r['remaining'] for r in ev.tally(t)})
            self.assertEqual(st['terminated'][t], [r['model'] for r in ev.tally(t) if r['terminated']])
        self.assertEqual(back.open(), d)
        for e in (ev, back):
            e.mark('failure')
        self.assertEqual([back.draw('bp')['model'] for _ in range(1)], [ev.draw('bp')['model']])
        rows = ev.log_rows()
        self.assertEqual([r['trial'] for r in rows], [x['trial'] for x in ev.draws if x['trial']])
        self.assertEqual(ev.meta_block(d)['mark'], 'failure')

    def test_termination_and_change(self):
        ev = EM.Evaluation(0, ['A', 'B'])
        fails = 0
        while fails < EM.STOP_AFTER:
            d = ev.draw('bp')
            ev.ran('t')
            if d['model'] == 'A':
                ev.mark('failure')
                fails += 1
            else:
                ev.mark('success')
        a = ev.tally('bp')[0]
        self.assertTrue(a['terminated'])
        self.assertEqual(a['remaining'], 0)
        ev.mark('success')                                            # the 5th failure changed: no longer terminated
        a = ev.tally('bp')[0]
        self.assertFalse(a['terminated'])
        self.assertEqual(a['remaining'], EM.QUOTA - EM.STOP_AFTER)
        ev.mark('failure')
        self.assertTrue(ev.tally('bp')[0]['terminated'])
        for _ in range(20):                                           # only B is drawn now
            if not ev.remaining('bp'):
                break
            self.assertEqual(ev.draw('bp')['model'], 'B')
            ev.mark('void')


if __name__ == '__main__':
    unittest.main()
