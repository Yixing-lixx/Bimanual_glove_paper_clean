"""③ Control page: a trained model drives outlet 28 while the a hand wears the glove.

Run (from the repository root):  python -m glove_console.control [--port 8767] [--no-browser]

Reads a session (its colours.json and camera settings; today's <date>_<subject> is created here when missing, O12)
and a model: models/<task>_a<hand>.pkl of any session, or the p1–p10 bundles of <BG_OUT>/deploy
(glove_console/deploy.py). Writes control trials into the open session (NNN_<task>_a<hand>_<method>[_dry]/) and
glove tests (NNN_glovetest_<waveform>/ with adc.csv, always recorded; O13). Evaluation mode (O9): p2's cL bundles,
the model of each pressurised trial drawn at random and marked by the experimenter (glove_console/eval_mode.py;
eval_state.json in the session).
Safety: glove_console/console.py. Ctrl+C turns the outlet off.
"""

import time

from glove_console import session as SS
from glove_console import web
from glove_console.console import Console


def main():
    c = Console('control')

    def heartbeat(body):
        c.heartbeat = time.time()

    def station(fn):
        def run(body):
            if c.reg is None:
                raise RuntimeError('未连接气压站')
            return fn(c.reg, body)
        return run

    def adc(reg, body):
        reg.poll_adc = bool(body.get('on', True))

    def ports(q):
        from glove_console.regulator import list_ports
        try:
            return list_ports()
        except RuntimeError as e:                                     # pyserial missing: the install command (O12)
            c.log(f'[station] {e}')
            raise

    actions = {
        'heartbeat': heartbeat,
        'estop': lambda b: c.estop(b.get('reason', '按钮')),
        'reset': lambda b: c.reset_estop(),
        'connect': lambda b: c.connect(b['port']),
        'disconnect': lambda b: c.disconnect(),
        'ping': station(lambda reg, b: reg.ping()),
        'adc': station(adc),
        'session_open': lambda b: c.session_open(b.get('name')),
        'session_today': lambda b: c.session_today(b.get('subject')),
        'camera_select': lambda b: c.camera_select(b['camera']),
        'camera_probe': lambda b: c.camera_probe(),
        'camera_start': web.with_params(c, c.camera_start, ('camera', 'cam_w', 'cam_h', 'detectors')),  # tests
        'params': lambda b: c.set_params(b),
        'load_model': lambda b: c.load_model(b['kind'], b['source'], b['task'], b['a_hand']),
        'eval': lambda b: c.eval_set(b.get('on'), b.get('task')),
        'eval_next': lambda b: c.eval_next(),
        'eval_mark': lambda b: c.eval_mark(b['mark']),
        'start': web.with_params(c, c.start, ('dry_run', 'notes', 'record', 'record_video')),
        'stop': lambda b: c.stop('按钮'),
        'mark': lambda b: c.mark(b.get('label', '')),
        'test_start': web.with_params(c, c.test_start, ('test_kind', 'test_lo', 'test_hi', 'test_period', 'test_cycles',
                                                        'test_periods', 'test_adc_hz')),
        'test_stop': lambda b: c.stop('测试停止'),
        'colour_freeze': lambda b: c.colour_freeze(),
        'colour_done': lambda b: c.colour_done(),
        'colour_pick': lambda b: c.colour_pick(b['box']),
        'colour_undo': lambda b: c.colour_undo(),
        'colour_clear': lambda b: c.colour_clear(),
        'colour_load': lambda b: c.colour_load(),
        'colour_set': lambda b: c.colour_set(b),
    }
    gets = {
        'state': lambda q: c.snapshot(),
        'ports': ports,
        'sessions': lambda q: SS.list_sessions(),
        'models': lambda q: SS.all_models(),
        'trials': lambda q: [r for r in SS.trials(c.session) if r['kind'] in ('control', 'test')] if c.session else [],
        'result': lambda q: SS.control_result(c.session, q['name']),
    }
    web.serve(web.App('控制', 'control', 8767, actions, gets, c.snapshot, c.log, jpeg=lambda: (c.jpeg, c.jpeg_seq),
                      shutdown=c.shutdown, viewer=c.viewer, start=c.start_camera_keeper))


if __name__ == '__main__':
    main()
