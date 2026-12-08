"""① Collection page: bare-hand trials of one session, with or without the colour patches on the a wrist.

Run (from the repository root):  python -m glove_console.collect [--port 8765] [--no-browser]

No station here (glove_console/console.py role 'collect'), so this page cannot pressurise. Writes
glove_sessions/<session>/ (session.json, colours.json, NNN_<task>_a<hand>_collect/; glove_console/session.py).
"""

import time

from glove_console import session as SS
from glove_console import web
from glove_console.console import Console


def main():
    c = Console('collect')

    def heartbeat(body):
        c.heartbeat = time.time()

    def void_last(body):
        """Leave the last collection trial of this session out of training (files are kept)."""
        rows = [r for r in SS.trials(c.session, kind='collect')] if c.session else []
        if not rows:
            raise RuntimeError('本会话还没有采集 trial')
        c.trial_use(rows[-1]['name'], False)
        return rows[-1]['name']

    actions = {
        'heartbeat': heartbeat,
        'session_open': lambda b: c.session_open(b.get('name') or None, b.get('subject')),
        'params': lambda b: c.set_params(b),
        'camera_select': lambda b: c.camera_select(b['camera']),
        'camera_probe': lambda b: c.camera_probe(),
        'camera_start': web.with_params(c, c.camera_start, ('camera', 'cam_w', 'cam_h', 'detectors')),  # tests
        'start': web.with_params(c, c.start, ('notes', 'task', 'a_hand', 'collect_mode')),
        'stop': lambda b: c.stop('按钮'),
        'trial_use': lambda b: c.trial_use(b['name'], b['use']),
        'void_last': void_last,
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
        'sessions': lambda q: SS.list_sessions(),
        'trials': lambda q: SS.trials(c.session, kind='collect') if c.session else [],
        'curve': lambda q: SS.trial_curve(c.session, q['name']),
    }
    web.serve(web.App('采集', 'collect', 8765, actions, gets, c.snapshot, c.log, jpeg=lambda: (c.jpeg, c.jpeg_seq),
                      shutdown=c.shutdown, viewer=c.viewer, start=c.start_camera_keeper))


if __name__ == '__main__':
    main()
