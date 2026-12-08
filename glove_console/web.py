"""Shared web server of the three pages (collect, train, control); standard library only.

GET /                 the page (static/<page>.html)
GET /static/<file>    shared and page scripts and styles
GET /events           server-sent events: the page state (app.snapshot + 'boot'), 10 Hz; each open stream is one
                      browser tab showing the page (app.viewer(+1 / −1); the camera is kept open while there is one)
GET /frame.jpg?after=n  the newest camera preview frame once its number differs from n (waits up to 1 s; 204
                      without a new frame); the number is in the X-Seq header
GET /api/<name>?...   app.gets[name](query)  -> JSON
POST /api/<name>      app.actions[name](body) -> {ok, result | error}

The preview is fetched frame by frame (common.js Video), not as one endless MJPEG response: an endless <img>
stream is a long-lived, low-priority request that a browser may hold back (6 connections per host, shared by every
tab of the page, old tabs included), and it does not reconnect after the page restarts. 'boot' identifies this run
of the page, so a tab left open from an earlier run sees the restart and stops (asks to reload) instead of
counting as a viewer and sending heartbeats.

Bound to 127.0.0.1 only. The port is not shared (SO_REUSEADDR off, which on Windows would let a second page bind
the same port silently), so starting a page twice reports it instead.
"""

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

import glove_console
from glove_console import config as C

TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
         '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml'}


def clean(o):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN / inf to null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return o if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class App:
    """One page. actions: {name: fn(body)}; gets: {name: fn(query)}; snapshot(sample_after, log_after) -> dict with
    'samples' and 'logs' lists (seq first); jpeg: () -> (bytes or None, seq), or None without a camera;
    viewer(delta): a tab opened (+1) / closed (−1) the page; start(): run once the port is bound (not when the
    page is already running)."""

    def __init__(self, name, page, port, actions, gets, snapshot, log, jpeg=None, shutdown=None, viewer=None,
                 start=None):
        self.name, self.page, self.port = name, page, port
        self.actions, self.gets, self.snapshot, self.log = actions, gets, snapshot, log
        self.jpeg, self.shutdown, self.viewer, self.start = jpeg, shutdown, viewer, start
        self.boot = f'{time.time():.3f}'


def with_params(console, fn, keys):
    """An action that first sets the listed parameters from the body, then runs fn()."""
    def run(body):
        params = {k: body[k] for k in keys if k in body}
        if params:
            console.set_params(params)
        return fn()
    return run


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype='application/json; charset=utf-8'):
            if isinstance(body, (dict, list)):
                body = json.dumps(clean(body), ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            path = u.path
            try:
                if path in ('/', '/index.html'):
                    return self._file(C.STATIC / f'{app.page}.html')
                if path.startswith('/static/'):
                    f = (C.STATIC / path[len('/static/'):]).resolve()
                    if C.STATIC.resolve() in f.parents and f.is_file():
                        return self._file(f)
                    return self._send(404, b'not found', 'text/plain')
                if path == '/events':
                    return self._events()
                if path == '/frame.jpg' and app.jpeg is not None:
                    after = parse_qs(u.query).get('after', ['-1'])[0]
                    return self._frame(int(after) if after.lstrip('-').isdigit() else -1)
                if path.startswith('/api/'):
                    fn = app.gets.get(path[len('/api/'):])
                    if fn is not None:
                        q = {k: v[0] for k, v in parse_qs(u.query).items()}
                        try:
                            return self._send(200, fn(q))
                        except Exception as e:
                            return self._send(400, {'ok': False, 'error': str(e)})
                self._send(404, b'not found', 'text/plain')
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            name = urlparse(self.path).path[len('/api/'):]
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
                fn = app.actions.get(name)
                if fn is None:
                    raise RuntimeError(f'unknown action {name}')
                self._send(200, {'ok': True, 'result': fn(body)})
            except Exception as e:
                if name != 'heartbeat':
                    app.log(f'[{name}] {e}')
                try:
                    self._send(200, {'ok': False, 'error': str(e)})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        def _file(self, f):
            self._send(200, f.read_bytes(), TYPES.get(f.suffix, 'application/octet-stream'))

        def _events(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            s_after = l_after = 0
            if app.viewer:
                app.viewer(1)
            try:
                while True:
                    st = app.snapshot(s_after, l_after)
                    st['boot'] = app.boot
                    if st.get('samples'):
                        s_after = st['samples'][-1]['seq']
                    if st.get('logs'):
                        l_after = st['logs'][-1][0]
                    self.wfile.write(b'data: ' + json.dumps(clean(st), ensure_ascii=False).encode() + b'\n\n')
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                if app.viewer:
                    app.viewer(-1)

        def _frame(self, after):
            t_end = time.time() + 1.0
            while True:
                jpg, seq = app.jpeg()
                if jpg is not None and seq != after:
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(jpg)))
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('X-Seq', str(seq))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                if time.time() > t_end:
                    self.send_response(204)
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    return
                time.sleep(0.01)
    return Handler


def above_normal_priority():
    """Windows: the camera pages run above normal priority, so background work (sync clients, updaters) does not
    take the CPU the 30 fps hand detection needs."""
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        k32 = ctypes.WinDLL('kernel32')                               # own instance, not the shared windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                                       # see the module docstring
    daemon_threads = True


def serve(app):
    ap = argparse.ArgumentParser(description=f'glove console: {app.name}')
    ap.add_argument('--port', type=int, default=app.port)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    try:
        srv = Server(('127.0.0.1', a.port), handler(app))
    except OSError as e:
        print(f'端口 {a.port} 已被占用（{e}）：{app.name}页可能已经开着，或用 --port 换一个端口')
        if app.shutdown:
            app.shutdown()
        raise SystemExit(1)
    url = f'http://127.0.0.1:{a.port}'
    print(f'{app.name}: {url}  (Ctrl+C to exit)')
    app.log(f'{app.name}页启动 {url}' + ('' if glove_console.POWER_THROTTLING_OFF else
                                        '（未能关闭 Windows 节能节流：页面在后台时手部检测可能变慢）'))
    if app.jpeg is not None:
        above_normal_priority()                                       # camera pages: real time (D30)
    if app.start:
        app.start()
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if app.shutdown:
            app.shutdown()
        srv.server_close()
        print(f'{app.name} closed')
