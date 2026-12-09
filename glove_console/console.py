"""State machine shared by the collect and control pages: camera, colour wrist, policy, output stage, safety and
recording, for one session (glove_console/session.py).

role 'collect' (glove_console/collect.py): bare-hand trials, method 'Record only', always recorded, a wrist from
MediaPipe. collect_mode 'patch' = the a wrist wears the colour patches (picked colours required; the patch is
recorded with every frame, so the session model can be trained on it), 'bare' = no patches (no colour detection).
There is no station in this role: connect and the pressure tests refuse, so this page cannot pressurise.

role 'control' (glove_console/control.py): a trained model (any session's models/ or the p1–p10 bundles of
<BG_OUT>/deploy, glove_console/deploy.py) drives the outlet with one of the seven policies of bgclean.policy while
the a hand wears the glove; the a wrist comes from the colour patches when colours are set.
Offset of the colour wrist (D32, no calibration in the control page): a model trained on the patches carries the
offset of each session it was trained on (median p0 − patch of its trials). In one of those sessions that offset is
used ('model'); in any other session the median of the model's session offsets ('model_other': the marker is worn
the same way). A model trained on MediaPipe's p0 (p1–p10, bare-hand sessions) gets offset 0 ('zero': the patch is
taken as the wrist; flagged, not blocked).
Sessions of the control page (O12, CO12-1): any session folder, or today's <date>_<subject> (default p2), created
when missing; switching the evaluation mode on with no session open opens today's <date>_p2. Colours picked here
are saved into the open session too (a session without colours: 'load' takes the last colour set, as before).

Left / right are anatomical (CT2-1b): the camera's landmarks are in S1's slots (slot 0 = left hand,
vision.HandTracker), a_hand 'L' / 'R' is the participant's left / right hand, and the c hand is slot
config.c_slot(a_hand). Trials are written with meta 'slots': 'anatomical' (session.py). No experimenter band
online (CO2-1b, task O8): the experimenter stays out of view; a 'band_x_min' left in an old session.json or
console_last.json is ignored.

Threads: camera (vision.HandTracker, frames in order) -> policy (online.Policy, one frame at a time, so a slow
frame delays but never skips) -> latest command u in [0, 1]. The output stage runs at 50 Hz on its own: it maps
u to a pressure, applies smoothing and the rate limit, sends it to outlet 28 and runs the safety checks.

Command: u = clip((ŷ − y_lo) / (y_hi − y_lo), 0, 1) (1 − u when inverted), pressure = p_min + u · (p_max − p_min),
never above p_max or config.HARD_MAX_KPA. Default (D33): inverted, p_max 100 kPa, i.e. the more closed the predicted
hand (small ŷ: thumb tip near the fingertips), the higher the pressure; an open hand gets p_min.

Modes: idle -> countdown -> trial -> ending -> idle; idle -> test -> ending -> idle; any -> estop (latched until
reset). Ending ramps the pressure down at the rate limit, then turns the outlet off.

Glove test (control, O13; CO13-1, CO13-3): no camera, no model. A waveform (sine by default; triangle, square,
step, manual) from test_lo to test_hi kPa (test_hi <= p_max), test_cycles cycles of test_period, or of each period
of the list test_periods with TEST_PAUSE_S vented (0 kPa) in between, through the same output stage (smoothing, the
rate limit, which is not lifted, and every safety check). Always recorded (NNN_glovetest_<kind>/, today's <date>_p2
when no session is open); the station's ADC is polled at test_adc_hz (50 Hz) meanwhile and every reply goes into
adc.csv (regulator.py; CO13-2), back at config.ADC_HZ when the test ends, however it ends.

Camera (camera_keeper): there is no open / close button. The camera in p['camera'] (the last one used) opens when
the page starts and is kept open while the page is open in a browser tab (an /events stream, glove_console/web.py);
a camera that fails or disconnects is retried every CAM_RETRY_S. CAM_RELEASE_S after the last tab of the page is
closed (idle only), the camera is released, so the other page (collect <-> control) can take it; it reopens when a
tab connects again. camera_select switches to another index.

MediaPipe (D29) runs only on the frames of a trial, from the go (the end of the countdown) to the stop, with
detectors created afresh during the countdown, as each training video was extracted from its first frame. Idle
frames give the preview and the colour patch only.

Latency (D29): the policy predicts only the newest frame. While a newer frame is already queued (the policy fell
behind, e.g. the frames held back until both hands were seen), a frame only updates the state and the command
stays at the last prediction; nothing in the state depends on a prediction, so the newest one is unchanged.

Safety: E-STOP sends `s` (all valves off) before anything else; the browser sends a heartbeat every 0.5 s and a
trial or test ends if it stops for 2 s; a trial ends at its maximum duration; both hands undetected for longer
than lost_ms -> hold or zero (setting); measured pressure above max(p_max, command) + margin for 0.3 s -> E-STOP;
serial link lost, or no reply from the station for 2 s while the outlet is driven (the firmware ignores serial in
STANDALONE mode) -> E-STOP state; STANDALONE or a silent station also blocks starting.

Evaluation mode (control, O9; CO9-2, glove_console/eval_mode.py): the page chooses the task (BP / BO), the
console loads p2's cL deployment bundle of it and the model of each pressurised trial is drawn at random ('next');
the model and method choices are locked meanwhile. A pressurised trial needs an open draw that has not run, with
its model; when the trial ran, the draw waits for the experimenter's mark (success / failure / void). Dry runs
are free (the current model) and do not count. Records (O10): every change is written to the session's
eval_state.json and eval_log.csv; a pressurised trial of the mode is always recorded and its meta.json gets an
'eval' block (task, model, mark, draw, seed), its mark written when the experimenter marks it; opening the session
again (also after the page was restarted) restores the draws, the tally and, if it was on, the mode.

a hand's wrist (a_wrist): 'hand' = MediaPipe p0, as in the training data; 'colour' = coloured patches worn at the
wrist (glove_console/wrist.py). The policies read only p0 (x, y) of the a hand. On the camera thread each frame,
while colours are set: patch -> wrist estimate w = patch + offset (wrist_dx, wrist_dy, image-normalised) ->
WristInput: c hand = the MediaPipe hand that is not at w, a slot = w. With 'colour' that is the policy input; with
'hand' it is only shown and recorded.
"""

import copy
import pickle
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from bgclean import config as BC
from bgclean.policy import MODELS, predict_state
from glove_console import config as C
from glove_console import eval_mode as EM
from glove_console import recorder as R
from glove_console import session as SS
from glove_console import wrist as W
from glove_console.vision import HandTracker, jpeg, preview, probe_cameras

DEFAULTS = {
    'subject': '', 'notes': '', 'collect_mode': 'patch',
    'task': 'bp', 'a_hand': 'R', 'method': 'Record only',
    'p_max': 100.0, 'p_min': 0.0, 'invert': True, 'y_lo': None, 'y_hi': None,  # closed hand = high pressure (D33)
    'rate': 150.0, 'smooth_tau': 0.0, 'lost_ms': 500, 'lost_action': 'hold',
    'max_s': 60.0, 'countdown': 3.0, 'dry_run': True, 'confirm': True,
    'margin': 15.0, 'record': True, 'record_video': False,
    'camera': '0', 'cam_w': 1280, 'cam_h': 720, 'detectors': 2,
    'a_wrist': 'hand', 'lock_c_hand': False, 'wrist_dx': 0.0, 'wrist_dy': 0.0,
    'test_kind': 'sine', 'test_lo': 0.0, 'test_hi': 50.0, 'test_period': 4.0, 'test_cycles': 5,   # glove test (O13)
    'test_periods': '', 'test_adc_hz': C.ADC_TEST_HZ,
}
LIVE_KEYS = {'notes', 'p_max', 'p_min', 'invert', 'y_lo', 'y_hi', 'rate', 'smooth_tau', 'lost_ms', 'lost_action',
             'max_s', 'margin', 'test_hi', 'confirm'}                 # test_hi: the manual test's level
TEST_KINDS = ('sine', 'triangle', 'square', 'step', 'manual')        # the old console's 'ramp' = triangle
TEST_LABEL = {'sine': '正弦', 'triangle': '三角波', 'square': '方波', 'step': '阶跃', 'manual': '手动'}
ACTIVE = ('countdown', 'trial', 'test', 'ending')
ROLES = ('collect', 'control')
RELIABLE_R2 = 0.3                                                     # below: the model is flagged unreliable
CAM_RETRY_S = 3.0                                                     # camera index not open: try again after
CAM_RELEASE_S = 10.0                                                  # no tab of this page this long: release it
CAM_GRACE_S = 30.0                                                    # after start: open before a tab connects


# ---------------------------------------------------------------------- glove test (O13, CO13-1)

def parse_periods(txt):
    """'4, 2, 1, 0.5' -> [4.0, 2.0, 1.0, 0.5]; empty -> []."""
    parts = [x for x in re.split(r'[,，;；\s]+', str(txt or '').strip()) if x]
    try:
        return [float(x) for x in parts]
    except ValueError:
        raise RuntimeError(f'周期列表格式不对：{txt}（例：4, 2, 1, 0.5）') from None


def test_plan(p):
    """The segments of a glove test with settings p: test_cycles cycles of each period (the list test_periods, else
    test_period), TEST_PAUSE_S vented in between; [] for 'manual' (until stopped). Raises on a bad setting."""
    kind, lo, hi = p['test_kind'], float(p['test_lo']), float(p['test_hi'])
    p_max = min(float(p['p_max']), C.HARD_MAX_KPA)
    if kind not in TEST_KINDS:
        raise RuntimeError(f'未知波形 {kind}')
    if hi > p_max + 1e-9:
        raise RuntimeError(f'最高气压 {hi:g} kPa 超过 p_max {p_max:g} kPa（在「气压映射」里调 p_max，硬上限 '
                           f'{C.HARD_MAX_KPA:.0f} kPa）')
    if kind == 'manual':
        return []
    if not 0.0 <= lo < hi:
        raise RuntimeError('最低气压要 ≥ 0 且低于最高气压')
    periods = parse_periods(p['test_periods']) or [float(p['test_period'])]
    if min(periods) < C.TEST_MIN_PERIOD_S:
        raise RuntimeError(f'周期至少 {C.TEST_MIN_PERIOD_S:g} s')
    n = int(p['test_cycles'])
    if n < 1:
        raise RuntimeError('周期数至少 1')
    segs, t = [], 0.0
    for i, per in enumerate(periods):
        t += C.TEST_PAUSE_S if i else 0.0
        segs.append({'period_s': per, 'cycles': n, 't0': round(t, 4), 't1': round(t + n * per, 4)})
        t += n * per
    return segs


def test_wave(kind, ph):
    """Waveform value in [0, 1] (0 = lowest, 1 = highest pressure) at phase ph in [0, 1) of a cycle."""
    if kind == 'sine':
        return float(0.5 - 0.5 * np.cos(2 * np.pi * ph))
    if kind == 'triangle':
        return float(1 - abs(2 * ph - 1))
    if kind == 'square':
        return 1.0 if ph < 0.5 else 0.0
    return 1.0                                                        # step, manual: held at the highest


def max_slope(kind, lo, hi, period):
    """Largest slope of the waveform (kPa/s); None for steps (square, step: their edges always meet the rate limit)."""
    if kind == 'sine':
        return float(np.pi * (hi - lo) / period)
    if kind == 'triangle':
        return float(2 * (hi - lo) / period)
    return None


class Console:
    def __init__(self, role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.lock = threading.RLock()
        self.logs, self.log_seq = deque(maxlen=400), 0
        self.p = dict(DEFAULTS)
        if role == 'control':
            self.p['method'] = C.DEFAULT_METHOD
        last = SS.last_camera()                                       # the camera index; size and detectors: defaults
        if last.get('camera') is not None:
            self.p['camera'] = str(last['camera'])
        self.session = None
        self.reg = None
        self.cam = HandTracker(log=self.log, detect=False)            # MediaPipe only in trials (D29)
        self.cam_lock = threading.Lock()                              # one open / probe at a time
        self.cam_opening, self.cam_note, self.cameras, self.probing = None, None, None, False
        self.viewers, self.viewers_t, self.viewers_seen = 0, time.time(), False
        self.t_boot, self.closing = time.time(), False
        self.bundle, self.bundle_name, self.model_meta = None, None, None
        self._lstm_cache = (None, None)                                # (bundle, Direct-LSTM CPU models)
        self.offset_src = 'zero'                                      # 'model' / 'model_other' / 'zero' (D32)
        self.mode, self.estop_reason, self.end_reason, self.ending_since = 'idle', '', '', 0.0
        self.trial, self.test, self.policy, self.gen = None, None, None, 0
        self.live = {'y': None, 'u': None, 'post': None, 'progress': None, 'waiting': False, 'lost': False,
                     'compute_ms': None, 'latency_ms': None}
        self.last_seen = 0.0                                          # both hands detected
        self.det_hist = deque(maxlen=60)
        self.raw_hist = deque(maxlen=90)                              # recent frames with both hands (policy warm-up)
        self.jpeg, self.jpeg_seq = None, 0
        self.samples, self.sample_seq = deque(maxlen=1500), 0
        self.heartbeat = time.time()
        self.p_out, self.p_smooth, self.out_on, self.last_send, self.last_mv = 0.0, 0.0, False, 0.0, None
        self.over_since = None
        self.method_auto = True                                       # method not chosen by hand since the model load
        self.last_summary = None
        self.eval, self.eval_on, self.eval_task = None, False, EM.TASKS[0]   # evaluation mode (O9)
        self.eval_io = threading.Lock()                               # eval_state.json, eval_log.csv, meta (O10)
        self.eval_closing = {}                                        # trial folder -> its recorder's closing thread
        self.frames_q = queue.Queue()
        self.wrist, self.wsel = W.ColourWrist(), W.WristInput()
        self.wrist_hist = deque(maxlen=60)                            # (patch found, colours found, ms, per colour)
        self.last_bgr = None
        self.colours_from = None                                      # where the current colours came from
        if role == 'collect' and C.COLOURS.exists():
            try:
                self.colour_load(C.COLOURS)
            except Exception as e:                                    # a bad file must not stop the page
                self.log(f'[colour] 无法载入 {C.COLOURS.name}：{e!r}')
        threading.Thread(target=self._policy_loop, daemon=True).start()
        threading.Thread(target=self._output_loop, daemon=True).start()

    # ------------------------------------------------------------------ utils

    def log(self, msg):
        with self.lock:
            self.log_seq += 1
            self.logs.append((self.log_seq, time.strftime('%H:%M:%S'), str(msg)))

    @property
    def c_slot(self):
        return C.c_slot(self.p['a_hand'])

    def y_range(self):
        lo, hi = self.p['y_lo'], self.p['y_hi']
        if self.bundle is not None:
            lo = self.bundle['y_range'][0] if lo is None else lo
            hi = self.bundle['y_range'][1] if hi is None else hi
        return lo, hi

    def u_of(self, y):
        lo, hi = self.y_range()
        if y is None or lo is None or hi is None or hi <= lo:
            return None
        u = float(np.clip((y - lo) / (hi - lo), 0.0, 1.0))
        return 1.0 - u if self.p['invert'] else u

    def p_of(self, u):
        p_max = min(float(self.p['p_max']), C.HARD_MAX_KPA)
        return float(np.clip(self.p['p_min'] + u * (p_max - self.p['p_min']), 0.0, p_max))

    def _idle_guard(self, what='先结束当前 trial / 测试'):
        with self.lock:
            if self.mode in ACTIVE:
                raise RuntimeError(what)

    # ------------------------------------------------------------------ session

    def session_open(self, name=None, subject=None):
        """collect: continue session `name`, or start today's session of `subject`; control: open session `name`
        (its colours and camera settings)."""
        self._idle_guard()
        if self.role == 'collect':
            if name:
                if not SS.folder(name).is_dir():
                    raise RuntimeError(f'没有会话 {name}')
            else:
                name = SS.new_name(subject or '')
            SS.ensure(name, subject or None)
        else:
            if not name or not SS.folder(name).is_dir():
                raise RuntimeError(f'没有会话 {name}')
        i = SS.info(name)
        with self.lock:
            changed = name != self.session
            if changed:                                               # the evaluation belongs to its session
                self.eval, self.eval_on = None, False
            self.session = name
            self.p['subject'] = i.get('subject', name.split('_', 1)[1])
            cam = i.get('camera') or {}
            if not self.cam.running and cam.get('camera') is not None:  # the keeper opens the session's camera
                self.p['camera'] = str(cam['camera'])
        f = SS.colours_file(name)
        if self.role == 'collect':
            if f.exists():                                            # continuing: the colours of this session
                self.colour_load(f)
            elif self.wrist.colours:
                self.wrist.save(f)
        else:
            if f.exists():
                self.colour_load(f)
            else:
                cfg = SS.trial_colours(name)                          # older sessions: from a collection trial
                if cfg:
                    n = self.wrist.load_config(cfg)
                    self.wsel.reset()
                    self.colours_from = 'session'
                    self.log(f'[colour] 载入 {n} 种颜色：会话 {name} 的采集 trial')
                elif self.wrist.colours:
                    self.log(f'[colour] 会话 {name} 没有保存颜色，沿用当前的颜色')
            self._apply_model_offset()
        self.log(f'[session] {name}')
        if self.role == 'control' and (changed or self.eval is None):
            self._eval_restore(name)

    def session_today(self, subject=None):
        """control: open today's session <date>_<subject> (default the evaluation's subject p2), created when missing
        (O12, CO12-1): the evaluation collects nothing, so it needs no collect page."""
        if self.role != 'control':
            raise RuntimeError('采集页用「新会话（今天）」')
        self._idle_guard()
        subject = SS.clean_subject((subject or '').strip() or EM.SOURCE)
        name = SS.new_name(subject)
        new = not SS.folder(name).is_dir()
        SS.ensure(name, subject)
        self.log(f"[session] {'新建' if new else '打开'}今天的会话 {name}")
        self.session_open(name)
        return {'name': name, 'new': new}

    # ------------------------------------------------------------------ station

    def connect(self, port):
        if self.role != 'control':
            raise RuntimeError('采集页不连接气压站')
        from glove_console.regulator import Regulator, SimRegulator
        self._idle_guard()
        self.disconnect()
        reg = SimRegulator(log=self.log) if port == 'sim' else Regulator(port, log=self.log)
        if not reg.sim:
            time.sleep(2.0)                                           # the board may reset on open (as vc2_control.py)
            reg.off()
            reg.ping()
        with self.lock:
            self.reg, self.out_on, self.last_mv = reg, False, None
        self.log(f'[station] connected {reg.port}, outlet {C.OUTLET}')

    def disconnect(self):
        with self.lock:
            reg, self.reg = self.reg, None
            if self.mode in ACTIVE:
                self._estop_locked('串口断开')
        if reg is not None:
            reg.close()
            self.log(f'[station] disconnected {reg.port}')

    # ------------------------------------------------------------------ camera

    def camera_start(self, only_if_closed=False):
        """Open p['camera'] (index, or a video path for replay tests); raises with the reason."""
        with self.lock:
            if self.mode in ('countdown', 'trial'):
                raise RuntimeError('trial 进行中不能切换摄像头')
        src = str(self.p['camera']).strip()
        if src.isdigit():
            source = int(src)
        else:                                                         # a video file (replay tests), relative to the repo
            path = Path(src) if Path(src).is_absolute() else C.ROOT / src
            if not path.is_file():
                raise RuntimeError(f'找不到视频文件 {src}')
            source = str(path)
        with self.cam_lock:
            if only_if_closed and self.cam.running:
                return
            self.cam_opening, self.cam_note = src, None
            try:
                self.wsel.reset()
                self.wrist_hist.clear()
                self.cam.start(source, self._on_frame, (int(self.p['cam_w']), int(self.p['cam_h'])),
                               int(self.p['detectors']))
            finally:
                self.cam_opening = None
        cam = {'camera': src, 'cam_w': int(self.p['cam_w']), 'cam_h': int(self.p['cam_h']),
               'detectors': int(self.p['detectors'])}
        SS.save_camera(**cam)
        if self.session:
            SS.update_info(self.session, camera={**cam, 'wh': list(self.cam.wh) if self.cam.wh else None})

    def camera_select(self, camera):
        """Switch to another camera (index or video path); the keeper retries it if it does not open now."""
        self._idle_guard('trial 进行中不能切换摄像头')
        self.p['camera'] = str(camera).strip()
        self.log(f'[camera] 切换到摄像头 {self.p["camera"]}')
        self.camera_start()

    def camera_stop(self):
        with self.lock:
            if self.mode in ('countdown', 'trial'):
                raise RuntimeError('trial 进行中不能关摄像头')
        self.cam.stop()

    def camera_probe(self):
        """List the cameras (indices 0–3) for the page's camera menu."""
        self.probing = True
        try:
            with self.cam_lock:
                cur = self.cam.source if self.cam.running and isinstance(self.cam.source, int) else None
                self.cameras = probe_cameras(skip=() if cur is None else (cur,))
        finally:
            self.probing = False
        return self.cameras

    def viewer(self, delta):
        """A browser tab of this page connected (+1) or closed (−1) its /events stream."""
        with self.lock:
            self.viewers = max(0, self.viewers + delta)
            self.viewers_t = time.time()
            self.viewers_seen = self.viewers_seen or delta > 0

    def start_camera_keeper(self):
        threading.Thread(target=self._camera_keeper, daemon=True).start()

    def _camera_keeper(self):
        """Open the camera at start, keep it open while a tab shows the page, release it CAM_RELEASE_S after the
        last tab closed (see the module docstring)."""
        last_err, next_try, first, probed = None, 0.0, True, False
        while not self.closing:
            now = time.time()
            with self.lock:
                idle = self.mode == 'idle'
                hold = CAM_RELEASE_S if self.viewers_seen else CAM_GRACE_S
                want = self.viewers > 0 or now - (self.viewers_t if self.viewers_seen else self.t_boot) < hold
            src = str(self.p['camera']).strip()
            if idle and self.cam_opening is None:
                if self.cam.running and not want and src.isdigit():
                    self.cam.stop()
                    self.cam_note = '本页没有打开的浏览器标签，摄像头已释放给另一个页面；打开本页后自动重新开启'
                    self.log('[camera] 本页的浏览器标签都关了：释放摄像头，供另一个页面使用')
                elif not self.cam.running and want and now >= next_try and (first or src.isdigit()):
                    first = False
                    try:
                        self.camera_start(only_if_closed=True)
                        last_err = None
                    except Exception as e:
                        if str(e) != last_err:
                            self.log(f'[camera] {e}' + ('（每 3 s 自动重试）' if src.isdigit() else ''))
                        last_err = str(e)
                        next_try = time.time() + CAM_RETRY_S
                    if not probed and (self.cam.running or isinstance(last_err, str)):
                        probed = True
                        try:
                            self.camera_probe()
                        except Exception as e:
                            self.log(f'[camera] 查找摄像头出错：{e!r}')
                elif not self.cam.running and not src.isdigit() and not first and self.cam_note is None \
                        and not self.cam.error:                       # a video file (replay tests) has ended
                    self.cam_note = '视频已播放完：在"切换摄像头"里选择来源'
            time.sleep(0.5)

    def _colours_on(self):
        return not (self.role == 'collect' and self.p['collect_mode'] == 'bare')

    def _on_frame(self, f):
        raw, bgr, c = f['raw'], f['bgr'], self.c_slot
        colour = self.role == 'control' and self.p['a_wrist'] == 'colour'
        lock_c_hand = colour and self.p['lock_c_hand']
        with self.lock:
            trial = self.trial if self.mode in ('countdown', 'trial') else None
            if trial is not None and f['t'] < trial['t_go_perf']:     # captured before the go: not in the trial
                trial = None
            gen = self.gen
        if bgr is not None:
            self.last_bgr = bgr
            wh = (bgr.shape[1], bgr.shape[0])
        else:
            wh = tuple(self.cam.wh or (int(self.p['cam_w']), int(self.p['cam_h'])))
        img = res = w = a_mp = None
        if bgr is not None:
            img = cv2.flip(bgr, 1)
            if self._colours_on() and (self.wrist.ready or f['idx'] % 2 == 0):
                res = self.wrist.find(img)                            # None: no colours, or picking
        pol_raw, draw_raw, wrow = raw, raw, {}
        patch = None if res is None else res['patch']
        if res is not None or colour:
            if trial is not None and trial['enq'] == 0:               # each trial starts afresh (= wrist.compose)
                self.wsel.reset()
            w = None if patch is None else patch + np.array([self.p['wrist_dx'], self.p['wrist_dy']]) * wh
            if lock_c_hand:
                raw, comp = W.locked_input(f['detections'], w, wh, c)
                f = {**f, 'raw': raw}
            else:
                comp, _, a_mp = self.wsel(raw, w, wh, c)
            if colour:
                pol_raw, draw_raw = comp, comp.copy()
                draw_raw[1 - c] = 0.0 if a_mp is None else a_mp      # drawn: MediaPipe's a hand, if it found one
            if res is not None:
                sc = np.asarray(wh, float)
                p0 = None if a_mp is None else a_mp[0, :2] * sc
                wrow = {'patch_x': None if patch is None else round(float(patch[0]), 2),
                        'patch_y': None if patch is None else round(float(patch[1]), 2),
                        'n_colours': res['n'], 'colour_ms': round(res['ms'], 2),
                        'wrist_x': None if w is None else round(float(w[0]), 2),
                        'wrist_y': None if w is None else round(float(w[1]), 2),
                        'a_mp_x': None if p0 is None else round(float(p0[0]), 2),
                        'a_mp_y': None if p0 is None else round(float(p0[1]), 2)}
                with self.lock:
                    self.wrist_hist.append((patch is not None, res['n'], res['ms'],
                                            tuple(d is not None for d in res['dets'])))
        det = pol_raw.reshape(2, -1).any(1)
        wrow.update(det_c=int(det[c]), det_a=int(det[1 - c]))
        now = time.time()
        if f.get('detected', True):                                   # MediaPipe ran on this frame
            with self.lock:
                self.det_hist.append(det)
                if det.all():
                    self.last_seen = now
                    self.raw_hist.append(pol_raw)
        if trial is not None:
            trial['enq'] += 1
            self.frames_q.put((gen, {**f, 'pol_raw': pol_raw, 'wrist': wrow,
                                     'patch': None if res is None else np.full(2, np.nan) if patch is None
                                     else np.asarray(patch, float)}))
            if trial['rec'] is not None and bgr is not None:
                trial['rec'].video(bgr)
        if f['idx'] % 2 == 0 and img is not None and self.wrist.frozen is None:
            if res is not None and res['union'] is not None:
                W.dim(img, W.full(res['union'], img.shape))
            p0 = None if a_mp is None else a_mp[0, :2] * wh
            jpg = preview(None, draw_raw, c, img=img, draw=None if res is None else (lambda im: W.draw(im, res, w, p0)))
            with self.lock:
                self.jpeg, self.jpeg_seq = jpg, self.jpeg_seq + 1

    # ------------------------------------------------------------------ colour wrist

    def _colour_guard(self):
        with self.lock:
            if self.mode in ('countdown', 'trial', 'ending'):
                raise RuntimeError('trial 进行中不能改颜色标记或偏移')

    def _show_frozen(self):
        img = self.wrist.render_frozen()
        if img is not None:
            jpg = jpeg(img)
            with self.lock:
                self.jpeg, self.jpeg_seq = jpg, self.jpeg_seq + 1

    def colour_freeze(self):
        self._colour_guard()
        bgr = self.last_bgr
        if not self.cam.running:
            raise RuntimeError('摄像头未开启')
        if bgr is None:
            raise RuntimeError('摄像头还没有画面，稍等再试')
        self.wrist.freeze(cv2.flip(bgr, 1))
        self._show_frozen()
        self.log('[colour] 画面已冻结：在画面上拖框（或点击）选取每个颜色区块，完成后按"完成取色"')

    def colour_done(self):
        self.wrist.unfreeze()
        self.wsel.reset()
        if self.wrist.colours:
            self.wrist.save(C.COLOURS)
            where = [C.COLOURS.name]
            if self.session:                                          # control too (O12): sessions made here
                self.wrist.save(SS.colours_file(self.session))
                where.insert(0, f'{self.session}/colours.json')
            self.colours_from = 'picked'
            self.log(f'[colour] 跟踪 {len(self.wrist.colours)} 种颜色，已保存 {"、".join(where)}')

    def colour_pick(self, box):
        self._colour_guard()
        msg = self.wrist.pick(box)
        self._show_frozen()
        self.log(f'[colour] {msg}')

    def colour_undo(self):
        self._colour_guard()
        self.wrist.undo()
        self._show_frozen()

    def colour_clear(self):
        self._colour_guard()
        self.wrist.clear()
        self._show_frozen()

    def colour_load(self, path=None):
        """path None: this session's colours (control), else the last colour set."""
        if path is None:
            self._colour_guard()
            cands = ([SS.colours_file(self.session)] if self.session else []) + [C.COLOURS]
            path = next((f for f in cands if f.exists()), None)
            if path is None:
                raise RuntimeError('没有保存的颜色')
        n = self.wrist.load(path)
        self.wsel.reset()
        self._show_frozen()
        self.colours_from = 'session' if path.name == 'colours.json' else 'last'
        if self.session and self.role == 'collect' and self.colours_from != 'session':
            self.wrist.save(SS.colours_file(self.session))
        self.log(f'[colour] 载入 {n} 种颜色：{SS.rel(path)}')

    def colour_set(self, d):
        if any(k in d for k in ('dh', 'ds', 'dv', 'min_area')):
            self._colour_guard()
        self.wrist.set(**{k: d[k] for k in ('dh', 'ds', 'dv', 'min_area', 'view') if k in d})
        self._show_frozen()
        if self.session and self.role == 'collect' and self.wrist.colours and self.wrist.frozen is None \
                and any(k in d for k in ('dh', 'ds', 'dv', 'min_area')):
            self.wrist.save(SS.colours_file(self.session))

    def _detect_on(self, t_perf):
        """MediaPipe for the frames captured from t_perf on (a fresh detection run, vision.HandTracker)."""
        with self.lock:
            self.det_hist.clear()
        self.cam.detect_from(t_perf)

    def wrist_info(self):
        with self.lock:
            hist = list(self.wrist_hist)
            wh = self.cam.wh
            src, dx, dy = self.p['a_wrist'], self.p['wrist_dx'], self.p['wrist_dy']
        out = {'source': src, 'colours': self.wrist.describe(), 'margins': dict(self.wrist.m),
               'min_area': self.wrist.min_area, 'view': self.wrist.view, 'frozen': self.wrist.frozen is not None,
               'ready': self.wrist.ready, 'offset': [dx, dy], 'offset_px': [dx * wh[0], dy * wh[1]] if wh else None,
               'offset_src': self.offset_src, 'colours_from': self.colours_from, 'on': self._colours_on()}
        if hist:
            out.update(rate=float(np.mean([h[0] for h in hist])), n_vis=float(np.mean([h[1] for h in hist])),
                       ms=float(np.median([h[2] for h in hist])))
            per = [h[3] for h in hist if len(h[3]) == len(out['colours'])]
            if per:
                out['per_colour'] = np.mean(per, axis=0).tolist()
        return out

    # ------------------------------------------------------------------ model (control)

    def load_model(self, kind, source, task, a_hand, by_eval=False):
        """kind 'session': models/<task>_a<hand>.pkl of session `source`; 'paper': the p1–p10 bundle of participant
        `source` (<BG_OUT>/deploy/<p>_<task>_c<L/R>.pkl). a_hand is anatomical. In the evaluation mode only the
        mode itself loads (by_eval)."""
        if self.role != 'control':
            raise RuntimeError('只有控制页加载模型')
        if self.eval_on and not by_eval:
            raise RuntimeError('评估模式下模型由抽取决定（先关闭评估模式）')
        self._idle_guard()
        if kind == 'session':
            f = SS.model_file(source, task, a_hand)
            name = f'{source}/{task}_a{a_hand}'
            report = SS.read_json(SS.report_file(source, task, a_hand), {}) or {}
        elif kind == 'paper':
            f = C.DEPLOY / f'{C.unit_name(source, task, C.c_slot(a_hand))}.pkl'
            name, report = f.stem, {}
        else:
            raise RuntimeError(f'未知模型来源 {kind}')
        if not f.exists():
            raise RuntimeError(f'没有模型 {name}')
        b = pickle.load(open(f, 'rb'))
        if not isinstance(b, dict) or not str(b.get('format', '')).startswith('bgclean'):
            raise RuntimeError(f'{name} 不是本仓库的模型（旧控制台的模型不能在这里运行，请重新训练）')
        with self.lock:
            if self.mode in ACTIVE:
                raise RuntimeError('先结束当前 trial / 测试')
            self.bundle, self.bundle_name = b, name
            self.model_meta = {'kind': kind, 'source': source, 'file': SS.rel(f), 'report': report}
            i = b['info']
            self.p.update(task=i['task'], a_hand=i['a_hand'], y_lo=None, y_hi=None)
            self.method_auto = True
            self.p['method'] = self._default_method()
            if i.get('a_input') == 'colour' or self.wrist.colours:
                self.p['a_wrist'] = 'colour'
        self._apply_model_offset()
        i = b['info']
        self.log(f'[model] {name}: k {i["k"]}, {i["n_trials"]} trials, y range {b["y_range"][0]:.3f}–{b["y_range"][1]:.3f}'
                 + ('，a 手腕 = 颜色标记' if i.get('a_input') == 'colour' else ''))
        threading.Thread(target=self._warm_policy, args=(b, self.p['method']), daemon=True).start()

    def _warm_policy(self, b, method):
        """Run the policy once over ~60 frames of one of the model's own trials, so the first trial does not pay
        the first-call costs (a 3 s step was seen otherwise, and the frame queue then lags for seconds)."""
        try:
            from glove_console.online import Policy
            raw = None
            for tid in b['info'].get('tids', []):
                if '/' in tid:                                        # session trials: 'session/trial'
                    d = C.SESSIONS / tid
                    if (d / 'landmarks.npy').exists():
                        raw = SS.landmarks(d, SS.read_json(d / 'meta.json', {}) or {})
                        break
                else:                                                 # p1–p10 bundles: the trial's S1 landmarks
                    f = BC.out_root() / 's1' / f'{tid}.npz'
                    if f.exists():
                        with np.load(f) as z:
                            raw = z['raw']
                        break
            if raw is None:
                with self.lock:
                    raw = np.stack(self.raw_hist) if len(self.raw_hist) >= 30 else None
            t0 = time.perf_counter()
            if raw is None:                                           # no frames at hand: the models' first predict
                fit, k = b['fit'], int(b['info']['k'])                # holds the first-call cost (GB: ~2.6 s)
                x = np.zeros((2, fit['models']['Direct-Linear'].model.n_features_in_))
                predict_state(fit, x, {p: np.full((2, k), 1.0 / k) for p in ('T', 'rel')}, MODELS)
                if b.get('lstm'):
                    from bgclean.sequence import Stream
                    Stream(b['lstm'], self.lstm_models(b)).step(np.zeros(len(b['lstm']['runs'][0]['xm'])))
                self.log(f'[model] 预热完成（只预热模型，{1000 * (time.perf_counter() - t0):.0f} ms）')
                return
            methods = C.methods_of(b)
            for m in dict.fromkeys([method if method in methods else C.DEFAULT_METHOD]
                                   + ([C.LSTM] if C.LSTM in methods else [])):
                pol = Policy(b, m, lstm_models=self.lstm_models(b))
                for f in raw[:60]:
                    pol.step(f)
            self.log(f'[model] 预热完成（{1000 * (time.perf_counter() - t0):.0f} ms）')
        except Exception as e:                                        # warm-up only: never fatal
            self.log(f'[model] 预热跳过：{e!r}')

    def lstm_models(self, b):
        """Direct-LSTM's CPU models of bundle b, built once per loaded bundle (stateless in eval mode: every trial's
        online.Policy keeps its own (h, c)); None for a bundle without Direct-LSTM."""
        if not b.get('lstm'):
            return None
        with self.lock:
            if self._lstm_cache[0] is b:
                return self._lstm_cache[1]
        from bgclean.sequence import models
        mods = models(b['lstm'])
        with self.lock:
            self._lstm_cache = (b, mods)
        return mods

    def model_offsets(self):
        """{session: offset} a colour model was trained with (older bundles: their one session)."""
        i = (self.bundle or {}).get('info', {})
        if i.get('a_input') != 'colour':
            return {}
        return i.get('wrist_offsets') or {i['source']: i['wrist_offset']}

    def _apply_model_offset(self):
        """The offset comes from the model, never from a calibration (D32, module docstring): this session's own if
        the model was trained on it, else the median of its sessions' offsets; 0 for a MediaPipe-trained model."""
        offs = self.model_offsets()
        with self.lock:
            if self.session in offs:
                dx, dy = offs[self.session]
                self.offset_src = 'model'
            elif offs:
                dx, dy = np.median(np.asarray(list(offs.values()), float), axis=0)
                self.offset_src = 'model_other'
            else:
                dx, dy = 0.0, 0.0
                self.offset_src = 'zero'
            self.p.update(wrist_dx=float(dx), wrist_dy=float(dy))

    def model_info(self):
        b = self.bundle
        if b is None:
            return None
        i, mm = b['info'], self.model_meta or {}
        rep = mm.get('report') or {}
        methods = C.methods_of(b)
        r2 = i.get('offline_r2', {}) or rep.get('r2', {})
        best = max((m for m in C.LEARNED if m in r2), key=r2.get, default=None)
        return {'name': self.bundle_name, 'kind': mm.get('kind'), 'source': mm.get('source'), 'file': mm.get('file'),
                'task': i['task'], 'a_hand': i['a_hand'], 'unit': i.get('unit'),
                'k': i['k'], 'n_trials': i['n_trials'], 'wh': list(i['wh']), 'wh_all': i.get('wh_all'),
                'y_range': list(b['y_range']), 'y_minmax': list(b['y_minmax']), 'methods': methods,
                'offline_r2': r2, 'rmse': rep.get('rmse', {}), 'best': best, 'best_r2': r2.get(best) if best else None,
                'reliable': None if best is None else r2[best] >= RELIABLE_R2, 'fitted': i.get('fitted'),
                'r2_kind': i.get('offline_r2_kind', '论文留一' if i.get('offline_r2') else None),
                'a_input': i.get('a_input', 'hand'), 'offsets': self.model_offsets(),
                'sessions': i.get('sessions') or [i['source']], 'patch_rate': i.get('patch_rate'),
                'paper': mm.get('kind') == 'paper'}

    def _default_method(self):
        """The model of the next trial after a model load: the one chosen on the page, if it is one of the seven,
        else config.DEFAULT_METHOD. Never the best leave-one-out R² (O4; the old console's default): which model an
        evaluation trial uses is set by its protocol (O9) and chosen on the page."""
        m = self.p.get('method')
        return m if m in C.LEARNED else C.DEFAULT_METHOD

    def trial_use(self, name, use):
        if self.role != 'collect' or not self.session:
            raise RuntimeError('先打开会话')
        SS.set_use(self.session, name, use)
        self.log(f'[collect] {name}：{"用于" if use else "不用于"}训练')

    # ------------------------------------------------------------------ evaluation mode (O9, CO9-2)

    def _eval_load(self):
        """The open session's evaluation from its eval_state.json (seed and draws); a new seed the first time."""
        f = SS.eval_state_file(self.session)
        st = SS.read_json(f, None)
        if isinstance(st, dict) and st.get('seed') is not None:
            return EM.Evaluation.from_state(st)
        ev = EM.Evaluation(EM.new_seed())
        SS.write_json(f, {**ev.to_state(False, self.eval_task), 'created': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.log(f'[eval] 新的随机种子 {ev.seed}（{f.name}）')
        return ev

    def _eval_restore(self, name):
        """Opening a session: its evaluation from eval_state.json, and the mode back on if it was on (O10)."""
        st = SS.read_json(SS.eval_state_file(name), None)
        if not isinstance(st, dict) or st.get('seed') is None:
            return
        ev = EM.Evaluation.from_state(st)
        task = st.get('task') if st.get('task') in EM.TASKS else EM.TASKS[0]
        with self.lock:
            self.eval, self.eval_task = ev, task
        od = ev.open()
        self.log(f"[eval] 恢复本会话的评估：种子 {ev.seed}，{len(ev.draws)} 次抽取，计数 "
                 + '、'.join(f"{EM.LABEL[t]} {sum(r['counted'] for r in ev.tally(t))}" for t in EM.TASKS)
                 + (f"；未标记：{EM.LABEL[od['task']]} 抽取 #{od['n']} {od['model']}" if od else ''))
        if st.get('on'):
            try:
                self.eval_set(on=True, task=task)
            except Exception as e:                                    # e.g. the bundle is missing: stays off
                self.log(f'[eval] 评估模式未能恢复：{e}')

    def _eval_save(self, sync=False):
        """Write eval_state.json and eval_log.csv of the current state (in a thread unless sync)."""
        if sync:
            self._eval_write()
        else:
            threading.Thread(target=self._eval_write, daemon=True).start()

    def _eval_write(self):
        with self.eval_io:                                            # each write takes the state current then
            with self.lock:
                ev, sess = self.eval, self.session
                if ev is None or not sess:
                    return
                st = copy.deepcopy(ev.to_state(self.eval_on, self.eval_task))
                rows = ev.log_rows()
            try:
                old = SS.read_json(SS.eval_state_file(sess), {}) or {}
                SS.write_json(SS.eval_state_file(sess), {**st, 'created': old.get('created', st['updated'])})
                EM.write_log(SS.eval_log_file(sess), rows)
            except Exception as e:
                self.log(f'[eval] 写评估记录出错：{e!r}')

    def _eval_meta(self, sess, block, trial):
        """Write the mark into the trial's meta.json, after its recorder has written it."""
        th = self.eval_closing.get(trial)
        if th is not None:
            th.join(timeout=60)
        f = SS.folder(sess) / trial / 'meta.json'
        with self.eval_io:
            meta = SS.read_json(f, None)
            if not isinstance(meta, dict):
                self.log(f'[eval] {trial} 没有 meta.json：标记只记在 eval_state.json / eval_log.csv')
                return
            meta['eval'] = block
            SS.write_json(f, meta)

    def eval_set(self, on=None, task=None):
        """Switch the evaluation mode on / off and choose its task; on: p2's cL bundle of the task is loaded and,
        with a draw open, its model chosen."""
        if self.role != 'control':
            raise RuntimeError('只有控制页有评估模式')
        self._idle_guard()
        if not self.session:
            if not (self.eval_on if on is None else on):
                with self.lock:
                    self.eval_task = task if task in EM.TASKS else self.eval_task
                return
            self.log(f'[eval] 没有打开的会话：用今天的 {SS.new_name(EM.SOURCE)}')   # O12: no collect page needed
            self.session_today(EM.SOURCE)                             # its eval_state.json restored (O10)
        with self.lock:
            on = self.eval_on if on is None else bool(on)
            task = task or self.eval_task
            ev = self.eval
        if task not in EM.TASKS:
            raise RuntimeError(f'未知任务 {task}')
        if not on:
            with self.lock:
                self.eval_on, self.eval_task = False, task
            self.log('[eval] 评估模式关闭')
            self._eval_save()
            return
        if ev is None:
            ev = self._eval_load()
        od = ev.open()
        if od is not None and od['task'] != task:
            raise RuntimeError(f"先标记当前抽到的 trial（{EM.LABEL[od['task']]} 抽取 #{od['n']}，可标「不算」）再换任务")
        if self.bundle_name != EM.bundle_name(task) or (self.model_meta or {}).get('kind') != 'paper':
            self.load_model('paper', EM.SOURCE, task, EM.A_HAND, by_eval=True)
        with self.lock:
            was = self.eval_on
            self.eval, self.eval_on, self.eval_task = ev, True, task
            if od is not None:
                self.p['method'], self.method_auto = od['model'], False
        self.log(f"[eval] 评估模式{'' if was else '打开'}：{EM.LABEL[task]}（{EM.bundle_name(task)}，种子 {ev.seed}）")
        self._eval_save()

    def eval_next(self):
        """Draw the model of the next pressurised trial of the current task."""
        with self.lock:
            if not self.eval_on:
                raise RuntimeError('评估模式未打开')
            if self.mode in ACTIVE:
                raise RuntimeError('先结束当前 trial / 测试')
            if self.bundle_name != EM.bundle_name(self.eval_task):
                raise RuntimeError(f'载入的模型不是 {EM.bundle_name(self.eval_task)}')
            d = self.eval.draw(self.eval_task)
            self.p['method'], self.method_auto = d['model'], False
            b = self.bundle
        self.log(f"[eval] {EM.LABEL[d['task']]} 抽取 #{d['n']}：{d['model']}")
        self._eval_save()
        threading.Thread(target=self._warm_policy, args=(b, d['model']), daemon=True).start()
        return d

    def eval_mark(self, mark):
        """Mark the open draw success / failure / void; without one, change the last mark."""
        with self.lock:
            if not self.eval_on:
                raise RuntimeError('评估模式未打开')
            if self.mode in ACTIVE:
                raise RuntimeError('trial 结束后再标记')
            changed = self.eval.open() is None
            d = self.eval.mark(mark)
            sess, block, trial = self.session, self.eval.meta_block(d), d['trial']
        self.log(f"[eval] {EM.LABEL[d['task']]} 抽取 #{d['n']}（{d['model']}）{'改为' if changed else '标记'}"
                 f"{EM.MARK_LABEL[mark]}")
        if trial:
            self._eval_meta(sess, block, trial)
        self._eval_save(sync=True)
        return d

    def _eval_problems(self):
        """Why a pressurised trial cannot start in the evaluation mode."""
        d = self.eval.open() if self.eval is not None else None
        if d is None:
            return ['评估模式：先按「下一个」抽取模型']
        if d['state'] != 'drawn':
            return ['评估模式：先标记上一个 trial（成功 / 失败 / 不算）']
        probs = []
        if self.bundle_name != EM.bundle_name(d['task']):
            probs.append(f"评估模式：载入的模型不是 {EM.bundle_name(d['task'])}")
        if self.p['method'] != d['model']:
            probs.append(f"评估模式：方法不是抽到的 {d['model']}")
        return probs

    # ------------------------------------------------------------------ trial

    def check_start(self, need_output):
        p, problems = self.p, []
        if self.mode != 'idle':
            problems.append('当前不是空闲状态' + ('（急停未解除）' if self.mode == 'estop' else ''))
        if not self.session:
            problems.append('先打开会话')
        if not self.cam.running:
            problems.append('摄像头未开启' + (f'：{self.cam.error}' if self.cam.error else ''))
        if self.role == 'collect':
            if p['collect_mode'] == 'patch':
                if not self.wrist.colours:
                    problems.append('选了"带色块"：先取色（或改选"裸手"）')
                elif self.wrist.frozen is not None:
                    problems.append('颜色取色未完成（按"完成取色"）')
            return problems
        if need_output:
            problems += self._station_problems()
        if p['lock_c_hand'] and p['a_wrist'] != 'colour':
            problems.append('锁定对侧手时，a 手腕来源须为腕部色块')
        if p['a_wrist'] == 'colour':
            if not self.wrist.colours:
                problems.append('a 手腕部来源为颜色标记，但还没有颜色')
            elif self.wrist.frozen is not None:
                problems.append('颜色取色未完成（按"完成取色"）')
        info = self.model_info()
        if info is None:
            problems.append('未加载模型')
        else:
            if p['method'] not in info['methods']:
                problems.append(f'模型没有 {p["method"]}')
            lo, hi = self.y_range()
            if lo is None or hi is None or hi <= lo:
                problems.append('y 范围无效')
            if info['a_input'] == 'colour' and p['a_wrist'] != 'colour':
                problems.append('这个模型的 a 手腕来自颜色标记：a 手腕来源要选颜色标记')
        if self.eval_on and need_output:
            problems += self._eval_problems()
        return problems                                               # no offset calibration (D32)

    def _station_problems(self):
        """Why the outlet cannot be driven (a pressurised trial or a glove test)."""
        p, problems = self.p, []
        if self.reg is None or not self.reg.alive:
            problems.append('未连接气压站（可选"模拟"）')
        elif self.reg.standalone:
            problems.append('气压站处于 STANDALONE 模式，串口命令（含急停）无效')
        elif self.reg.poll_adc and time.time() - self.reg.last_rx > 2.0:
            problems.append('气压站 2 s 无应答（STANDALONE 模式下串口被忽略，或连接异常）')
        if not 0 < float(p['p_max']) <= C.HARD_MAX_KPA:
            problems.append(f'最大气压需在 0–{C.HARD_MAX_KPA:.0f} kPa')
        if p['p_min'] >= p['p_max']:
            problems.append('最小气压需低于最大气压')
        return problems

    def start(self):
        p = self.p
        if self.role == 'collect':
            p['method'] = 'Record only'
            if not self.cam.running and self.session:                # closed (released, failed): try it once more
                self.camera_start(only_if_closed=True)
        need_output = self.role == 'control' and not p['dry_run']
        with self.lock:
            problems = self.check_start(need_output)
            bundle = self.bundle
        if problems:
            raise RuntimeError('；'.join(problems))
        policy = None
        if self.role == 'control':
            from glove_console.online import Policy
            policy = Policy(bundle, p['method'], lstm_models=self.lstm_models(bundle))   # outside the lock
        with self.lock:
            problems = self.check_start(need_output)
            if problems or self.bundle is not bundle:
                raise RuntimeError('；'.join(problems) or '模型在开始前被更换')
            folder = SS.folder(self.session)
            n = SS.next_number(folder)
            if self.role == 'collect':
                label = f"{n:03d}_{p['task']}_a{p['a_hand']}_collect"
            else:
                label = f"{n:03d}_{p['task']}_a{p['a_hand']}_{p['method']}" + ('_dry' if p['dry_run'] else '')
            ev = self.eval.open() if self.eval_on and need_output else None   # the draw this trial runs (O9)
            rec = None
            if p['record'] or self.role == 'collect' or ev:           # collection and evaluation: always recorded
                meta = self._meta('trial', n)
                if ev:
                    meta['eval'] = self.eval.meta_block(ev)           # mark written when marked (O10)
                rec = R.TrialRecorder(folder / label, meta, self.cam.wh if p['record_video'] else None)
            self.gen += 1
            self.policy = policy
            cd = float(p['countdown'])
            self.trial = {'n': n, 'method': p['method'], 'output': need_output, 'rec': rec, 'frames': 0, 'enq': 0,
                          'eval': ev and ev['i'],
                          'colour': self.role == 'control' and p['a_wrist'] == 'colour',
                          't_go': time.time() + cd, 't_go_perf': time.perf_counter() + cd, 't0': None,
                          'folder': str(folder), 'label': label}
            self.live.update(y=None, u=None, post=None, progress=None, waiting=True, lost=False)
            self.mode = 'countdown'
            self.heartbeat = time.time()
            t_go = self.trial['t_go_perf']
        self._detect_on(t_go)                                         # MediaPipe from the go on, fresh (D29)
        self.log(f"[trial] #{n} {p['task']} a={p['a_hand']} "
                 + (('采集（带色块）' if p['collect_mode'] == 'patch' else '采集（裸手）') if self.role == 'collect' else p['method'])
                 + ('，a 手腕 = 颜色标记' if self.role == 'control' and p['a_wrist'] == 'colour' else '')
                 + ('（试运行，不加压）' if self.role == 'control' and p['dry_run'] else '')
                 + (f"，评估 {EM.LABEL[ev['task']]} 抽取 #{ev['n']}" if ev else '')
                 + (f"，最大 {p['p_max']:.0f} kPa" if need_output else ''))

    def _meta(self, kind, n):
        p, info = self.p, self.model_info()
        reg = self.reg
        mm = self.model_meta or {}
        return {'kind': kind, 'role': self.role if kind == 'trial' else None, 'n': n, 'session': self.session,
                'slots': SS.SLOTS,
                'subject': p['subject'], 'task': p['task'], 'a_hand': p['a_hand'],
                'c_hand': 'L' if p['a_hand'] == 'R' else 'R', 'method': p['method'] if kind == 'trial' else None,
                'lock_c_hand': self.role == 'control' and p['lock_c_hand'],
                'patch_worn': (p['collect_mode'] == 'patch') if self.role == 'collect' else bool(self.wrist.colours),
                'dry_run': bool(p['dry_run']) if self.role == 'control' else False,
                'model': info and {**{k: info[k] for k in ('name', 'kind', 'source', 'unit', 'k', 'n_trials', 'wh',
                                                           'fitted', 'a_input')}, 'file': mm.get('file')},
                'y_range': list(self.y_range()), 'mapping': {k: p[k] for k in ('p_max', 'p_min', 'invert', 'rate',
                                                                               'smooth_tau', 'lost_ms', 'lost_action')},
                'station': reg and {'port': reg.port, 'sim': reg.sim, 'outlet': C.OUTLET},
                'camera': {'source': str(self.cam.source), 'wh': list(self.cam.wh) if self.cam.wh else None,
                           'detectors': self.cam.detectors, 'backend': self.cam.backend},
                'wh': list(self.cam.wh) if self.cam.wh else None, 'fps': C.FPS,
                'a_wrist': {'source': p['a_wrist'] if self.role == 'control' else 'hand',
                            'offset': [p['wrist_dx'], p['wrist_dy']], 'offset_src': self.offset_src,
                            'offset_px': [p['wrist_dx'] * self.cam.wh[0], p['wrist_dy'] * self.cam.wh[1]] if self.cam.wh else None,
                            **(self.wrist.config() if self.wrist.colours and self._colours_on() else {})},
                'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'notes': p['notes'],
                'use_for_training': kind == 'trial' and self.role == 'collect'}

    def stop(self, reason='结束'):
        with self.lock:
            if self.mode == 'countdown':
                self._finish_locked('取消（倒计时中）')
                self.mode = 'idle'
            elif self.mode in ('trial', 'test'):
                if self.mode == 'trial':
                    self.cam.detect_off()                             # frames after the stop are not in the trial
                self.mode = 'ending'
                self.end_reason, self.ending_since = reason, time.time()

    def mark(self, label):
        with self.lock:
            tr = self.trial if self.mode == 'trial' else None
            if tr and tr['rec'] is not None:
                tr['rec'].mark(time.time() - tr['t0'], label or 'mark')
        self.log(f'[mark] {label or "mark"}')

    def _finish_locked(self, reason):
        """Close the recorder of the current trial / test (files written in a thread)."""
        item = self.trial or self.test
        if self.trial is not None:
            self.cam.detect_off()
            ev = self.eval.open() if self.eval is not None and self.trial.get('eval') else None
            if ev is not None and ev['i'] == self.trial['eval'] and ev['state'] == 'drawn' and self.trial['t0'] is not None:
                self.eval.ran(self.trial['label'])                    # a trial cancelled in the countdown did not run
                self.log(f"[eval] {EM.LABEL[ev['task']]} 抽取 #{ev['n']}（{ev['model']}）结束：请标记 成功 / 失败 / 不算")
                self._eval_save()                                     # in a thread: this is the output thread
        if self.test is not None and self.test.get('reg') is not None:   # glove test over: ADC back to 20 Hz (O13)
            self.test['reg'].adc_sink, self.test['reg'].adc_hz = None, C.ADC_HZ
        self.trial, self.test, self.policy = None, None, None
        self.gen += 1
        if item is None or item.get('rec') is None:
            return
        rec = item['rec']

        def close():
            s = rec.close(reason)
            probs = rec.meta.get('problems') or []
            self.log(f'[record] {rec.folder.name}: {reason}; {s}' + (f'；不用于训练：{"；".join(probs)}' if probs else ''))
            with self.lock:
                self.last_summary = {'folder': str(rec.folder), 'name': rec.folder.name, 'reason': reason,
                                     'problems': probs, **s}
        th = threading.Thread(target=close, daemon=True)
        if item.get('eval'):                                          # the mark waits for this meta.json (O10)
            self.eval_closing = {k: t for k, t in self.eval_closing.items() if t.is_alive()}
            self.eval_closing[rec.folder.name] = th
        th.start()

    # ------------------------------------------------------------------ test

    def _test_problems(self):
        probs = ['当前不是空闲状态' + ('（急停未解除）' if self.mode == 'estop' else '')] if self.mode != 'idle' else []
        probs += self._station_problems()
        if self.reg is not None and self.reg.alive and not self.reg.poll_adc:
            probs.append('手套测试要读实测气压：勾选「读取实测气压（ADC 通道 28）」')
        return probs

    def test_start(self):
        """Glove test (O13, CO13-1): a waveform from test_lo to test_hi kPa through the output stage (its rate limit and
        safety unchanged), no camera or model. Always recorded, into NNN_glovetest_<kind>/ of the open session
        (today's <date>_p2 when none is open, O12); the ADC is polled at test_adc_hz meanwhile, every reply into
        adc.csv, and back at config.ADC_HZ when the test ends."""
        if self.role != 'control':
            raise RuntimeError('采集页没有气压测试')
        from glove_console.regulator import ADC_TIMEOUT_S
        with self.lock:
            probs = self._test_problems()
        if probs:
            raise RuntimeError('；'.join(probs))
        test_plan(self.p)                                             # a bad setting: refused before a session is made
        if not self.session:
            self.log(f'[test] 没有打开的会话：用今天的 {SS.new_name(EM.SOURCE)}')
            self.session_today(EM.SOURCE)
        with self.lock:
            probs = self._test_problems()
            if probs:
                raise RuntimeError('；'.join(probs))
            p, reg = self.p, self.reg
            segs = test_plan(p)
            kind, lo, hi = p['test_kind'], float(p['test_lo']), float(p['test_hi'])
            slopes = [(s['period_s'], max_slope(kind, lo, hi, s['period_s'])) for s in segs]
            over = [(per, m) for per, m in slopes if m is not None and m > float(p['rate'])]
            folder = SS.folder(self.session)
            n = SS.next_number(folder)
            meta = self._meta('test', n)
            meta['glovetest'] = {
                'kind': kind, 'lo_kpa': None if kind == 'manual' else lo, 'hi_kpa': hi,
                'periods_s': [s['period_s'] for s in segs], 'cycles': int(p['test_cycles']) if segs else None,
                'pause_s': C.TEST_PAUSE_S if len(segs) > 1 else None, 'segments': segs,
                'duration_s': segs[-1]['t1'] if segs else None, 'outlet': C.OUTLET,
                'p_max': min(float(p['p_max']), C.HARD_MAX_KPA), 'rate_kpa_s': float(p['rate']),
                'smooth_tau': float(p['smooth_tau']),
                'max_slope_kpa_s': [m for _, m in slopes] if segs and kind in ('sine', 'triangle') else None,
                'rate_limited_periods_s': [per for per, _ in over] if kind in ('sine', 'triangle') else None,
                'adc': {'hz_set': float(p['test_adc_hz']), 'hz_normal': C.ADC_HZ, 'one_request_at_a_time': True,
                        'timeout_s': ADC_TIMEOUT_S, 'channel': C.OUTLET, 'station_sim': bool(reg.sim)}}
            rec = R.TrialRecorder(folder / f'{n:03d}_glovetest_{kind}', meta)
            now = time.time()
            self.test = {'kind': kind, 't0': now, 'rec': rec, 'lo': lo, 'hi': hi, 'segments': segs, 'reg': reg,
                         'end': segs[-1]['t1'] if segs else None, 'adc_n': 0, 'adc_first': None, 'adc_last': None}
            reg.adc_hz, reg.adc_sink = float(p['test_adc_hz']), self._adc_sample
            self.mode = 'test'
            self.heartbeat = now
        self.log(f"[test] {TEST_LABEL[kind]} → {rec.folder.name}："
                 + (f'{hi:g} kPa（手动，拖动「最高」即时生效）' if kind == 'manual' else
                    f"{lo:g}–{hi:g} kPa，周期 {'、'.join(f'{s:g}' for s in meta['glovetest']['periods_s'])} s × "
                    f"{p['test_cycles']}，共 {segs[-1]['t1']:g} s")
                 + f"；ADC {p['test_adc_hz']:g} Hz")
        if over:
            self.log('[test] 注意：' + '、'.join(f'周期 {per:g} s 最大斜率 {m:.0f} kPa/s' for per, m in over)
                     + f" 超过速率限制 {float(p['rate']):g} kPa/s：这些段记录的是限速后的指令")

    def _adc_sample(self, now, seq, kpa):
        """Every ADC reply during a glove test -> adc.csv (called on the station's reader thread)."""
        T = self.test
        if T is None or T.get('rec') is None:
            return
        T['adc_n'] += 1
        T['adc_first'] = T['adc_first'] or now
        T['adc_last'] = now
        T['rec'].adc({'t': round(now - T['t0'], 4), 'seq': seq, 'p_meas': None if kpa is None else round(kpa, 3)})

    def _test_view(self, now):
        """The running glove test for the page: elapsed, total, current segment, ADC replies and their rate."""
        T = self.test
        el = now - T['t0']
        seg = next((i for i, s in enumerate(T['segments']) if el < s['t1']), None)
        n, a, b = T.get('adc_n', 0), T.get('adc_first'), T.get('adc_last')
        return {'kind': T['kind'], 'label': TEST_LABEL.get(T['kind'], T['kind']), 'elapsed': el,
                'duration': T.get('end'),
                'seg': seg, 'n_seg': len(T['segments']),
                'period': T['segments'][seg]['period_s'] if seg is not None else None,
                'vent': seg is not None and el < T['segments'][seg]['t0'],
                'folder': T['rec'].folder.name if T.get('rec') is not None else None,
                'adc_n': n, 'adc_hz': (n - 1) / (b - a) if n > 1 and b > a else None,
                'adc_set': T['reg'].adc_hz if T.get('reg') is not None else None}

    def test_target(self, t):
        """(u, target kPa) of the running glove test at time t: u in [0, 1] from test_lo to test_hi (None while vented
        between two periods, target 0 kPa); None when the test is over."""
        T, p = self.test, self.p
        if T['kind'] == 'manual':                                     # the page's level, live
            return 1.0, min(float(p['test_hi']), float(p['p_max']), C.HARD_MAX_KPA)
        el = max(t - T['t0'], 0.0)                                    # a tick timed just before the start: its start
        for s in T['segments']:
            if el < s['t0']:
                return None, 0.0
            if el < s['t1']:
                u = test_wave(T['kind'], ((el - s['t0']) % s['period_s']) / s['period_s'])
                return u, T['lo'] + u * (T['hi'] - T['lo'])
        return None

    # ------------------------------------------------------------------ estop

    def estop(self, reason='按钮'):
        reg = self.reg
        sent = reg.estop() if reg is not None else False              # first, outside the lock
        with self.lock:
            self._estop_locked(reason, sent)

    def _estop_locked(self, reason, sent=None):
        if sent is None and self.reg is not None:
            sent = self.reg.estop()
        if self.mode in ('trial', 'test', 'countdown', 'ending'):
            self._finish_locked(f'急停：{reason}')
        self.mode, self.estop_reason = 'estop', reason
        self.out_on, self.p_out, self.p_smooth, self.last_mv = False, 0.0, 0.0, None
        self.log(f'[E-STOP] {reason}' + ('' if sent else '（未连接气压站，未发送 s）'))

    def reset_estop(self):
        with self.lock:
            if self.mode == 'estop':
                self.mode, self.estop_reason = 'idle', ''
        self.log('[E-STOP] 已解除')

    # ------------------------------------------------------------------ params

    def set_params(self, d):
        with self.lock:
            busy = self.mode in ACTIVE
            for k, v in d.items():
                if k not in DEFAULTS:
                    raise RuntimeError(f'未知参数 {k}')
                if busy and k not in LIVE_KEYS:
                    raise RuntimeError(f'trial / 测试进行中不能改 {k}')
                if k == 'method':
                    if self.eval_on and v != self.p['method']:
                        raise RuntimeError('评估模式下模型由抽取决定（先关闭评估模式）')
                    self.method_auto = False
                if k in ('p_max', 'p_min', 'test_lo', 'test_hi'):
                    v = float(np.clip(float(v), 0.0, C.HARD_MAX_KPA))
                elif k == 'test_kind' and v not in TEST_KINDS:
                    raise RuntimeError(f'test_kind 只能是 {" / ".join(TEST_KINDS)}，不是 {v}')
                elif k == 'test_adc_hz':
                    v = float(np.clip(float(v), 1.0, C.ADC_TEST_MAX_HZ))
                elif k == 'test_periods':
                    parse_periods(v)                                  # refused here when it does not parse
                    v = str(v or '').strip()
                elif k in ('y_lo', 'y_hi'):
                    v = None if v in (None, '') else float(v)
                elif k == 'a_wrist' and v not in ('hand', 'colour'):
                    raise RuntimeError(f'a_wrist 只能是 hand / colour，不是 {v}')
                elif k == 'collect_mode' and v not in ('bare', 'patch'):
                    raise RuntimeError(f'collect_mode 只能是 bare / patch，不是 {v}')
                elif k in ('task', 'a_hand') and self.role == 'control' and self.bundle is not None:
                    raise RuntimeError('任务和 a 手由加载的模型决定')
                elif isinstance(DEFAULTS[k], bool):
                    v = bool(v)
                elif isinstance(DEFAULTS[k], float):
                    v = float(v)
                elif isinstance(DEFAULTS[k], int):
                    v = int(v)
                self.p[k] = v
            if 'collect_mode' in d:
                self.wrist_hist.clear()

    # ------------------------------------------------------------------ policy thread

    def _policy_loop(self):
        while True:
            gen, f = self.frames_q.get()
            with self.lock:
                tr, pol = self.trial, self.policy
                if gen != self.gen or tr is None or self.mode not in ('countdown', 'trial', 'ending'):
                    continue
            predict = self.frames_q.empty()                           # a newer frame waiting: state only (D29)
            t0 = time.perf_counter()
            try:
                out = pol.step(f['pol_raw'], predict) if pol is not None else None
            except Exception as e:
                self.log(f'[policy] error: {e!r}')
                self.estop('策略计算错误')
                continue
            ms = 1000 * (time.perf_counter() - t0)
            lat = 1000 * (time.perf_counter() - f['t'])
            det = f['raw'].reshape(2, -1).any(1)
            skipped = pol is not None and not predict and pol.n > 0    # caught up later: keep the last command
            with self.lock:
                if gen != self.gen:
                    continue
                y = out['y'] if out else None
                post = out['post'] if out else None
                u = self.u_of(y)
                prog = None if post is None else float(post @ (np.arange(len(post)) / max(len(post) - 1, 1)))
                if not skipped:
                    self.live.update(y=y, u=u, post=None if post is None else post.tolist(), progress=prog)
                self.live.update(waiting=pol is not None and pol.n == 0, compute_ms=ms, latency_ms=lat)
                tr['frames'] += 1
                if tr['rec'] is not None:
                    tr['rec'].frame({'frame': tr['frames'] - 1, 't': round(f['t'] - tr['t_go_perf'], 4),
                                     'lost': int(bool(f.get('lost'))),
                                     'det_L': int(det[0]), 'det_R': int(det[1]), 'y_hat': y, 'u_model': u,
                                     'predicted': int(out is not None),
                                     'progress': prog, 'post': None if post is None else ' '.join(f'{v:.4f}' for v in post),
                                     'compute_ms': round(ms, 2), 'latency_ms': round(lat, 1),
                                     'detect_ms': None if f.get('ms') is None or not f.get('detected', True)
                                     else round(f['ms'], 1), **f['wrist']},
                                    f['raw'], f['pol_raw'] if tr['colour'] else None, f['patch'])

    # ------------------------------------------------------------------ output stage

    def _output_loop(self):
        dt = 1.0 / C.OUTPUT_HZ
        nxt = time.perf_counter()
        while True:
            try:
                self._tick(time.time(), dt)
            except Exception as e:                                    # never leave the outlet driven on an error
                self.log(f'[output] error: {e!r}')
                self.estop('输出线程错误')
            nxt += dt
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.perf_counter() - nxt > 0.5:
                nxt = time.perf_counter()

    def _tick(self, now, dt):
        with self.lock:
            p, reg, mode = self.p, self.reg, self.mode
            if reg is not None and not reg.alive and mode in ACTIVE:
                self._estop_locked('串口连接丢失')
                mode = self.mode
            if reg is not None and self.out_on and now - reg.last_rx > 2.0:   # replies stop in STANDALONE
                self._estop_locked('气压站 2 s 无应答')
                mode = self.mode
            if mode in ('test', 'trial', 'countdown') and now - self.heartbeat > 2.0:
                self.log('[safety] 浏览器心跳中断 2 s')
                self.stop('浏览器断开')
                mode = self.mode
            target, u = None, None
            if mode == 'countdown' and now >= self.trial['t_go']:
                self.trial['t0'] = self.trial['t_go']                 # frames and output rows are timed from the go
                if self.trial['rec'] is not None:
                    self.trial['rec'].start(self.trial['t0'])
                self.mode = mode = 'trial'
                self.log(f"[trial] #{self.trial['n']} 开始")
            if mode == 'trial':
                if now - self.trial['t0'] > float(p['max_s']):
                    self.log(f"[trial] 达到最长时长 {p['max_s']:.0f} s")
                    self.stop('达到最长时长')
                    mode = self.mode
                else:
                    lost = now - self.last_seen > p['lost_ms'] / 1000.0
                    self.live['lost'] = lost
                    if self.trial['output']:
                        u = self.live['u'] if self.live['u'] is not None else 0.0
                        if lost and p['lost_action'] == 'zero':
                            u = 0.0
                        target = self.p_of(u)
            elif mode == 'test':
                v = self.test_target(now)
                if v is None:
                    self.stop('测试完成')
                    mode = self.mode
                else:
                    u, target = v
            if mode == 'ending':
                target = 0.0 if self.out_on else None
                tr = self.trial                                       # frames captured before the stop still queued
                drained = tr is None or tr['frames'] >= tr['enq'] or now - self.ending_since > 3.0
                if (target is None or self.p_out <= 0.5) and drained:
                    target = None
                    self._finish_locked(self.end_reason or '结束')
                    self.mode = mode = 'idle'
                    if reg is not None:
                        self.log('[output] 出气口已关闭')
            # output
            sent_mv = None
            if reg is None or mode == 'estop':
                self.p_out = self.p_smooth = 0.0
            elif target is None:
                if self.out_on:
                    reg.off()
                    self.out_on, self.last_mv = False, None
                self.p_out = self.p_smooth = 0.0
            else:
                tau = float(p['smooth_tau'])
                self.p_smooth = target if tau <= 0 else self.p_smooth + (target - self.p_smooth) * (1 - np.exp(-dt / tau))
                step = float(p['rate']) * dt
                self.p_out = float(np.clip(self.p_out + np.clip(self.p_smooth - self.p_out, -step, step), 0.0,
                                           min(float(p['p_max']), C.HARD_MAX_KPA)))
                mv = C.kpa_to_mv(self.p_out)
                if mv != self.last_mv or now - self.last_send > 0.5:
                    sent_mv = reg.set_kpa(self.p_out)
                    self.out_on, self.last_mv, self.last_send = True, sent_mv, now
            # over-pressure
            meas = None
            if reg is not None and reg.measured is not None and now - reg.measured_t < 0.5:
                meas = reg.measured
                limit = max(float(p['p_max']), self.p_out) + float(p['margin'])
                if self.out_on and meas > limit:
                    self.over_since = self.over_since or now
                    if now - self.over_since > 0.3:
                        self._estop_locked(f'实测气压 {meas:.0f} kPa 超过 {limit:.0f} kPa')
                        mode = self.mode
                else:
                    self.over_since = None
            self.sample_seq += 1
            row = {'seq': self.sample_seq, 't': now, 'y': self.live['y'] if mode == 'trial' else None,
                   'u': u, 'p_target': target, 'p_cmd': self.p_out if self.out_on else None, 'p_meas': meas}
            self.samples.append(row)
            item = (self.trial or self.test) if mode in ('trial', 'test', 'ending') else None
            if item is not None and item.get('rec') is not None:
                t0 = item.get('t0') or now
                item['rec'].output({'t': round(now - t0, 4), 'mode': mode, 'u': u, 'p_target': target,
                                    'p_cmd': row['p_cmd'], 'mv': self.last_mv if self.out_on else None, 'p_meas': meas})

    # ------------------------------------------------------------------ snapshot

    def snapshot(self, sample_after=0, log_after=0):
        with self.lock:
            reg, now = self.reg, time.time()
            det = np.array(self.det_hist) if self.det_hist else np.zeros((0, 2), bool)
            tr = self.trial
            st = {
                'role': self.role, 'mode': self.mode, 'estop_reason': self.estop_reason, 'params': dict(self.p),
                'min_trials': C.MIN_TRIALS,
                'hard_max': C.HARD_MAX_KPA, 'outlet': C.OUTLET, 'session': self.session,
                'today': time.strftime('%Y%m%d'), 'eval_subject': EM.SOURCE,
                'station': None if reg is None else {
                    'port': reg.port, 'sim': reg.sim, 'alive': reg.alive, 'standalone': reg.standalone,
                    'measured': reg.measured, 'measured_age': now - reg.measured_t if reg.measured_t else None,
                    'rx_age': now - reg.last_rx if reg.last_rx else None, 'mv': reg.mv, 'adc': reg.poll_adc},
                'camera': {'running': self.cam.running, 'source': str(self.cam.source), 'wh': self.cam.wh,
                           'fps': round(self.cam.fps, 1), 'backlog': self.cam.backlog, 'dropped': self.cam.dropped,
                           'detectors': self.cam.detectors, 'backend': self.cam.backend,
                           'detecting': self.cam.detecting,
                           'error': None if self.cam.running or self.cam_opening else self.cam.error,
                           'selected': str(self.p['camera']), 'opening': self.cam_opening, 'note': self.cam_note,
                           'cameras': self.cameras, 'probing': self.probing,
                           'det': det.mean(0).round(2).tolist() if len(det) else [0, 0]},
                'model': self.model_info(), 'y_range': list(self.y_range()), 'wrist': self.wrist_info(),
                'eval': {'on': self.eval_on, 'task': self.eval_task, 'labels': EM.LABEL,
                         **(self.eval.view() if self.eval is not None else {})},
                'trial': None if tr is None else {
                    'n': tr['n'], 'method': tr['method'], 'output': tr['output'], 'frames': tr['frames'],
                    'elapsed': now - tr['t0'] if tr['t0'] else None,
                    'countdown': max(0.0, tr['t_go'] - now) if tr['t0'] is None else None,
                    'recording': tr['rec'] is not None, 'folder': tr['label']},
                'test': None if self.test is None else self._test_view(now),
                'live': dict(self.live, p_cmd=self.p_out if self.out_on else None,
                             queue=self.frames_q.qsize()),
                'last_summary': self.last_summary,
                'samples': [s for s in self.samples if s['seq'] > sample_after][-200:],
                'logs': [x for x in self.logs if x[0] > log_after],
            }
        return st

    def shutdown(self):
        self.closing = True
        with self.lock:
            if self.mode in ACTIVE:
                self._estop_locked('页面关闭')
        self.cam.stop()
        self.disconnect()
