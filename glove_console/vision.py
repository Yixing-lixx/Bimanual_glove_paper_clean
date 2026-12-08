"""Live hand landmarks in the S1 layout, from a camera or a video file (decisions CO1-1, CT2-1b).

Same extraction as the training data (bgclean.landmarks, S1): the frame is mirrored horizontally (camera opposite
the participant), MediaPipe Hand Landmarker in VIDEO mode (2 hands, detection and tracking confidence 0.5,
timestamp = frame x 1000 / fps, frame counted from the start of the detection run), one detection call per frame
(landmarks.detect_frame); the optional band of the experimenter's side; and the anatomical assignment of S1
(landmarks.Assigner, CT2-1b: slot 0 = left hand, slot 1 = right hand, by image position when two hands are seen,
by continuity when one is), which only looks back and runs here one frame at a time with a new Assigner per
detection run.

The experimenter's band (task O2; off by default): band_x_min = x in the ORIGINAL camera image (before the
mirroring; the left edge of the pages' mirrored preview), as S1 does it for the participants with a band
(landmarks.MASK_X_MIN and EXCLUDE_X_MIN, both 0.90; CT3-1, CT3-2b): the columns x >= band_x_min of each frame are
blacked out before detection (landmarks.mask_column), and detections whose centroid lies beyond it are dropped
(landmarks.exclude_frame). It is fixed per detection run (detect_from(t, band_x_min); run_file: the constructor's).
S1's per-trial fixes (CT3-3: EXCLUDE_BOXES, MASK_FIRST_FRAME) are offline only.

A frame is handed on, in order, as
{'idx', 't' (capture time), 'raw' (2, 21, 3), 'detections' (the kept detections, MediaPipe order), 'bgr' (as
captured), 'lost', 'detected', 'ms' (capture -> landmarks)}.
A camera frame the detectors could not take ('lost') is passed on with no hands, so the frame count stays tied
to time and the causal fill holds the last detection, as for any undetected frame.

Opening (open_capture): HandTracker.start returns only once the first frame is in, and raises with the reason
otherwise (wrong index, camera held by another program), so the pages can show it; a camera index is tried with
Media Foundation, DirectShow (asking for MJPG), then OpenCV's default. A detector error or a camera that stops
giving frames ends the stream with HandTracker.error set. probe_cameras lists the indices that give a frame.
The pages flag a camera below MIN_FPS: every time quantity of the pipeline is in frames at 30 fps.

One detector needs 35–55 ms per frame on the lab PC (CPU only; this MediaPipe build has no GPU), which cannot
keep up with 30 fps. With `detectors` = n, frame i goes to detector i mod n (each a VIDEO-mode tracker over every
n-th frame, in its own thread) and the results are put back in frame order. n = 1 reproduces the S1 landmarks
(glove_console/check_online.py vision, O3); n = 2 differs from them (each detector tracks across 2 frames
instead of 1; its effect on R2 is measured by check_online.py realtime, O3).
"""

import queue
import threading
import time

import cv2
import numpy as np

from bgclean import landmarks as LM
from glove_console import config as C

COLORS = {'c': (230, 160, 40), 'a': (40, 140, 255)}                   # BGR: c hand blue, a hand orange
HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
_MODEL_OK = []


def detector_model():
    """data/hand_landmarker.task, sha256 checked once (the S1 model)."""
    if not _MODEL_OK:
        LM.check_model(C.DETECTOR_MODEL)
        _MODEL_OK.append(True)
    return C.DETECTOR_MODEL


BACKENDS = (('MSMF', cv2.CAP_MSMF), ('DSHOW', cv2.CAP_DSHOW), ('ANY', cv2.CAP_ANY))
OPEN_TIMEOUT = 20.0                                                   # s, until the first frame (MSMF: 1.4–10 s)
MIN_FPS = 25.0                                                        # below: the pipeline's 30 fps timing is wrong
BLACK_MAX = 3                                                         # a frame whose brightest pixel is below: black
BLACK_WAIT = 1.5                                                      # s of reading for a non-black first frame
DETECT_QUEUE = 5            # frames waiting per detector (camera): when the detectors fall behind, frames are dropped
                            # after ~1/3 s of backlog (2 detectors) instead of the latency growing to ~1.7 s (D30)


class CameraBusy(RuntimeError):
    """The camera gives only black frames: another program (or the other console page) holds it."""


def _black(bgr):
    return int(bgr.max()) < BLACK_MAX


def open_capture(source, wh=None, again=True):
    """(capture, first frame, backend name) or RuntimeError with the reason (CameraBusy: black frames only).

    A camera index is tried with Media Foundation, then DirectShow, then OpenCV's default: a backend counts only
    once a first frame is read that is not black. Media Foundation first: the lab PC's camera gives 1280×720 at
    30 fps through it but only 10 fps through DirectShow (uncompressed YUY2; it ignores the MJPG request), and every
    time constant of the pipeline assumes 30 fps (2026-11-21). Under DirectShow MJPG is still asked for, which helps
    other USB cameras. A camera held by another process: Media Foundation refuses it and DirectShow opens it but
    gives all-black frames at ~1 fps (lab PC, 2026-11-26), hence the black check. A later backend that works after
    an earlier one failed is released and the order tried once more (again): the camera may have been freed while it
    was being opened (the other page releasing it), and DirectShow would then give it at 10 fps."""
    if not isinstance(source, int):
        cap = cv2.VideoCapture(str(source))
        ok, bgr = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            cap.release()
            raise RuntimeError(f'打不开视频文件 {source}')
        return cap, bgr, 'file'
    tried, black = [], False
    for name, be in BACKENDS:
        if name == 'MSMF' and wh:                                     # size at open: one reconfiguration, not two
            cap = cv2.VideoCapture(source, be, [cv2.CAP_PROP_FRAME_WIDTH, int(wh[0]), cv2.CAP_PROP_FRAME_HEIGHT, int(wh[1])])
        else:
            cap = cv2.VideoCapture(source, be)
        if not cap.isOpened():
            cap.release()
            tried.append(f'{name} 打不开')
            continue
        if name == 'DSHOW':
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        if wh and name != 'MSMF':
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, wh[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, wh[1])
            cap.set(cv2.CAP_PROP_FPS, C.FPS)
        ok, bgr = False, None
        for _ in range(5):                                            # some cameras drop the first reads
            ok, bgr = cap.read()
            if ok and bgr is not None:
                break
        if ok and bgr is not None and _black(bgr):                    # warming up, or held by another program
            t0 = time.perf_counter()
            while _black(bgr) and time.perf_counter() - t0 < BLACK_WAIT:
                ok2, nxt = cap.read()
                if ok2 and nxt is not None:
                    bgr = nxt
            if _black(bgr):
                cap.release()
                black = True
                tried.append(f'{name} 只有黑屏')
                continue
        if ok and bgr is not None:
            if again and tried:                                       # an earlier backend failed: once more in order
                cap.release()
                time.sleep(0.3)
                return open_capture(source, wh, again=False)
            return cap, bgr, name
        cap.release()
        tried.append(f'{name} 读不到画面')
    if black:
        raise CameraBusy(f'摄像头 {source} 被占用（只读到黑屏）：另一个控制台页面（采集 / 控制）或其他程序（Teams、Zoom、'
                         f'Windows 相机）正在用它。关掉那个页面的浏览器标签或那个程序，本页会自动接过来。')
    raise RuntimeError(f'摄像头 {source} 无法使用（{"；".join(tried)}）。可能原因：编号不对（在"摄像头"里换一个，'
                       f'或选"重新查找"），或摄像头正被其他程序占用（Teams、Zoom、Windows 相机、另一个控制台页面）。')


def probe_cameras(n=4, skip=()):
    """Camera indices 0..n-1 that exist: [{'index', 'wh', 'backend', 'busy'}] (busy: black frames only, held by
    another program); indices in skip (open on this page) are listed without opening them."""
    out = []
    for i in range(n):
        if i in skip:
            out.append({'index': i, 'wh': None, 'backend': None, 'busy': False})
            continue
        try:
            cap, bgr, name = open_capture(i)
        except CameraBusy:
            out.append({'index': i, 'wh': None, 'backend': None, 'busy': True})
            continue
        except RuntimeError:
            continue
        out.append({'index': i, 'wh': [bgr.shape[1], bgr.shape[0]], 'backend': name, 'busy': False})
        cap.release()
    return out


class HandTracker:
    """detect=True: every frame goes to MediaPipe (run_file, check_online.py). detect=False (the console pages):
    frames are only passed on (no hands) until detect_from(t), which starts a detection run: fresh detectors are
    created at once (so they are ready by t), and the frames captured from t on go to them with timestamps and the
    handedness continuity restarting at 0, as when a training video was extracted from its first frame.
    detect_off() ends the run for frames captured after it (frames already with the detectors are finished)."""

    emulate_camera = None       # (W, H): a video file played as a camera (O6): resized to W x H, paced in real time,
                                # frames dropped when the detectors fall behind (DETECT_QUEUE), as from a camera

    def __init__(self, log=print, detect=True, band_x_min=None):
        self.log = log
        self.band_x_min = band_x_min                                  # run_file's band (original-image x), None = off
        self.det_band = band_x_min                                    # the band of the current detection run
        self.stop_evt = threading.Event()
        self.thread = None
        self.source, self.wh, self.fps, self.backlog, self.dropped, self.detectors = None, None, 0.0, 0, 0, 0
        self.backend, self.error = None, None                         # error: why the camera stopped, for the page
        self.always = detect
        self.det_lock = threading.Lock()
        self.det_run, self.det_t0, self.det_first = 0, None, None      # run number, its start (perf_counter), 1st idx
        self._inq = []

    @property
    def running(self):
        """Opened and giving frames (not while it is still being opened)."""
        return self.thread is not None and self.thread.is_alive() and self.live

    live = False

    @property
    def detecting(self):
        """A detection run is on (its frames may start a little later, at its t)."""
        return self.det_t0 is not None

    def detect_from(self, t_perf, band_x_min=None):
        """Start a detection run for the frames captured at or after t_perf (time.perf_counter()), with the
        experimenter's band band_x_min (original-image x; None = off) for all of its frames."""
        with self.det_lock:
            self.det_run += 1
            self.det_t0, self.det_first, run = t_perf, None, self.det_run
            self.det_band = None if band_x_min is None else float(band_x_min)
        for q in self._inq:                                           # create the detectors now, not at t
            try:
                q.put_nowait(('new', run))
            except queue.Full:
                pass

    def detect_off(self):
        with self.det_lock:
            self.det_t0 = None

    def start(self, source, on_frame, wh=(1280, 720), detectors=2):
        """source: camera index (int) or video path (played at its own frame rate). Opens it in a background thread
        and returns once the first frame is in; raises RuntimeError with the reason otherwise."""
        self.stop()
        self.stop_evt.clear()
        self.error = None
        opened = {'evt': threading.Event(), 'error': None}
        self.thread = threading.Thread(target=self._run, args=(source, on_frame, wh, True, detectors, opened),
                                       daemon=True)
        self.thread.start()
        if not opened['evt'].wait(OPEN_TIMEOUT):
            self.stop_evt.set()
            self.error = f'摄像头 {source} 在 {OPEN_TIMEOUT:.0f} s 内没有给出画面'
            raise RuntimeError(self.error)
        if opened['error']:
            self.thread.join(timeout=1)
            self.thread = None
            raise RuntimeError(opened['error'])

    def stop(self):
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        self.thread = None

    def run_file(self, path, on_frame, detectors=1):
        """Whole video, as fast as possible, in the calling thread (glove_console/check_online.py vision)."""
        self.stop_evt.clear()
        self._run(str(path), on_frame, None, False, detectors)

    def _fail(self, msg):
        self.error = msg
        self.log(f'[camera] {msg}')
        self.stop_evt.set()

    def _run(self, source, on_frame, wh, realtime, n, opened=None):
        is_cam = isinstance(source, int)
        try:
            cap, first, backend = open_capture(source, wh if is_cam else None)
        except RuntimeError as e:
            self.error = str(e)
            if opened is not None:                                    # start() raises it; the caller logs it
                opened['error'] = str(e)
                opened['evt'].set()
            else:
                self.log(f'[camera] {e}')
            return
        fps_src = C.FPS if is_cam else (cap.get(cv2.CAP_PROP_FPS) or C.FPS)
        emu = None if is_cam else self.emulate_camera
        live = is_cam or emu is not None                              # frames dropped when the detectors are behind
        if emu is not None:
            first = cv2.resize(first, tuple(emu), interpolation=cv2.INTER_AREA)
            backend = 'file as camera'
        self.source, self.detectors, self.dropped, self.backend = source, n, 0, backend
        self.wh = (first.shape[1], first.shape[0])
        self.log(f'[camera] {source}: {self.wh[0]}×{self.wh[1]}, {backend}, {n} detector(s)')

        inq = [queue.Queue(maxsize=DETECT_QUEUE if live else 15) for _ in range(n)]
        done, cond = {}, threading.Condition()                        # idx -> (time, image, (k, result, band), flag, run)
        with self.det_lock:
            if self.always:                                           # one run from frame 0: k = idx, as before
                self.det_run += 1
                self.det_t0, self.det_first = -1.0, None
                self.det_band = self.band_x_min
            else:
                self.det_t0 = None
        self._inq = inq

        def detect(j):
            det, run = None, None
            try:
                model = detector_model()
                while True:
                    item = inq[j].get()
                    if item is None:
                        break
                    if item[0] == 'new' or item[4] != run:            # a new run: fresh detector (VIDEO mode)
                        r = item[1] if item[0] == 'new' else item[4]
                        if r != run:
                            if det is not None:
                                det.close()
                            det, run = LM.make_detector(model), r
                        if item[0] == 'new':
                            continue
                    idx, t, bgr, k, _, band = item
                    col = None if band is None else LM.mask_column(bgr.shape[1], band)
                    res = LM.detect_frame(det, bgr, int(k * 1000 / fps_src), mask_col=col)
                    with cond:
                        done[idx] = (t, bgr, (k, res, band), 'ok', run)
                        cond.notify_all()
            except Exception as e:                                    # without it the emitter waits forever
                self._fail(f'手部检测出错：{e!r}')
                with cond:
                    cond.notify_all()
            finally:
                if det is not None:
                    det.close()

        def emit(total):
            asg, asg_run, nxt, ticks = None, None, 0, []
            W, Hh = self.wh
            while total[0] is None or nxt < total[0]:
                with cond:
                    while nxt not in done and (total[0] is None or nxt < total[0]):
                        if self.error is not None:
                            return
                        cond.wait(0.2)
                    if nxt not in done:
                        continue
                    t, bgr, found, flag, run = done.pop(nxt)
                    self.backlog = len(done)
                if flag != 'off' and run != asg_run:                  # the assignment restarts with each run
                    asg, asg_run = LM.Assigner(W, Hh), run
                raw, detections = np.zeros((2, 21, 3), np.float32), []
                if found is not None:                                 # lost / not detected: the causal fill holds
                    k, (xyz, lab, score, n), band = found
                    xyz, lab, score, n, _, _ = LM.exclude_frame(xyz, lab, score, n, band, k)
                    raw = asg.step(xyz, lab, score, n)[0]
                    detections = [xyz[i] for i in range(n)]
                ticks = (ticks + [t])[-30:]
                self.fps = (len(ticks) - 1) / (ticks[-1] - ticks[0]) if len(ticks) > 1 else 0.0
                try:
                    on_frame({'idx': nxt, 't': t, 'raw': raw, 'detections': detections, 'bgr': bgr,
                              'lost': flag == 'lost', 'detected': flag != 'off',
                              'ms': 1000 * (time.perf_counter() - t)})
                except Exception as e:                                # a bad frame handler must not stop the stream
                    self.log(f'[camera] frame handler error: {e!r}')
                nxt += 1

        workers = [threading.Thread(target=detect, args=(j,), daemon=True) for j in range(n)]
        total = [None]
        emitter = threading.Thread(target=emit, args=(total,), daemon=True)
        for w in workers + [emitter]:
            w.start()
        self.live = True
        if opened is not None:
            opened['evt'].set()
        idx, t_start, bgr = 0, time.perf_counter(), first
        while not self.stop_evt.is_set():
            if bgr is None:
                ok, bgr = cap.read()
                if not ok:
                    if is_cam:
                        self._fail(f'摄像头 {source} 断开或停止出画面（第 {idx} 帧之后）')
                    break
                if emu is not None:
                    bgr = cv2.resize(bgr, tuple(emu), interpolation=cv2.INTER_AREA)
            t = time.perf_counter()
            with self.det_lock:
                on = self.det_t0 is not None and t >= self.det_t0
                if on and self.det_first is None:
                    self.det_first = idx
                run, k, band = self.det_run, (idx - self.det_first if on else None), self.det_band
            if not on:                                                # no detection run: preview and colours only
                with cond:
                    done[idx] = (t, bgr, None, 'off', run)
                    cond.notify_all()
            elif live:
                try:
                    inq[k % n].put_nowait((idx, t, bgr, k, run, band))
                except queue.Full:                                    # detectors behind: frame lost
                    self.dropped += 1
                    with cond:
                        done[idx] = (t, None, None, 'lost', run)
                        cond.notify_all()
            else:
                while not self.stop_evt.is_set():                     # bounded, so a dead detector cannot hang it
                    try:
                        inq[k % n].put((idx, t, bgr, k, run, band), timeout=0.2)
                        break
                    except queue.Full:
                        pass
            bgr = None
            idx += 1
            if realtime and not is_cam:
                wait = t_start + idx / fps_src - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
        self._inq = []
        for q in inq:
            q.put(None)
        for w in workers:
            w.join(timeout=5)
        total[0] = idx
        with cond:
            cond.notify_all()
        emitter.join(timeout=5)
        cap.release()
        self.live = False
        self.log(f'[camera] {source} stopped after {idx} frames' + (f', {self.dropped} lost' if self.dropped else ''))


def preview(bgr, raw, c, width=640, img=None, draw=None):
    """Flipped frame (the image MediaPipe saw, so the landmarks line up) with both hands drawn; c hand blue,
    a hand orange, labelled with the anatomical side (slot 0 = L); JPEG bytes. img: the flipped frame if already made (drawn on in place); draw(img): more drawing
    on top (the colour wrist)."""
    img = cv2.flip(bgr, 1) if img is None else img
    h, w = img.shape[:2]
    for slot in (0, 1):
        if not raw[slot, 0].any():
            continue
        col = COLORS['c' if slot == c else 'a']
        pts = (raw[slot, :, :2] * [w, h]).astype(int)
        for i, j in HAND_CONNECTIONS:
            cv2.line(img, tuple(pts[i]), tuple(pts[j]), col, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(p), 3, col, -1, cv2.LINE_AA)
        cv2.putText(img, ('c ' if slot == c else 'a ') + ('L' if slot == 0 else 'R'), tuple(pts[0] + [8, 22]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    if draw is not None:
        draw(img)
    return jpeg(img, width)


def draw_band(img, band_x_min):
    """Shade the experimenter's band on the MIRRORED frame (in place): original x >= band_x_min is mirrored x <=
    1 - band_x_min, the left edge of the preview."""
    w = img.shape[1]
    x1 = int(np.floor((1 - band_x_min) * w))
    if x1 > 0:
        img[:, :x1] = (img[:, :x1] * 0.35).astype(img.dtype)
        cv2.line(img, (x1, 0), (x1, img.shape[0] - 1), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(img, 'band', (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
    return img


def jpeg(img, width=640):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
