"""Recording of one console trial (or test) into glove_sessions/<YYYYMMDD>_<subject>/<NNN>_<label>/
(layout: glove_console/session.py).

    meta.json       settings, model, station, camera, start time, duration, end reason, event marks, notes;
                    role ('collect' / 'control'), patch_worn; summary with the detection of the c and a hand, the
                    patch rate and the a hand's y percentiles (session.quality); use_for_training (the training page
                    reads collection trials with it true; a collection trial with problems, session.problems, is
                    written with it false and the problems listed). Written atomically.
    landmarks.npy   (T, 2, 21, 3) MediaPipe landmarks after the anatomical assignment (vision.py, S1's rule),
                    image-normalised, mirrored frame, in the layout of S1's `raw` (slot 0 = left hand, slot 1 = right
                    hand; meta 'slots': 'anatomical'), so deploy.py reads it like the paper data
    patch.npy       when wrist colours are set: (T, 2) the colour patch per frame (px of the mirrored frame, NaN
                    where not found); with landmarks.npy and an offset, wrist.compose rebuilds the colour-wrist
                    policy input exactly
    policy_input.npy  only with the a wrist from the colour patches (a_wrist 'colour'): (T, 2, 21, 3), what the
                    policy was given (glove_console/wrist.py WristInput: c hand from MediaPipe, a slot = colour wrist)
    frames.csv      per camera frame: time, lost (1: the hand detectors were behind and skipped it, so it has
                    no landmarks), detection of both hands, prediction ŷ, command u (empty with
                    predicted = 0: held back before both hands were seen, or skipped because a newer frame was
                    already waiting; the command stayed at the last prediction), stage posterior,
                    compute time and latency (camera frame -> prediction), detect_ms (camera frame -> landmarks:
                    the detection threads' queue and MediaPipe; O6); detection of the policy's c and a input;
                    when colours are set, the patch, the wrist estimate (patch + offset) and MediaPipe's a-hand p0
                    (px of the mirrored frame, empty where missing)
    output.csv      per output tick (50 Hz): mode, u, pressure target and command (kPa), mV sent, measured kPa (the
                    last ADC reply, held)
    adc.csv         glove tests (O13, CO13-1): every ADC reply of the station, timed when it arrived (s from the test's
                    start, the clock of output.csv), its seq and the outlet's kPa; the rate reached goes into the
                    summary and meta 'glovetest' 'adc'
    video.mp4       optional, the camera frames as captured (not flipped)
"""

import csv
import queue
import threading
from pathlib import Path

import numpy as np

from glove_console import config as C
from glove_console import session as SS

FRAME_COLS = ['frame', 't', 'lost', 'det_L', 'det_R', 'y_hat', 'u_model', 'predicted', 'progress', 'post', 'compute_ms', 'latency_ms',
              'detect_ms', 'det_c', 'det_a', 'patch_x', 'patch_y', 'n_colours', 'colour_ms', 'wrist_x', 'wrist_y', 'a_mp_x', 'a_mp_y']
OUTPUT_COLS = ['t', 'mode', 'u', 'p_target', 'p_cmd', 'mv', 'p_meas']
ADC_COLS = ['t', 'seq', 'p_meas']


def adc_stats(rows, prefix='adc_'):
    """Replies, rate reached ((n - 1) / time between the first and the last) and reply intervals of adc.csv rows."""
    t = np.array([r['t'] for r in rows], float)
    dt = np.diff(t)
    hz = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else None
    out = {'n': len(t), 'hz_reached': None if hz is None else round(float(hz), 2),
           'dt_ms_median': round(float(np.median(dt)) * 1000, 2) if len(dt) else None,
           'dt_ms_p95': round(float(np.percentile(dt, 95)) * 1000, 2) if len(dt) else None,
           'dt_ms_max': round(float(dt.max()) * 1000, 2) if len(dt) else None}
    return {prefix + k: v for k, v in out.items()}


class TrialRecorder:
    def __init__(self, folder, meta, video_wh=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.t0 = None
        self.frames, self.raw, self.pol, self.patch, self.outputs, self.events = [], [], [], [], [], []
        self.adcs = []                                                # glove tests: ADC replies (reader thread)
        self.vq = None
        if video_wh:
            import cv2
            self.writer = cv2.VideoWriter(str(self.folder / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), C.FPS,
                                          tuple(video_wh))
            self.vq = queue.Queue(maxsize=300)
            self.vthread = threading.Thread(target=self._video_loop, daemon=True)
            self.vthread.start()

    def start(self, t0):
        self.t0 = t0

    def frame(self, row, raw, pol=None, patch=None):
        """pol: the policy input when it differs from raw (colour wrist); patch: (2,) px, NaN when not found, None
        when no colours were looked for in this frame."""
        self.frames.append(row)
        self.raw.append(raw)
        if pol is not None:
            self.pol.append(pol)
        self.patch.append(patch)

    def video(self, bgr):
        if self.vq is not None:
            try:
                self.vq.put_nowait(bgr)
            except queue.Full:
                self.events.append({'t': None, 'label': 'video frame dropped'})

    def output(self, row):
        self.outputs.append(row)

    def adc(self, row):
        self.adcs.append(row)

    def mark(self, t, label):
        self.events.append({'t': round(t, 3), 'label': label})

    def _video_loop(self):
        while True:
            bgr = self.vq.get()
            if bgr is None:
                break
            self.writer.write(bgr)
        self.writer.release()

    def close(self, end_reason, extra=None):
        """Writes the files; returns a short summary. Run it off the output thread."""
        if self.vq is not None:
            self.vq.put(None)
            self.vthread.join(timeout=30)
        dur = (self.outputs[-1]['t'] if self.outputs else (self.frames[-1]['t'] if self.frames else 0.0))
        summary = {'frames': len(self.frames), 'duration_s': round(float(dur), 2)}
        if self.frames and 'lost' in self.frames[0]:                  # frames the detectors were too far behind for
            summary['lost'] = round(sum(r['lost'] for r in self.frames) / len(self.frames), 3)
        if self.raw:
            raw = np.stack(self.raw).astype(np.float32)
            np.save(self.folder / 'landmarks.npy', raw)
            det = np.abs(raw).reshape(len(raw), 2, -1).sum(-1) > 0
            summary.update(det_L=round(float(det[:, 0].mean()), 3), det_R=round(float(det[:, 1].mean()), 3),
                           fps=round(len(raw) / max(self.frames[-1]['t'] - self.frames[0]['t'], 1e-6) * (len(raw) - 1)
                                     / len(raw), 1) if len(raw) > 1 else 0.0)
        if self.pol and len(self.pol) == len(self.raw):
            np.save(self.folder / 'policy_input.npy', np.stack(self.pol).astype(np.float32))
        patch = None
        if any(p is not None for p in self.patch):
            patch = np.stack([np.full(2, np.nan) if p is None else np.asarray(p, float) for p in self.patch])
            np.save(self.folder / 'patch.npy', patch)
        if self.raw and self.meta.get('a_hand') in ('L', 'R'):
            summary.update(SS.quality(raw, self.meta.get('wh') or (1280, 720), self.meta['a_hand'], patch))
        if self.outputs:
            summary['p_cmd_max'] = round(max(r['p_cmd'] or 0.0 for r in self.outputs), 1)
        adcs = list(self.adcs)
        if adcs:
            summary.update(adc_stats(adcs))
            if isinstance(self.meta.get('glovetest'), dict):
                self.meta['glovetest']['adc'] = {**(self.meta['glovetest'].get('adc') or {}), **adc_stats(adcs, '')}
        for name, rows, cols in (('frames.csv', self.frames, FRAME_COLS), ('output.csv', self.outputs, OUTPUT_COLS),
                                 ('adc.csv', adcs, ADC_COLS)):
            if rows:
                with open(self.folder / name, 'w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
                    w.writeheader()
                    w.writerows(rows)
        self.meta.update(end_reason=end_reason, events=self.events, summary=summary, **(extra or {}))
        if self.meta.get('role') == 'collect':
            probs = SS.problems(summary, self.meta.get('patch_worn'))
            if '取消' in end_reason or '急停' in end_reason:
                probs.append(end_reason)
            self.meta['problems'] = probs
            if probs:
                self.meta['use_for_training'] = False
        SS.write_json(self.folder / 'meta.json', self.meta)
        return summary
