"""S1: hand landmark extraction and left/right slot assignment (method section 1.2, decision C11).

detect_video runs MediaPipe Hand Landmarker (tasks API, VIDEO mode, a new detector per video) on every frame,
mirrored horizontally as in the old repository, and keeps the raw detections in MediaPipe's order. assign_hands
turns them into two slots (0 = MediaPipe label 'Left', 1 = 'Right') with the continuity rule of section 1.2 as
revised by C11 (option B). Note: on these unmirrored videos of participants facing the camera, the 'Left' label
of the mirrored frame is the participant's anatomical right hand (checked 2026-12-08, see docs/context.md). assign_hands_old re-implements the old
repository's rule (option A) and is used only to count the frames C11 changes; its output never enters the
pipeline.

Coordinates are MediaPipe image landmarks of the mirrored frame: x, y divided by image width, height; z is the
depth relative to the wrist (same scale as x). A slot without a hand is all zeros.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

N_LM = 21
LABELS = ('Left', 'Right')          # label code 0 / 1 = slot index; -1 = no detection
MODEL_SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


@dataclass(frozen=True)
class DetectorParams:
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    flip_horizontal: bool = True                 # camera faces the participant
    timestamp: str = 'int(frame_index * 1000 / fps_container)'

    def as_dict(self) -> dict:
        return asdict(self)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_model(path: Path) -> str:
    """Return the model's sha256; raise if it is not the expected hand_landmarker.task."""
    if not path.is_file():
        raise FileNotFoundError(f'model not found: {path} (copy hand_landmarker.task to data/, see data/README.md)')
    digest = file_sha256(path)
    if digest != MODEL_SHA256:
        raise ValueError(f'unexpected model sha256 {digest}, expected {MODEL_SHA256}')
    return digest


def detect_video(video: Path, model: Path, params: DetectorParams = DetectorParams()) -> dict:
    """Run MediaPipe on every frame of one video and return the raw detections in MediaPipe's order.

    Returns a dict with
        det_xyz   (T, 2, 21, 3) float32  detection i of frame t (zeros where there is none)
        det_label (T, 2) int8            0 = 'Left', 1 = 'Right', -1 = no detection
        det_score (T, 2) float32         handedness score (NaN where there is no detection)
        n_det     (T,) int8              number of detected hands
        width, height, fps_container
    """
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,
        num_hands=params.num_hands, min_hand_detection_confidence=params.min_hand_detection_confidence,
        min_tracking_confidence=params.min_tracking_confidence)

    xyz, label, score, n_det = [], [], [], []
    width = height = None
    with vision.HandLandmarker.create_from_options(opts) as detector:
        t = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if width is None:
                height, width = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if params.flip_horizontal:
                rgb = cv2.flip(rgb, 1)
            res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                            int(t * 1000 / fps))
            f_xyz = np.zeros((2, N_LM, 3), np.float32)
            f_lab = np.full(2, -1, np.int8)
            f_score = np.full(2, np.nan, np.float32)
            hands = res.hand_landmarks or []
            if len(hands) > 2:
                raise RuntimeError(f'{video}: frame {t} has {len(hands)} hands')
            for i, lms in enumerate(hands):
                cat = res.handedness[i][0]
                f_xyz[i] = [(lm.x, lm.y, lm.z) for lm in lms]
                f_lab[i] = LABELS.index(cat.category_name)
                f_score[i] = cat.score
            xyz.append(f_xyz)
            label.append(f_lab)
            score.append(f_score)
            n_det.append(len(hands))
            t += 1
    cap.release()
    if not xyz:
        raise IOError(f'no decodable frames in {video}')
    return {'det_xyz': np.stack(xyz), 'det_label': np.stack(label), 'det_score': np.stack(score),
            'n_det': np.asarray(n_det, np.int8), 'width': int(width), 'height': int(height),
            'fps_container': float(fps)}


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def assign_hands(det_xyz: np.ndarray, det_label: np.ndarray, n_det: np.ndarray) -> dict:
    """Assign detections to slots 0 ('Left') / 1 ('Right') by trajectory continuity (section 1.2, C11 option B).

    Each slot remembers the centroid (mean of the 21 landmarks) of the last hand it received; frames without a
    hand keep it unchanged.
    - Two hands with different labels: start from the labels; if both slots have a history, swap when swapping
      gives the smaller summed centroid distance (frame marked `swapped`).
    - Two hands with the same label (`collision`): both are kept. Both slots have a history: the assignment with
      the smaller summed distance. One slot has a history: the hand closer to it goes there, the other hand to
      the other slot. No history: the hand with the larger centroid x goes to slot 0, the side on which
      MediaPipe puts its 'Left' hand in the mirrored image (99.0 % of the 32 153 frames with two differently
      labelled hands in the S1 run of 2026-12-08).
    - One hand: both slots have a history: the closer slot; otherwise MediaPipe's label (frame marked
      `reassigned` when the slot differs from the label).

    Returns raw (T, 2, 21, 3) float32, detected (T, 2) bool, swapped / reassigned / collision (T,) bool and
    det_index (T, 2) int8 = which detection ended in each slot (-1 = none).
    """
    T = len(n_det)
    raw = np.zeros((T, 2, N_LM, 3), np.float32)
    det_index = np.full((T, 2), -1, np.int8)
    swapped, reassigned, collision = (np.zeros(T, bool) for _ in range(3))
    last: list[np.ndarray | None] = [None, None]

    for t in range(T):
        n = int(n_det[t])
        if n == 2:
            c = det_xyz[t, :2].mean(axis=1)                      # (2, 3) centroids
            lab = det_label[t, :2]
            if lab[0] != lab[1]:
                order = (0, 1) if lab[0] == 0 else (1, 0)        # order[slot] = detection index
                if last[0] is not None and last[1] is not None:
                    keep = _dist(c[order[0]], last[0]) + _dist(c[order[1]], last[1])
                    swap = _dist(c[order[1]], last[0]) + _dist(c[order[0]], last[1])
                    if swap < keep:
                        order = order[::-1]
                        swapped[t] = True
            else:
                collision[t] = True
                if last[0] is not None and last[1] is not None:
                    a = _dist(c[0], last[0]) + _dist(c[1], last[1])
                    b = _dist(c[1], last[0]) + _dist(c[0], last[1])
                    order = (1, 0) if b < a else (0, 1)
                elif last[0] is not None or last[1] is not None:
                    k = 0 if last[0] is not None else 1
                    j = 1 if _dist(c[1], last[k]) < _dist(c[0], last[k]) else 0
                    order = (j, 1 - j) if k == 0 else (1 - j, j)
                else:
                    order = (1, 0) if c[1, 0] > c[0, 0] else (0, 1)      # larger x -> slot 0 ('Left')
            for s in (0, 1):
                raw[t, s] = det_xyz[t, order[s]]
                det_index[t, s] = order[s]
                last[s] = c[order[s]]
        elif n == 1:
            src = int(det_label[t, 0])
            c0 = det_xyz[t, 0].mean(axis=0)
            if last[0] is not None and last[1] is not None:
                target = 0 if _dist(c0, last[0]) <= _dist(c0, last[1]) else 1
            else:
                target = src                                     # no or one-sided history: trust the label
            reassigned[t] = target != src
            raw[t, target] = det_xyz[t, 0]
            det_index[t, target] = 0
            last[target] = c0
    return {'raw': raw, 'detected': det_index >= 0, 'swapped': swapped, 'reassigned': reassigned,
            'collision': collision, 'det_index': det_index}


def assign_hands_old(det_xyz: np.ndarray, det_label: np.ndarray, n_det: np.ndarray) -> np.ndarray:
    """The old repository's rule (option A), only to count the frames C11 changes. Returns (T, 2, 21, 3).

    Detections are first written to the slot of their label, so a later detection overwrites an earlier one with
    the same label; then the continuity walk runs, in which a slot without a history counts as infinitely far.
    """
    T = len(n_det)
    data = np.zeros((T, 2, N_LM, 3), np.float32)
    for t in range(T):
        for i in range(int(n_det[t])):
            data[t, int(det_label[t, i])] = det_xyz[t, i]
    last: list[np.ndarray | None] = [None, None]
    for t in range(T):
        has0, has1 = bool(data[t, 0, 0].any()), bool(data[t, 1, 0].any())
        if has0 and has1:
            c0, c1 = data[t, 0].mean(axis=0), data[t, 1].mean(axis=0)
            if last[0] is not None and last[1] is not None:
                keep = _dist(c0, last[0]) + _dist(c1, last[1])
                swap = _dist(c1, last[0]) + _dist(c0, last[1])
                if swap < keep:
                    data[t, 0], data[t, 1] = data[t, 1].copy(), data[t, 0].copy()
                    c0, c1 = c1, c0
            last = [c0, c1]
        elif has0 or has1:
            src = 0 if has0 else 1
            c = data[t, src].mean(axis=0)
            if last[0] is None and last[1] is None:
                target = src
            else:
                d0 = _dist(c, last[0]) if last[0] is not None else np.inf
                d1 = _dist(c, last[1]) if last[1] is not None else np.inf
                target = 0 if d0 <= d1 else 1
            if target != src:
                data[t, target] = data[t, src].copy()
                data[t, src] = 0.0
            last[target] = c
    return data


def trial_summary(trial_id: str, det: dict, asg: dict, old: np.ndarray) -> dict:
    """One summary row: detection rate per slot, counts of swapped / reassigned / collision frames and of frames
    whose slots differ from the old rule."""
    d = asg['detected']
    T = len(d)
    return {'trial_id': trial_id, 'n_frames': T, 'width': det['width'], 'height': det['height'],
            'fps_container': det['fps_container'],
            'det_rate_left': d[:, 0].mean(), 'det_rate_right': d[:, 1].mean(),
            'det_rate_both': (d[:, 0] & d[:, 1]).mean(), 'det_rate_none': (~d[:, 0] & ~d[:, 1]).mean(),
            'n_two_detections': int((det['n_det'] == 2).sum()), 'n_swapped': int(asg['swapped'].sum()),
            'n_reassigned': int(asg['reassigned'].sum()), 'n_collision': int(asg['collision'].sum()),
            'n_differ_from_old_rule': int((asg['raw'] != old).reshape(T, -1).any(axis=1).sum())}
