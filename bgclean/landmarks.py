"""S1: hand landmark extraction and anatomical left/right assignment (method section 1.2, decision CT2-1b).

Anatomy (CT2-1b): in the original MP4 the participant faces the camera, so the image LEFT shows the participant's
anatomical RIGHT hand. Left / right always mean anatomical left / right, from here to the online console.

detect_video runs MediaPipe Hand Landmarker (tasks API, VIDEO mode, a new detector per video) on every frame,
mirrored horizontally as in the old repository, and keeps the raw detections in MediaPipe's order. Coordinates
are MediaPipe image landmarks of the MIRRORED frame (as in the old repository): x, y divided by image width,
height (x_mirrored = 1 - x_original); z is the depth relative to the wrist (same scale as x). In these
coordinates the anatomical right hand has the LARGER x. MediaPipe's label of the mirrored frame is anatomically
reversed ('Left' = right hand); it is kept only as raw data.

exclude_detections drops detections inside a participant's exclusion band at the right edge of the original
image, where the experimenter stands (decision CT3-1, EXCLUDE_X_MIN), and, in single trials, detections in a
frame range and image box checked by eye (decision CT3-3, EXCLUDE_BOXES); it runs before the assignment.
For participants in MASK_X_MIN (decisions CT3-2a, CT3-2b) detect_video blacks out that band of every original frame before
MediaPipe sees it, so the experimenter's hand cannot take one of MediaPipe's two hand slots; in single trials the
mask starts at a later frame (decision CT3-3, MASK_FIRST_FRAME).
assign_hands puts the detections into slot 0 = left hand, slot 1 = right hand (rule in its docstring).
assign_hands_old re-implements the old repository's continuity rule, whose slot 0 was MediaPipe's 'Left'
(= anatomical right hand); it is used only to count how many frames differ from the old result.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

N_LM = 21
LABELS = ('Left', 'Right')          # MediaPipe label codes 0 / 1 (mirrored frame); -1 = no detection
LEFT, RIGHT = 0, 1                  # anatomical slots
MODEL_SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'

# CT3-1: the experimenter's hand, resting at the right edge of the original image, is detected in some videos.
# Per participant, detections whose centroid x in the ORIGINAL image (1 - mean stored x) exceeds this bound are
# dropped before the assignment. Chosen on the S1 run of 2026-12-08 (steps.md, S1 record, T3): every detection
# beyond 0.90 in these participants was the experimenter's hand on inspection, the participants' own hands
# reached at most 0.86 apart from 4 frames of p3_bp_06 (experimenter's hand entering, 0.86-0.89, kept).
# p2 is not listed: its only detections beyond 0.90 (p2_bp_09, 2 frames) are the participant's own left hand.
EXCLUDE_X_MIN = {'p1': 0.90, 'p3': 0.90, 'p5': 0.90, 'p8': 0.90, 'p9': 0.90, 'p10': 0.90}

# CT3-2a / CT3-2b: for these participants every ORIGINAL (unflipped) frame has the columns x >= bound * width set to
# black before mirroring and detection, so the experimenter's hand cannot take one of MediaPipe's two slots.
# CT3-2a did p5 (T3.a: right hand of p5 bp missed in 41 % of frames); CT3-2b extends it to every participant with a
# CT3-1 band, i.e. everyone with the experimenter in view (p2's edge detections are its own hand, no band).
# The CT3-1 band stays as a fallback.
MASK_X_MIN = {p: 0.90 for p in ('p1', 'p3', 'p5', 'p8', 'p9', 'p10')}

# CT3-3: single-trial corrections of what was found wrong by eye after the CT3-2b mask (T3.b check, 2026-12-08).
# EXCLUDE_BOXES, per trial (first frame, last frame, x_min, wrist_y_max): in frames first..last, detections whose
# centroid x in the ORIGINAL image exceeds x_min and whose wrist y (fraction of the image height, from the top) is
# below wrist_y_max are dropped before the assignment, like the CT3-1 band.
# - p3_bp_06 frames 94-120: the experimenter's hand where the mask does not reach it (left-hand slot, centroid
#   x 0.817-0.875, wrist y 0.18-0.20). Every detection with centroid x > 0.82, and every detection with centroid
#   x > 0.78 and wrist y < 0.30, was inspected; this was the only experimenter's hand. No keypoint of the
#   participant's own hands in this trial lies in the box (x > 0.78 and y < 0.37).
EXCLUDE_BOXES = {'p3_bp_06': ((94, 120, 0.78, 0.30),)}

# MASK_FIRST_FRAME, per trial: the CT3-2b mask starts at this frame instead of frame 0.
# - p9_bp_04 from frame 40, the first frame with the experimenter's hand in the band in the unmasked detection (all
#   88 band detections of p9 lie in frames 40-127 of this trial). Masked from frame 0, MediaPipe's VIDEO-mode
#   tracking took another path and fitted the participant's left hand gripping the jar with keypoints stretched up
#   the forearm in frames 0-61 (wrist y 0.24-0.30 instead of 0.45-0.55; palm length / palm width > 3 in 50 frames),
#   replacing correct fits in frames 0-25. With the mask from frame 40, frames 0-39 equal the unmasked detection and
#   the left hand is found in 113 of 128 frames, all correct on inspection (frames 0-59 gripping the jar, from 61 on
#   open after the hand-over); no detection is excluded. No other trial gained more than 10 frames with
#   palm length / palm width > 3 under the mask.
MASK_FIRST_FRAME = {'p9_bp_04': 40}


def mask_column(width: int, x_min: float) -> int:
    """First masked column of an original frame of this width: columns c >= x_min * width are blacked out."""
    return int(np.ceil(x_min * width - 1e-9))


@dataclass(frozen=True)
class DetectorParams:
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    flip_horizontal: bool = True                 # as in the old repository; labels end up anatomically reversed
    timestamp: str = 'int(frame_index * 1000 / fps_container)'

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AssignParams:
    """Distances are between hand centroids (mean of the 21 landmarks, x and y only), in image heights."""
    # two detections closer than this (mean landmark distance) are one hand detected twice: in the S1 run of
    # 2026-12-08 such distances form two groups with a gap at 0.10-0.15; inspected frames up to 0.130 showed one
    # hand twice, from 0.166 two different hands (hand size, wrist to middle knuckle, is about 0.10)
    duplicate_dist: float = 0.15
    near_dist: float = 0.15          # one-hand frame, only one hand has a history: same hand if within this
    jump_dist: float = 0.15          # check only: a slot moving farther than this between frames is a jump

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


def make_detector(model: Path, params: DetectorParams = DetectorParams()):
    """A new MediaPipe Hand Landmarker in VIDEO mode (one per video, and one per online trial)."""
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,
        num_hands=params.num_hands, min_hand_detection_confidence=params.min_hand_detection_confidence,
        min_tracking_confidence=params.min_tracking_confidence)
    return vision.HandLandmarker.create_from_options(opts)


def detect_frame(detector, bgr: np.ndarray, ts_ms: int, params: DetectorParams = DetectorParams(),
                 mask_col: int | None = None) -> tuple:
    """One ORIGINAL frame (BGR, as read) -> MediaPipe's detections in its own order: xyz (2, 21, 3) float32, label
    (2,) int8, score (2,) float32, n. mask_col (CT3-2a): columns from it on are set to black first (on a copy). The
    frame is mirrored before detection when params.flip_horizontal. Used by detect_video and by the online console
    (glove_console/vision.py), so both detect the same way."""
    import mediapipe as mp
    if mask_col is not None:
        bgr = bgr.copy()
        bgr[:, mask_col:] = 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if params.flip_horizontal:
        rgb = cv2.flip(rgb, 1)
    res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(ts_ms))
    xyz = np.zeros((2, N_LM, 3), np.float32)
    lab = np.full(2, -1, np.int8)
    score = np.full(2, np.nan, np.float32)
    hands = res.hand_landmarks or []
    if len(hands) > 2:
        raise RuntimeError(f'{len(hands)} hands detected in one frame')
    for i, lms in enumerate(hands):
        cat = res.handedness[i][0]
        xyz[i] = [(lm.x, lm.y, lm.z) for lm in lms]
        lab[i] = LABELS.index(cat.category_name)
        score[i] = cat.score
    return xyz, lab, score, len(hands)


def detect_video(video: Path, model: Path, params: DetectorParams = DetectorParams(),
                 mask_x_min: float | None = None, mask_first_frame: int = 0) -> dict:
    """Run MediaPipe on every frame of one video and return the raw detections in MediaPipe's order.

    mask_x_min (CT3-2a): if given, the columns x >= mask_x_min * width of each original frame are set to black
    before the frame is mirrored and passed to MediaPipe, from frame mask_first_frame on (CT3-3, MASK_FIRST_FRAME).

    Returns a dict with
        det_xyz   (T, 2, 21, 3) float32  detection i of frame t (zeros where there is none)
        det_label (T, 2) int8            MediaPipe label of the mirrored frame: 0 = 'Left', 1 = 'Right', -1 = none
        det_score (T, 2) float32         handedness score (NaN where there is no detection)
        n_det     (T,) int8              number of detected hands
        width, height, fps_container
        mask_x_min                       the mask bound used (NaN = no mask)
        mask_first_frame                 first masked frame
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    xyz, label, score, n_det = [], [], [], []
    width = height = None
    with make_detector(model, params) as detector:
        t = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if width is None:
                height, width = bgr.shape[:2]
            col = mask_column(width, mask_x_min) if mask_x_min is not None and t >= mask_first_frame else None
            try:
                f_xyz, f_lab, f_score, n = detect_frame(detector, bgr, int(t * 1000 / fps), params, col)
            except RuntimeError as e:
                raise RuntimeError(f'{video}: frame {t}: {e}') from None
            xyz.append(f_xyz)
            label.append(f_lab)
            score.append(f_score)
            n_det.append(n)
            t += 1
    cap.release()
    if not xyz:
        raise IOError(f'no decodable frames in {video}')
    return {'det_xyz': np.stack(xyz), 'det_label': np.stack(label), 'det_score': np.stack(score),
            'n_det': np.asarray(n_det, np.int8), 'width': int(width), 'height': int(height),
            'fps_container': float(fps), 'mask_x_min': float('nan') if mask_x_min is None else float(mask_x_min),
            'mask_first_frame': int(mask_first_frame)}


def label_slot(label: int) -> int:
    """Anatomical slot of a MediaPipe label of the mirrored frame ('Left' = right hand)."""
    return RIGHT if label == 0 else LEFT


def _scale(width: int, height: int) -> np.ndarray:
    """Multiplier that turns normalised (x, y, z) into image heights for x and y and drops z."""
    return np.array([width / height, 1.0, 0.0], np.float32)


def exclude_frame(xyz: np.ndarray, label: np.ndarray, score: np.ndarray, n: int, x_min: float | None, t: int = 0,
                  boxes: tuple = ()) -> tuple:
    """exclude_detections for frame t: (xyz, label, score, n) of the kept detections compacted to the front, in
    MediaPipe's order, `excluded` (2,) bool over the original positions and `kept_index` (2,) int8 (-1 = none)."""
    valid = np.arange(2) < n
    raw_x = 1 - xyz[:, :, 0].mean(axis=1)
    excluded = valid & (raw_x > x_min) if x_min is not None else np.zeros(2, bool)
    for f0, f1, bx, by in boxes:
        excluded |= valid & (f0 <= t <= f1) & (raw_x > bx) & (xyz[:, 0, 1] < by)
    k_xyz = np.zeros_like(xyz)
    k_lab = np.full_like(label, -1)
    k_score = np.full_like(score, np.nan)
    kept_index = np.full(2, -1, np.int8)
    k = 0
    for i in range(int(n)):
        if not excluded[i]:
            k_xyz[k], k_lab[k], k_score[k], kept_index[k] = xyz[i], label[i], score[i], i
            k += 1
    return k_xyz, k_lab, k_score, k, excluded, kept_index


def exclude_detections(det_xyz: np.ndarray, det_label: np.ndarray, det_score: np.ndarray, n_det: np.ndarray,
                       x_min: float | None, boxes: tuple = ()) -> dict:
    """Drop detections whose centroid x in the original image is above x_min (CT3-1; None keeps everything) or
    that fall in one of `boxes` (CT3-3: (first frame, last frame, x_min, wrist_y_max), see EXCLUDE_BOXES), frame by
    frame (exclude_frame).

    Returns the kept detections compacted to the front, in MediaPipe's order (det_xyz, det_label, det_score,
    n_det, same shapes as the input), `excluded` (T, 2) bool over the ORIGINAL detection positions, and
    `kept_index` (T, 2) int8 = original position of each kept detection (-1 = none).
    """
    T = len(n_det)
    xyz, lab, score = np.zeros_like(det_xyz), np.full_like(det_label, -1), np.full_like(det_score, np.nan)
    n, excluded, kept_index = np.zeros_like(n_det), np.zeros((T, 2), bool), np.full((T, 2), -1, np.int8)
    for t in range(T):
        xyz[t], lab[t], score[t], n[t], excluded[t], kept_index[t] = exclude_frame(
            det_xyz[t], det_label[t], det_score[t], int(n_det[t]), x_min, t, boxes)
    return {'det_xyz': xyz, 'det_label': lab, 'det_score': score, 'n_det': n, 'excluded': excluded,
            'kept_index': kept_index}


class Assigner:
    """The CT2-1b assignment one frame at a time (rule in assign_hands). Each slot remembers the centroid of the last
    hand it received. assign_hands runs it over a trial; the online console runs it on each live frame
    (glove_console/vision.py), a new Assigner per trial, so both assign the same way."""

    def __init__(self, width: int, height: int, params: AssignParams = AssignParams()):
        self.sc, self.params = _scale(width, height), params
        self.last: list[np.ndarray | None] = [None, None]

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm((a - b) * self.sc))

    def step(self, xyz: np.ndarray, label: np.ndarray, score: np.ndarray, n: int) -> tuple:
        """One frame's (kept) detections in MediaPipe's order -> raw (2, 21, 3) float32 in the anatomical slots,
        det_index (2,) int8 (which detection ended in each slot, -1 = none), swapped, reassigned, duplicate."""
        raw = np.zeros((2, N_LM, 3), np.float32)
        det_index = np.full(2, -1, np.int8)
        swapped = reassigned = duplicate = False
        idx = list(range(int(n)))
        if len(idx) == 2 and np.linalg.norm((xyz[0] - xyz[1]) * self.sc, axis=-1).mean() \
                < self.params.duplicate_dist:
            duplicate = True
            idx = [0 if score[0] >= score[1] else 1]
        if len(idx) == 2:
            c = xyz[:2].mean(axis=1)
            r = 0 if c[0, 0] > c[1, 0] else 1                      # larger stored x = right hand
            swapped = bool(label_slot(int(label[r])) != RIGHT and label[0] != label[1])
            for slot, i in ((RIGHT, r), (LEFT, 1 - r)):
                raw[slot] = xyz[i]
                det_index[slot] = i
                self.last[slot] = c[i]
        elif len(idx) == 1:
            i = idx[0]
            c0 = xyz[i].mean(axis=0)
            by_label = label_slot(int(label[i]))
            if self.last[LEFT] is not None and self.last[RIGHT] is not None:
                slot = LEFT if self._dist(c0, self.last[LEFT]) <= self._dist(c0, self.last[RIGHT]) else RIGHT
            elif self.last[LEFT] is not None or self.last[RIGHT] is not None:
                k = LEFT if self.last[LEFT] is not None else RIGHT
                slot = k if self._dist(c0, self.last[k]) < self.params.near_dist else 1 - k
            else:
                slot = by_label
            reassigned = slot != by_label
            raw[slot] = xyz[i]
            det_index[slot] = i
            self.last[slot] = c0
        return raw, det_index, swapped, reassigned, duplicate


def assign_hands(det_xyz: np.ndarray, det_label: np.ndarray, det_score: np.ndarray, n_det: np.ndarray,
                 width: int, height: int, params: AssignParams = AssignParams()) -> dict:
    """Put the detections into slot 0 = left hand and slot 1 = right hand (CT2-1b). Causal: uses frames <= t only
    (Assigner, frame by frame).

    - Two detections whose mean landmark distance is below duplicate_dist are one hand detected twice: keep the
      one with the higher score and treat the frame as a one-hand frame (`duplicate`).
    - Two hands: by position. The participant's right hand is on the left of the original image, i.e. it has
      the larger x in the stored (mirrored) coordinates; the other hand is the left hand. `swapped` marks frames
      where this contradicts MediaPipe's labels.
    - One hand (the old continuity rule): if both hands have been seen, the hand whose last centroid is nearer;
      if only one has, that hand when within near_dist of its last centroid, otherwise the other hand; if none
      has, MediaPipe's label ('Left' of the mirrored frame = right hand). `reassigned` marks frames where the
      slot contradicts the label.
    Each slot remembers the centroid of the last hand it received; frames without that hand keep it.

    Returns raw (T, 2, 21, 3) float32, detected (T, 2) bool, swapped / reassigned / collision / duplicate (T,)
    bool and det_index (T, 2) int8 = which detection ended in each slot (-1 = none).
    """
    T = len(n_det)
    raw = np.zeros((T, 2, N_LM, 3), np.float32)
    det_index = np.full((T, 2), -1, np.int8)
    swapped, reassigned, duplicate = (np.zeros(T, bool) for _ in range(3))
    collision = (n_det == 2) & (det_label[:, 0] == det_label[:, 1])
    A = Assigner(width, height, params)
    for t in range(T):
        raw[t], det_index[t], swapped[t], reassigned[t], duplicate[t] = A.step(det_xyz[t], det_label[t],
                                                                              det_score[t], int(n_det[t]))
    return {'raw': raw, 'detected': det_index >= 0, 'swapped': swapped, 'reassigned': reassigned,
            'collision': collision, 'duplicate': duplicate, 'det_index': det_index}


def assign_trial(det: dict, x_min: float | None, params: AssignParams = AssignParams(), boxes: tuple = ()) -> dict:
    """CT3-1 / CT3-3 exclusion followed by the CT2-1b assignment for one trial's raw detections (keys as detect_video).
    det_index refers to the original MediaPipe order; `excluded` (T, 2) marks the dropped detections."""
    kept = exclude_detections(det['det_xyz'], det['det_label'], det['det_score'], det['n_det'], x_min, boxes)
    asg = assign_hands(kept['det_xyz'], kept['det_label'], kept['det_score'], kept['n_det'], det['width'],
                       det['height'], params)
    di = asg['det_index']
    asg['det_index'] = np.where(di >= 0, np.take_along_axis(kept['kept_index'], np.maximum(di, 0), axis=1),
                                -1).astype(np.int8)
    asg['excluded'] = kept['excluded']
    return asg


def assign_hands_old(det_xyz: np.ndarray, det_label: np.ndarray, n_det: np.ndarray) -> np.ndarray:
    """The old repository's rule, only to count differences. Returns (T, 2, 21, 3) in the OLD slot order
    (slot 0 = MediaPipe 'Left' = anatomical right hand); reverse the slot axis to compare with assign_hands.

    Detections are first written to the slot of their label, so a later detection overwrites an earlier one with
    the same label; then the continuity walk runs, in which a slot without a history counts as infinitely far.
    """
    T = len(n_det)
    data = np.zeros((T, 2, N_LM, 3), np.float32)
    for t in range(T):
        for i in range(int(n_det[t])):
            data[t, int(det_label[t, i])] = det_xyz[t, i]
    last: list[np.ndarray | None] = [None, None]
    dist = lambda a, b: float(np.linalg.norm(a - b))              # noqa: E731
    for t in range(T):
        has0, has1 = bool(data[t, 0, 0].any()), bool(data[t, 1, 0].any())
        if has0 and has1:
            c0, c1 = data[t, 0].mean(axis=0), data[t, 1].mean(axis=0)
            if last[0] is not None and last[1] is not None:
                if dist(c1, last[0]) + dist(c0, last[1]) < dist(c0, last[0]) + dist(c1, last[1]):
                    data[t, 0], data[t, 1] = data[t, 1].copy(), data[t, 0].copy()
                    c0, c1 = c1, c0
            last = [c0, c1]
        elif has0 or has1:
            src = 0 if has0 else 1
            c = data[t, src].mean(axis=0)
            if last[0] is None and last[1] is None:
                target = src
            else:
                d0 = dist(c, last[0]) if last[0] is not None else np.inf
                d1 = dist(c, last[1]) if last[1] is not None else np.inf
                target = 0 if d0 <= d1 else 1
            if target != src:
                data[t, target] = data[t, src].copy()
                data[t, src] = 0.0
            last[target] = c
    return data


def count_jumps(raw: np.ndarray, width: int, height: int, jump_dist: float) -> int:
    """Frames in which a hand's centroid moves farther than jump_dist (image heights) from the previous frame
    (hand present in both): a hand cannot move that far in 1/30 s, so this flags left/right errors and
    detections of something else."""
    sc = _scale(width, height)
    det = raw[:, :, 0].any(-1)
    c = raw.mean(axis=2) * sc
    step = np.linalg.norm(np.diff(c, axis=0), axis=-1)
    return int(((step > jump_dist) & det[1:] & det[:-1]).any(axis=1).sum())


def trial_summary(trial_id: str, det: dict, asg: dict, params: AssignParams = AssignParams()) -> dict:
    """One summary row: detection rate per hand, counts of flagged frames, detections dropped by CT3-1, frames that
    differ from the old rule (applied to all raw detections, slots mapped to anatomy), jump frames, and raw
    detections in the right 7 % of the original image (where the experimenter stands in some videos)."""
    d = asg['detected']
    T = len(d)
    old = assign_hands_old(det['det_xyz'], det['det_label'], det['n_det'])[:, ::-1]
    valid = np.arange(2)[None, :] < det['n_det'][:, None]
    raw_x = 1 - det['det_xyz'][:, :, :, 0].mean(axis=2)               # centroid x in the original image
    return {'trial_id': trial_id, 'n_frames': T, 'width': det['width'], 'height': det['height'],
            'fps_container': det['fps_container'],
            'det_rate_left': d[:, LEFT].mean(), 'det_rate_right': d[:, RIGHT].mean(),
            'det_rate_both': (d[:, 0] & d[:, 1]).mean(), 'det_rate_none': (~d[:, 0] & ~d[:, 1]).mean(),
            'n_two_detections': int((det['n_det'] == 2).sum()), 'n_swapped': int(asg['swapped'].sum()),
            'n_reassigned': int(asg['reassigned'].sum()), 'n_collision': int(asg['collision'].sum()),
            'n_duplicate': int(asg['duplicate'].sum()), 'n_excluded': int(asg['excluded'].sum()),
            'n_differ_from_old_rule': int((asg['raw'] != old).reshape(T, -1).any(axis=1).sum()),
            'n_jump': count_jumps(asg['raw'], det['width'], det['height'], params.jump_dist),
            'n_edge_detections': int((valid & (raw_x > 0.93)).sum())}
