"""S1: hand landmark extraction and anatomical left/right assignment (method section 1.2, decision C12).

Anatomy (C12): in the original MP4 the participant faces the camera, so the image LEFT shows the participant's
anatomical RIGHT hand. Left / right always mean anatomical left / right, from here to the online console.

detect_video runs MediaPipe Hand Landmarker (tasks API, VIDEO mode, a new detector per video) on every frame,
mirrored horizontally as in the old repository, and keeps the raw detections in MediaPipe's order. Coordinates
are MediaPipe image landmarks of the MIRRORED frame (as in the old repository): x, y divided by image width,
height (x_mirrored = 1 - x_original); z is the depth relative to the wrist (same scale as x). In these
coordinates the anatomical right hand has the LARGER x. MediaPipe's label of the mirrored frame is anatomically
reversed ('Left' = right hand); it is kept only as raw data.

exclude_detections drops detections inside a participant's exclusion band at the right edge of the original
image, where the experimenter stands (decision C13, EXCLUDE_X_MIN); it runs before the assignment.
For participants in MASK_X_MIN (decision C18) detect_video blacks out that band of every original frame before
MediaPipe sees it, so the experimenter's hand cannot take one of MediaPipe's two hand slots.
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

# C13: the experimenter's hand, resting at the right edge of the original image, is detected in some videos.
# Per participant, detections whose centroid x in the ORIGINAL image (1 - mean stored x) exceeds this bound are
# dropped before the assignment. Chosen on the S1 run of 2026-12-08 (steps.md, S1 record, T3): every detection
# beyond 0.90 in these participants was the experimenter's hand on inspection, the participants' own hands
# reached at most 0.86 apart from 4 frames of p3_bp_06 (experimenter's hand entering, 0.86-0.89, kept).
# p2 is not listed: its only detections beyond 0.90 (p2_bp_09, 2 frames) are the participant's own left hand.
EXCLUDE_X_MIN = {'p1': 0.90, 'p3': 0.90, 'p5': 0.90, 'p8': 0.90, 'p9': 0.90, 'p10': 0.90}

# C18: for these participants every ORIGINAL (unflipped) frame has the columns x >= bound * width set to black
# before mirroring and detection. Only p5, where the experimenter's hand took a MediaPipe slot often enough to
# hide the participant's hand (T3: right hand of p5 bp missed in 41 % of frames). The C13 band stays as a fallback.
MASK_X_MIN = {'p5': 0.90}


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


def detect_video(video: Path, model: Path, params: DetectorParams = DetectorParams(),
                 mask_x_min: float | None = None) -> dict:
    """Run MediaPipe on every frame of one video and return the raw detections in MediaPipe's order.

    mask_x_min (C18): if given, the columns x >= mask_x_min * width of each original frame are set to black
    before the frame is mirrored and passed to MediaPipe.

    Returns a dict with
        det_xyz   (T, 2, 21, 3) float32  detection i of frame t (zeros where there is none)
        det_label (T, 2) int8            MediaPipe label of the mirrored frame: 0 = 'Left', 1 = 'Right', -1 = none
        det_score (T, 2) float32         handedness score (NaN where there is no detection)
        n_det     (T,) int8              number of detected hands
        width, height, fps_container
        mask_x_min                       the mask bound used (NaN = no mask)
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
            if mask_x_min is not None:
                bgr[:, mask_column(width, mask_x_min):] = 0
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
            'fps_container': float(fps), 'mask_x_min': float('nan') if mask_x_min is None else float(mask_x_min)}


def label_slot(label: int) -> int:
    """Anatomical slot of a MediaPipe label of the mirrored frame ('Left' = right hand)."""
    return RIGHT if label == 0 else LEFT


def _scale(width: int, height: int) -> np.ndarray:
    """Multiplier that turns normalised (x, y, z) into image heights for x and y and drops z."""
    return np.array([width / height, 1.0, 0.0], np.float32)


def exclude_detections(det_xyz: np.ndarray, det_label: np.ndarray, det_score: np.ndarray, n_det: np.ndarray,
                       x_min: float | None) -> dict:
    """Drop detections whose centroid x in the original image is above x_min (C13); None keeps everything.

    Returns the kept detections compacted to the front, in MediaPipe's order (det_xyz, det_label, det_score,
    n_det, same shapes as the input), `excluded` (T, 2) bool over the ORIGINAL detection positions, and
    `kept_index` (T, 2) int8 = original position of each kept detection (-1 = none).
    """
    T = len(n_det)
    valid = np.arange(2)[None, :] < n_det[:, None]
    raw_x = 1 - det_xyz[:, :, :, 0].mean(axis=2)
    excluded = valid & (raw_x > x_min) if x_min is not None else np.zeros((T, 2), bool)
    xyz = np.zeros_like(det_xyz)
    lab = np.full_like(det_label, -1)
    score = np.full_like(det_score, np.nan)
    kept_index = np.full((T, 2), -1, np.int8)
    n = np.zeros_like(n_det)
    for t in range(T):
        k = 0
        for i in range(int(n_det[t])):
            if not excluded[t, i]:
                xyz[t, k], lab[t, k], score[t, k], kept_index[t, k] = det_xyz[t, i], det_label[t, i],                     det_score[t, i], i
                k += 1
        n[t] = k
    return {'det_xyz': xyz, 'det_label': lab, 'det_score': score, 'n_det': n, 'excluded': excluded,
            'kept_index': kept_index}


def assign_hands(det_xyz: np.ndarray, det_label: np.ndarray, det_score: np.ndarray, n_det: np.ndarray,
                 width: int, height: int, params: AssignParams = AssignParams()) -> dict:
    """Put the detections into slot 0 = left hand and slot 1 = right hand (C12). Causal: uses frames <= t only.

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
    sc = _scale(width, height)
    T = len(n_det)
    raw = np.zeros((T, 2, N_LM, 3), np.float32)
    det_index = np.full((T, 2), -1, np.int8)
    swapped, reassigned, duplicate = (np.zeros(T, bool) for _ in range(3))
    collision = (n_det == 2) & (det_label[:, 0] == det_label[:, 1])
    last: list[np.ndarray | None] = [None, None]
    dist = lambda a, b: float(np.linalg.norm((a - b) * sc))      # noqa: E731

    for t in range(T):
        idx = list(range(int(n_det[t])))
        if len(idx) == 2 and np.linalg.norm((det_xyz[t, 0] - det_xyz[t, 1]) * sc, axis=-1).mean() \
                < params.duplicate_dist:
            duplicate[t] = True
            idx = [0 if det_score[t, 0] >= det_score[t, 1] else 1]
        if len(idx) == 2:
            c = det_xyz[t, :2].mean(axis=1)
            r = 0 if c[0, 0] > c[1, 0] else 1                      # larger stored x = right hand
            swapped[t] = label_slot(int(det_label[t, r])) != RIGHT and det_label[t, 0] != det_label[t, 1]
            for slot, i in ((RIGHT, r), (LEFT, 1 - r)):
                raw[t, slot] = det_xyz[t, i]
                det_index[t, slot] = i
                last[slot] = c[i]
        elif len(idx) == 1:
            i = idx[0]
            c0 = det_xyz[t, i].mean(axis=0)
            by_label = label_slot(int(det_label[t, i]))
            if last[LEFT] is not None and last[RIGHT] is not None:
                slot = LEFT if dist(c0, last[LEFT]) <= dist(c0, last[RIGHT]) else RIGHT
            elif last[LEFT] is not None or last[RIGHT] is not None:
                k = LEFT if last[LEFT] is not None else RIGHT
                slot = k if dist(c0, last[k]) < params.near_dist else 1 - k
            else:
                slot = by_label
            reassigned[t] = slot != by_label
            raw[t, slot] = det_xyz[t, i]
            det_index[t, slot] = i
            last[slot] = c0
    return {'raw': raw, 'detected': det_index >= 0, 'swapped': swapped, 'reassigned': reassigned,
            'collision': collision, 'duplicate': duplicate, 'det_index': det_index}


def assign_trial(det: dict, x_min: float | None, params: AssignParams = AssignParams()) -> dict:
    """C13 exclusion followed by the C12 assignment for one trial's raw detections (keys as detect_video).
    det_index refers to the original MediaPipe order; `excluded` (T, 2) marks the dropped detections."""
    kept = exclude_detections(det['det_xyz'], det['det_label'], det['det_score'], det['n_det'], x_min)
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
    """One summary row: detection rate per hand, counts of flagged frames, detections dropped by C13, frames that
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
