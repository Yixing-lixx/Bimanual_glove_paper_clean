"""S1: extract hand landmarks from every trial video and assign them to the anatomical left / right hand.

Method section 1.2 with decisions CT2-1b (assignment), CT3-1 (experimenter's hand: per-participant exclusion band
at the right edge of the original image, applied before the assignment), CT3-2a / CT3-2b (for the participants with
an exclusion band that band is blacked out in every frame before detection, MASK_X_MIN in bgclean/landmarks.py)
and CT3-3 (single trials, checked by eye: detections in a frame range and image box are dropped like the CT3-1
band, EXCLUDE_BOXES; the mask starts at a later frame, MASK_FIRST_FRAME). Videos are processed one after another, each with a new MediaPipe detector. Left / right are anatomical: in the original MP4 the image left shows the participant's right hand.

Input:  <BG_OUT>/s0/manifest.csv, the videos under BG_VIDEO_ROOT, data/hand_landmarker.task (sha256 checked)
Output: <BG_OUT>/s1/<trial_id>.npz   raw (T,2,21,3) float32, slot 0 = left hand, slot 1 = right hand, zeros =
                                     missing (coordinates of the mirrored frame, as in the old repository);
                                     detected (T,2) bool; swapped / reassigned / collision / duplicate (T,) bool;
                                     excluded (T,2) bool (raw detection dropped by CT3-1 / CT3-3, MediaPipe order);
                                     det_index (T,2) int8 (detection that ended in each slot, -1 = none);
                                     MediaPipe's raw detections in its own order: det_xyz (T,2,21,3),
                                     det_label (T,2) int8 (label of the mirrored frame: 0 'Left', 1 'Right',
                                     -1 none), det_score (T,2), n_det (T,); width, height, fps_container, trial_id,
                                     mask_x_min (CT3-2a mask bound used for the detections, NaN = none),
                                     mask_first_frame (first masked frame, CT3-3)
        <BG_OUT>/s1/summary.csv      one row per trial: detection rate per hand, both / none rates, counts of
                                     flagged frames, frames that differ from the old rule, jump frames, and
                                     detections near the right edge of the original image
        <BG_OUT>/s1/params.json      parameters, model sha256, library versions, run time

Run:  python scripts/s1_landmarks.py                       (all 286 videos; BG_VIDEO_ROOT set)
      python scripts/s1_landmarks.py --trials p3_bp_01     (a subset, for testing)
      python scripts/s1_landmarks.py --resume              (skip trials whose npz already exists)
      python scripts/s1_landmarks.py --participants p5     (only these participants' videos, e.g. after a change of
                                                            MASK_X_MIN; then --reassign over all trials rebuilds
                                                            summary.csv and params.json)
      python scripts/s1_landmarks.py --reassign            (keep the saved MediaPipe detections, redo only the
                                                            hand assignment; MediaPipe is deterministic, so the
                                                            result equals a full run; stops if a saved mask bound
                                                            differs from MASK_X_MIN)
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault('GLOG_minloglevel', '2')          # silence MediaPipe's per-detector log lines

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean.landmarks import (EXCLUDE_BOXES, EXCLUDE_X_MIN, MASK_FIRST_FRAME, MASK_X_MIN,  # noqa: E402
                               AssignParams, DetectorParams, assign_trial, check_model, detect_video, trial_summary)

DET_KEYS = ('det_xyz', 'det_label', 'det_score', 'n_det')


def load_detections(npz: Path) -> dict:
    with np.load(npz) as z:
        det = {k: z[k] for k in DET_KEYS}
        det.update(width=int(z['width']), height=int(z['height']), fps_container=float(z['fps_container']),
                   mask_x_min=float(z['mask_x_min']) if 'mask_x_min' in z.files else float('nan'),
                   mask_first_frame=int(z['mask_first_frame']) if 'mask_first_frame' in z.files else 0)
    return det


def same_mask(det: dict, wanted: float | None, first_frame: int) -> bool:
    saved = det['mask_x_min']
    if wanted is None:
        return bool(np.isnan(saved))
    return not np.isnan(saved) and abs(saved - wanted) < 1e-12 and det['mask_first_frame'] == first_frame


def assign(trial_id: str, det: dict, params: AssignParams, use_exclusion: bool) -> dict:
    x_min = EXCLUDE_X_MIN.get(trial_id.split('_')[0]) if use_exclusion else None
    boxes = EXCLUDE_BOXES.get(trial_id, ()) if use_exclusion else ()
    return assign_trial(det, x_min, params, boxes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', type=Path, default=C.REPO / 'data' / 'hand_landmarker.task')
    ap.add_argument('--trials', nargs='*', help='only these trial ids (default: all in the manifest)')
    ap.add_argument('--resume', action='store_true', help='skip trials whose npz already exists')
    ap.add_argument('--reassign', action='store_true',
                    help='reuse the MediaPipe detections saved in each npz and redo only the hand assignment')
    ap.add_argument('--participants', nargs='*', help='only the videos of these participants')
    ap.add_argument('--no-exclusion', action='store_true',
                    help='skip the CT3-1 exclusion bands and CT3-3 boxes (for comparison)')
    ap.add_argument('--no-mask', action='store_true', help='detect without the CT3-2a mask (for comparison)')
    ap.add_argument('--mask-x-min', type=float, help='override the CT3-2a bound of the masked participants (testing)')
    args = ap.parse_args()
    if args.resume and args.reassign:
        raise SystemExit('--resume and --reassign exclude each other')

    import mediapipe as mp

    root, out = C.video_root(), C.step_dir('s1')
    manifest_path = C.out_root() / 's0' / 'manifest.csv'
    m = pd.read_csv(manifest_path)
    if args.trials:
        unknown = set(args.trials) - set(m.trial_id)
        if unknown:
            raise SystemExit(f'unknown trial ids: {sorted(unknown)}')
        m = m[m.trial_id.isin(args.trials)]
    if args.participants:
        m = m[m.trial_id.str.split('_').str[0].isin(args.participants)]
    masks = {} if args.no_mask else {q: (args.mask_x_min or b) for q, b in MASK_X_MIN.items()}
    subset = bool(args.trials or args.participants)
    sha = check_model(args.model)
    dparams, aparams = DetectorParams(), AssignParams()

    t0 = time.time()
    rows = []
    for i, r in enumerate(m.itertuples(), 1):
        npz = out / f'{r.trial_id}.npz'
        if args.resume and npz.exists():
            det = load_detections(npz)
            asg = assign(r.trial_id, det, aparams, not args.no_exclusion)
        else:
            ts = time.time()
            want = masks.get(r.trial_id.split('_')[0])
            first = MASK_FIRST_FRAME.get(r.trial_id, 0) if want is not None else 0
            det = (load_detections(npz) if args.reassign
                   else detect_video(root / r.path, args.model, dparams, want, first))
            if args.reassign and not same_mask(det, want, first):
                raise SystemExit(f'{r.trial_id}: saved detections used mask {det["mask_x_min"]} from frame '
                                 f'{det["mask_first_frame"]}, MASK_X_MIN / MASK_FIRST_FRAME say {want} from frame '
                                 f'{first}; rerun the detection of this trial (--trials)')
            T = len(det['n_det'])
            if T != r.n_frames or det['width'] != r.width or det['height'] != r.height:
                raise RuntimeError(f'{r.trial_id}: {T} frames {det["width"]}x{det["height"]}, manifest says '
                                   f'{r.n_frames} frames {r.width}x{r.height}')
            asg = assign(r.trial_id, det, aparams, not args.no_exclusion)
            np.savez_compressed(npz, trial_id=r.trial_id, **asg, **det)
            if not args.reassign:
                print(f'[{i}/{len(m)}] {r.trial_id}: {T} frames in {time.time() - ts:.1f} s', flush=True)
        rows.append(trial_summary(r.trial_id, det, asg, aparams) | {'mask_x_min': det['mask_x_min'],
                                                                    'mask_first_frame': det['mask_first_frame']})

    s = pd.DataFrame(rows)
    s.to_csv(out / ('summary.csv' if not subset else 'summary_subset.csv'), index=False)
    params_path = out / ('params.json' if not subset else 'params_subset.json')
    mode = 'reassign' if args.reassign else ('resume' if args.resume else 'full')
    detection_seconds = round(time.time() - t0, 1)
    if args.reassign and params_path.exists():              # keep the timing of the run that made the detections
        prev = json.load(open(params_path))
        detection_seconds = prev.get('detection_run_seconds', prev.get('run_seconds'))
    json.dump({'mode': mode, 'detection_run_seconds': detection_seconds,
               'detector': dparams.as_dict(), 'assignment': {'rule': 'CT2-1b', **aparams.as_dict()},
               'exclusion': {'rule': 'CT3-1: drop detections whose centroid x in the original image exceeds the '
                                     'participant bound, before the assignment',
                             'x_min_original_image': {} if args.no_exclusion else EXCLUDE_X_MIN,
                             'boxes_rule': 'CT3-3: in frames first..last of the trial, drop detections whose centroid '
                                           'x in the original image exceeds x_min and whose wrist y is below '
                                           'wrist_y_max, before the assignment',
                             'boxes_first_last_xmin_wristymax': {} if args.no_exclusion else EXCLUDE_BOXES},
               'mask': {'rule': 'CT3-2a / CT3-2b: columns x >= bound * width of every original frame set to black before '
                                'mirroring and detection; CT3-3: in the trials of first_frame the mask starts there',
                        'x_min_original_image': masks, 'first_frame': {} if args.no_mask else MASK_FIRST_FRAME},
               'slots': {'0': 'anatomical left hand', '1': 'anatomical right hand'},
               'coordinates': 'MediaPipe image landmarks of the horizontally mirrored frame',
               'model': str(args.model), 'model_sha256': sha, 'video_root': str(root),
               'manifest': str(manifest_path), 'n_trials': len(m),
               'trials': args.trials or (f'participants {args.participants}' if args.participants else 'all'),
               'python': platform.python_version(), 'mediapipe': mp.__version__, 'opencv': cv2.__version__,
               'numpy': np.__version__, 'platform': platform.platform(),
               'run_seconds': round(time.time() - t0, 1)},
              open(params_path, 'w'), indent=2)

    print(f'{len(s)} trials, {s.n_frames.sum()} frames -> {out}')
    for col in ('det_rate_left', 'det_rate_right', 'det_rate_both', 'det_rate_none'):
        q = s[col].quantile([0, 0.25, 0.5, 0.75, 1]).round(3).tolist()
        print(f'{col:15s} min/q25/median/q75/max = {q}')
    cols = ('n_two_detections', 'n_swapped', 'n_reassigned', 'n_collision', 'n_duplicate', 'n_excluded',
            'n_differ_from_old_rule', 'n_jump', 'n_edge_detections')
    print('frames: ' + ', '.join(f'{c[2:]} {int(s[c].sum())}' for c in cols))


if __name__ == '__main__':
    main()
