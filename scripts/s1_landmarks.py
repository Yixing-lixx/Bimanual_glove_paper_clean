"""S1: extract hand landmarks from every trial video and assign them to the left / right slot.

Method section 1.2 with decision C11 (option B). Videos are processed one after another, each with a new
MediaPipe detector.

Input:  <BG_OUT>/s0/manifest.csv, the videos under BG_VIDEO_ROOT, data/hand_landmarker.task (sha256 checked)
Output: <BG_OUT>/s1/<trial_id>.npz   raw (T,2,21,3) float32 slots 0 / 1 = MediaPipe label 'Left' / 'Right'
                                     (anatomically the right / left hand, see docs/context.md), zeros = missing;
                                     detected (T,2) bool; swapped / reassigned / collision (T,) bool;
                                     det_index (T,2) int8 (detection that ended in each slot, -1 = none);
                                     MediaPipe's raw detections in its own order: det_xyz (T,2,21,3),
                                     det_label (T,2) int8 (0 Left, 1 Right, -1 none), det_score (T,2), n_det (T,);
                                     width, height, fps_container, trial_id
        <BG_OUT>/s1/summary.csv      one row per trial: detection rate per slot, both / none rates, counts of
                                     swapped, reassigned, collision frames and of frames that differ from the
                                     old assignment rule (option A of C11)
        <BG_OUT>/s1/params.json      parameters, model sha256, library versions, run time

Run:  python scripts/s1_landmarks.py                       (all 286 videos; BG_VIDEO_ROOT set)
      python scripts/s1_landmarks.py --trials p3_bp_01     (a subset, for testing)
      python scripts/s1_landmarks.py --resume              (skip trials whose npz already exists)
      python scripts/s1_landmarks.py --reassign            (keep the saved MediaPipe detections, redo only the
                                                            slot assignment; MediaPipe is deterministic, so the
                                                            result equals a full run)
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
from bgclean.landmarks import (DetectorParams, assign_hands, assign_hands_old, check_model,  # noqa: E402
                               detect_video, trial_summary)


def summary_row(trial_id: str, npz: Path) -> dict:
    z = np.load(npz)
    det = {k: z[k] for k in ('det_xyz', 'det_label', 'n_det')}
    det.update(width=int(z['width']), height=int(z['height']), fps_container=float(z['fps_container']))
    asg = {k: z[k] for k in ('raw', 'detected', 'swapped', 'reassigned', 'collision')}
    return trial_summary(trial_id, det, asg, assign_hands_old(det['det_xyz'], det['det_label'], det['n_det']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', type=Path, default=C.REPO / 'data' / 'hand_landmarker.task')
    ap.add_argument('--trials', nargs='*', help='only these trial ids (default: all in the manifest)')
    ap.add_argument('--resume', action='store_true', help='skip trials whose npz already exists')
    ap.add_argument('--reassign', action='store_true',
                    help='reuse the MediaPipe detections saved in each npz and redo only the slot assignment')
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
    sha = check_model(args.model)
    params = DetectorParams()

    t0 = time.time()
    rows = []
    for i, r in enumerate(m.itertuples(), 1):
        npz = out / f'{r.trial_id}.npz'
        if args.reassign:
            with np.load(npz) as z:
                det = {k: z[k] for k in ('det_xyz', 'det_label', 'det_score', 'n_det')}
                det.update(width=int(z['width']), height=int(z['height']), fps_container=float(z['fps_container']))
            if len(det['n_det']) != r.n_frames:
                raise RuntimeError(f'{r.trial_id}: saved detections have {len(det["n_det"])} frames, '
                                   f'manifest says {r.n_frames}')
            asg = assign_hands(det['det_xyz'], det['det_label'], det['n_det'])
            np.savez_compressed(npz, trial_id=r.trial_id, **asg, **det)
        elif not (args.resume and npz.exists()):
            ts = time.time()
            det = detect_video(root / r.path, args.model, params)
            T = len(det['n_det'])
            if T != r.n_frames or det['width'] != r.width or det['height'] != r.height:
                raise RuntimeError(f'{r.trial_id}: {T} frames {det["width"]}x{det["height"]}, manifest says '
                                   f'{r.n_frames} frames {r.width}x{r.height}')
            asg = assign_hands(det['det_xyz'], det['det_label'], det['n_det'])
            np.savez_compressed(npz, trial_id=r.trial_id, **asg, **det)
            print(f'[{i}/{len(m)}] {r.trial_id}: {T} frames in {time.time() - ts:.1f} s', flush=True)
        rows.append(summary_row(r.trial_id, npz))

    s = pd.DataFrame(rows)
    summary_name = 'summary.csv' if not args.trials else 'summary_subset.csv'
    s.to_csv(out / summary_name, index=False)
    params_path = out / ('params.json' if not args.trials else 'params_subset.json')
    mode = 'reassign' if args.reassign else ('resume' if args.resume else 'full')
    detection_seconds = round(time.time() - t0, 1)
    if args.reassign and params_path.exists():              # keep the timing of the run that made the detections
        prev = json.load(open(params_path))
        detection_seconds = prev.get('detection_run_seconds', prev.get('run_seconds'))
    json.dump({'mode': mode, 'detection_run_seconds': detection_seconds,
               'detector': params.as_dict(), 'assignment': 'section 1.2 continuity rule, C11 option B',
               'model': str(args.model), 'model_sha256': sha, 'video_root': str(root),
               'manifest': str(manifest_path), 'n_trials': len(m), 'trials': args.trials or 'all',
               'python': platform.python_version(), 'mediapipe': mp.__version__, 'opencv': cv2.__version__,
               'numpy': np.__version__, 'platform': platform.platform(),
               'run_seconds': round(time.time() - t0, 1)},
              open(params_path, 'w'), indent=2)

    print(f'{len(s)} trials, {s.n_frames.sum()} frames -> {out}')
    for col in ('det_rate_left', 'det_rate_right', 'det_rate_both', 'det_rate_none'):
        q = s[col].quantile([0, 0.25, 0.5, 0.75, 1]).round(3).tolist()
        print(f'{col:15s} min/q25/median/q75/max = {q}')
    print('frames: two detections {}, swapped {}, reassigned {}, collision {}, differ from old rule {}'.format(
        *(int(s[c].sum()) for c in ('n_two_detections', 'n_swapped', 'n_reassigned', 'n_collision',
                                     'n_differ_from_old_rule'))))


if __name__ == '__main__':
    main()
