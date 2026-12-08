"""S3 / S4: per-trial preprocessing and target (method sections 2.1-2.6, 3.6).

For every kept trial (S2) and both hands: pixel coordinates, detection indicator, causal keypoints p(t) (inputs),
offline keypoints p_off(t) (target only), the target y and the other target candidates from p_off, and the same
candidates from the unfiltered pixel coordinates (for the noise ceiling, T11). Slot 0 = anatomical left hand,
slot 1 = right hand (CT2-1b); a unit picks which slot is c.

Input:  <BG_OUT>/s1/<trial_id>.npz (raw, detected, width, height), <BG_OUT>/s2/trials.csv (kept trials)
Output: <BG_OUT>/s3/<trial_id>.npz
            pix      (T,2,21,3) float64  pixel coordinates (x W, y H, z W), 0 = undetected
            det      (T,2) bool          detection indicator d
            P        (T,2,21,3) float64  causal keypoints (fill -> trailing Hampel -> EMA 0.5)
            P_off    (T,2,21,3) float64  offline keypoints (interpolate -> centred Hampel -> forward-backward EMA)
            y        (T,2) float64       target: thumb-to-fingers distance / palm size, from P_off
            cand     (T,2,5) float64     candidates from P_off: opening, thumb_fingers (= y), thumb_index,
                                         four_finger, total_bend
            ang_off  (T,2,15) float64    joint angles from P_off (for the PCA1 candidate, fitted per unit)
            cand_raw (T,2,5), ang_raw (T,2,15)  the same from the unfiltered pixels, NaN where undetected
            width, height, trial_id
        <BG_OUT>/s3/summary.csv, params.json

Run:  python scripts/s3_preprocess.py
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import hand as H  # noqa: E402
from bgclean import preprocess as PP  # noqa: E402


def process(trial_id: str) -> dict:
    with np.load(C.out_root() / 's1' / f'{trial_id}.npz') as z:
        raw, det, W, Ht = z['raw'], z['detected'], int(z['width']), int(z['height'])
    if not np.array_equal(det, PP.detection(raw)):
        raise RuntimeError(f'{trial_id}: detected and non-zero raw disagree')
    pix = PP.to_pixels(raw, W, Ht)
    P = PP.causal_preprocess(pix, det)
    P_off = PP.offline_keypoints(pix, det)
    T = len(pix)
    ang_off, cand, ang_raw, cand_raw = (np.zeros((T, 2, n)) for n in (15, 5, 15, 5))
    for h in (0, 1):
        ang_off[:, h] = H.joint_angles(P_off[:, h])
        cand[:, h] = H.candidates(P_off[:, h], ang_off[:, h])
        with np.errstate(all='ignore'):
            ang_raw[:, h] = H.joint_angles(pix[:, h])
            cand_raw[:, h] = H.candidates(pix[:, h], ang_raw[:, h])
        ang_raw[~det[:, h], h] = np.nan
        cand_raw[~det[:, h], h] = np.nan
    y = cand[:, :, H.CANDIDATES.index(H.TARGET)]
    np.savez_compressed(C.step_dir('s3') / f'{trial_id}.npz', trial_id=trial_id, pix=pix, det=det, P=P, P_off=P_off,
                        y=y, cand=cand, ang_off=ang_off, cand_raw=cand_raw, ang_raw=ang_raw, width=W, height=Ht)
    row = {'trial_id': trial_id, 'n_frames': T}
    for h, name in ((0, 'L'), (1, 'R')):
        m = det[:, h]
        row.update({f'det_{name}': m.mean(), f'y_{name}_min': y[m, h].min() if m.any() else np.nan,
                    f'y_{name}_median': np.median(y[m, h]) if m.any() else np.nan,
                    f'y_{name}_max': y[m, h].max() if m.any() else np.nan})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    trials = pd.read_csv(C.out_root() / 's2' / 'trials.csv')
    ids = trials[trials.kept].trial_id.tolist()
    out = C.step_dir('s3')
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(process, ids, chunksize=4))
    s = pd.DataFrame(rows)
    s.to_csv(out / 'summary.csv', index=False)
    json.dump({'input_s1': str(C.out_root() / 's1'), 'trials': str(C.out_root() / 's2' / 'trials.csv'),
               'n_trials': len(ids), 'fps': PP.FPS,
               'causal': {'fill': 'hold last detected frame; before the first detection take that frame',
                          'hampel_trailing_window': PP.HAMPEL_TRAIL, 'hampel_nsig': PP.HAMPEL_NSIG,
                          'ema_alpha': PP.EMA_ALPHA, 'sg_window': PP.SG_WINDOW, 'sg_order': PP.SG_ORDER,
                          'sg_coeffs': PP.sg_coeffs().round(6).tolist()},
               'offline': {'fill': 'linear interpolation, edges hold the nearest detected frame',
                           'hampel_half_window': PP.HAMPEL_HALF, 'hampel_nsig': PP.HAMPEL_NSIG,
                           'fb_ema_alpha': PP.EMA_ALPHA, 'fb_ema_noise_gain': PP.fb_ema_noise_gain()},
               'candidates': list(H.CANDIDATES), 'target': H.TARGET, 'slots': {'0': 'left hand', '1': 'right hand'},
               'numpy': np.__version__}, open(out / 'params.json', 'w'), indent=2)
    print(f'{len(s)} trials -> {out}')
    print(s.describe().round(3).to_string())


if __name__ == '__main__':
    main()
