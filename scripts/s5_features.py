"""S5: cache the s-independent feature parts of every kept trial for both choices of c, and check the fold
transforms once per unit on all its trials (method sections 3.2-3.5, decisions CT7-1, CT6-1, CT6-2).

Input:  <BG_OUT>/s3/<trial_id>.npz (causal keypoints P, width), <BG_OUT>/s2/trials.csv, units.csv
Output: <BG_OUT>/s5/<trial_id>.npz   for c in {0 (left), 1 (right)}: c<c>_<key> for key in features.PART_KEYS
                                     (post (T,30), rel_raw (T,16), rel_free (T,6), dot, nc, na (T,), a_wrist (T,2),
                                     hand_len (T,), seq_raw (T,68); seq_raw of c = 0 is mirrored, x -> W - x)
        <BG_OUT>/s5/unit_check.csv   per unit, transforms fitted once on all trials: s, kept f_rel columns, the
                                     dropped ones, explained variance of the PCA 8 of f_rel and of the posture,
                                     palm side of the fingertips in the c hand frame (mirroring check)
        <BG_OUT>/s5/params.json

Run:  python scripts/s5_features.py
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
from bgclean import features as F  # noqa: E402


def cache_trial(trial_id: str) -> str:
    with np.load(C.out_root() / 's3' / f'{trial_id}.npz') as z:
        P, W = z['P'], int(z['width'])
    out = {}
    for c in (0, 1):
        parts = F.trial_parts(P, c, W)
        out.update({f'c{c}_{k}': parts[k] for k in F.PART_KEYS})
    np.savez_compressed(C.step_dir('s5') / f'{trial_id}.npz', trial_id=trial_id, **out)
    return trial_id


def load_parts(trial_id: str, c: int) -> dict:
    with np.load(C.out_root() / 's5' / f'{trial_id}.npz') as z:
        return {k: z[f'c{c}_{k}'] for k in F.PART_KEYS}


def check_unit(row: dict) -> dict:
    u = pd.Series(row)
    parts = [load_parts(t, u.c_slot) for t in u.trials.split(';')]
    st = F.StateTransform().fit(parts)
    x = st.transform(parts[0])['x']
    seq = np.vstack([p['seq_raw'] for p in parts])
    # fingertips 8, 12, 16 in the c hand frame, z component (palm side): mirroring flips it, so after mirroring the
    # cL units it has the same sign as in the cR units
    tips_z = float(np.median(seq[:, [23, 35, 47]]))
    return {'unit': u.unit, 'n_trials': len(parts), 's': st.s, 'f_rel_kept': len(st.keep),
            'f_rel_dropped': ';'.join(F.REL_NAMES[j] for j in range(len(F.REL_NAMES)) if j not in st.keep),
            'z_rel_explained': float(st.rel.explained.sum()), 'z_post_explained': float(st.post.pca.explained_variance_ratio_.sum()),
            'state_dim': x.shape[1], 'tips_z_in_c_frame': tips_z}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--skip-cache', action='store_true', help='reuse the cached parts, redo only the unit check')
    args = ap.parse_args()
    trials = pd.read_csv(C.out_root() / 's2' / 'trials.csv')
    units = pd.read_csv(C.out_root() / 's2' / 'units.csv')
    ids = trials[trials.kept].trial_id.tolist()
    out = C.step_dir('s5')
    with ProcessPoolExecutor(args.workers) as ex:
        if not args.skip_cache:
            list(ex.map(cache_trial, ids, chunksize=4))
        rows = list(ex.map(check_unit, units.to_dict('records')))
    chk = pd.DataFrame(rows)
    chk.to_csv(out / 'unit_check.csv', index=False)
    json.dump({'n_trials': len(ids), 'post_names': F.POST_NAMES, 'rel_names': F.REL_NAMES, 'lags': F.LAGS,
               'ema_taus_s': F.EMA_TAUS, 'n_pca': F.N_PCA, 'prune_abs_r': 0.9, 'robust_clip': 5.0,
               'mirror': 'q(t) of units with c = left hand (slot 0) mirrored x -> W - x',
               'numpy': np.__version__}, open(out / 'params.json', 'w'), indent=2)
    print(chk.round(3).to_string(index=False))
    print('f_rel kept', chk.f_rel_kept.min(), '-', chk.f_rel_kept.max(), '; z_rel explained median',
          round(chk.z_rel_explained.median(), 3), '; z_post explained median', round(chk.z_post_explained.median(), 3))


if __name__ == '__main__':
    main()
