"""S9 result one: segmentation comparison rel vs T (method section 5.3; decisions C08, C17).

Per unit, on all its trials (original tempo): s, f_rel pruning and robust z + PCA 8 fitted on all trials -> z_rel;
rel = ordered segmentation of [z_rel, phi] with k = k_rel (S6), labels decoded per trial; T = equal-time bins with
the same k. Per unit:
    AMI         AMI(rel, T) per trial, mean over the unit's trials
    eta2        share of the variance of y explained by the segment means, on the scored frames (assisted hand
                detected) of each trial with at least 30 scored frames, mean over trials: rel, and the equal-time
                bins with the same number of segments as rel has in that trial (T)
    tracking    share of a held-out trial's frames where the online gate's most likely stage equals the trial's
                offline label (leave one trial out, original tempo, all frames), mean over trials: the Staged-rel
                gate vs the rel labels and the Staged-T gate vs the T bins; read from S7 (out/s7/pred)
Copied in function from the old repository (a7bbdc8: analysis/paper_segmentation.py eta2, uniform, tracking).

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s5/<trial>.npz, <BG_OUT>/s6/k.csv, <BG_OUT>/s8/<unit>.npz (y, mask),
        <BG_OUT>/s7/pred/<unit>.npz
Output: <BG_OUT>/s9/segmentation/units.csv         per unit: k, AMI, eta2 rel / T, tracking rel / T
        <BG_OUT>/s9/segmentation/labels/<unit>.npz rel and T labels, y and mask of every trial (figure B)
        results/table3_segmentation.csv            median over units and units with rel > T
        <BG_OUT>/s9/segmentation/params.json

Run:  python scripts/s9_segmentation.py
"""

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import data as DA  # noqa: E402
from bgclean import phases as PH  # noqa: E402
from bgclean.features import StateTransform  # noqa: E402

MIN_FRAMES = 30


def eta2(y: np.ndarray, lab: np.ndarray) -> float:
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - sum(((y[lab == s] - y[lab == s].mean()) ** 2).sum() for s in np.unique(lab)) / sst)


def tracking(unit: str) -> dict:
    """Mean over held-out trials of the share of frames with argmax gamma = offline label, per phase definition."""
    with np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz') as z:
        acc = {p: [float((z[f'{t}_none_gamma_{p}'].argmax(1) == z[f'{t}_none_offline_{p}']).mean())
                   for t in z['trial_ids']] for p in PH.PHASES}
    return {f'track_{p}': float(np.mean(v)) for p, v in acc.items()}


def unit_job(row: dict) -> dict:
    from sklearn.metrics import adjusted_mutual_info_score as ami
    warnings.filterwarnings('ignore')
    unit = row['unit']
    out = C.step_dir('s9') / 'segmentation'
    k = int(pd.read_csv(C.out_root() / 's6' / 'k.csv').set_index('unit').loc[unit, 'k_rel'])
    ids = DA.trial_ids(row)
    parts = [DA.parts(t, row['c_slot']) for t in ids]
    st = StateTransform().fit(parts)
    Z = [st.transform(p)['z_rel'] for p in parts]
    X = PH.add_time(Z)
    rel = PH.fit_ordered(X, k).label(X)
    T = [PH.time_bins(len(z), k) for z in Z]
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as zz:
        assert [str(t) for t in zz['trial_ids']] == ids
        ys = [zz[f't{i}_none_y'] for i in range(len(ids))]
        ms = [zz[f't{i}_none_mask'] for i in range(len(ids))]
    e_rel, e_T = [], []
    for y, m, lr in zip(ys, ms, rel):
        if m.sum() < MIN_FRAMES:
            continue
        lr = np.asarray(lr)
        e_rel.append(eta2(y[m], lr[m]))
        e_T.append(eta2(y[m], PH.time_bins(len(y), len(np.unique(lr)))[m]))
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'labels' / f'{unit}.npz', trial_ids=np.array(ids), k=k,
                        **{f'{t}_rel': np.asarray(r, np.int8) for t, r in zip(ids, rel)},
                        **{f'{t}_T': np.asarray(b, np.int8) for t, b in zip(ids, T)},
                        **{f'{t}_y': y.astype(np.float32) for t, y in zip(ids, ys)},
                        **{f'{t}_mask': m for t, m in zip(ids, ms)})
    return {'unit': unit, 'participant': row['participant'], 'task': row['task'], 'c_hand': row['c_hand'], 'k': k,
            'n_trials': len(ids), 'n_trials_eta': len(e_rel),
            'segments_rel_mean': float(np.mean([len(np.unique(r)) for r in rel])),
            'AMI_rel_T': float(np.mean([ami(a, b) for a, b in zip(rel, T)])),
            'eta2_rel': float(np.mean(e_rel)), 'eta2_T': float(np.mean(e_T)), **tracking(unit)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    out = C.step_dir('s9') / 'segmentation'
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(unit_job, DA.units().to_dict('records'))))
    df.to_csv(out / 'units.csv', index=False)
    cols = ['AMI_rel_T', 'eta2_rel', 'eta2_T', 'track_rel', 'track_T']
    tab = pd.DataFrame({'median': df[cols].median(), 'q25': df[cols].quantile(0.25), 'q75': df[cols].quantile(0.75)})
    tab.loc['units_eta2_rel_gt_T', 'median'] = int((df.eta2_rel > df.eta2_T).sum())
    tab.loc['units_track_rel_gt_T', 'median'] = int((df.track_rel > df.track_T).sum())
    for kk, n in df.k.value_counts().sort_index().items():
        tab.loc[f'units_k{kk}', 'median'] = int(n)
    tab.loc['n_units', 'median'] = len(df)
    res = C.REPO / 'results'
    res.mkdir(exist_ok=True)
    tab.round(6).to_csv(res / 'table3_segmentation.csv', index_label='quantity')  # 6 places: no double rounding in the LaTeX table
    json.dump({'k': 'k_rel from out/s6/k.csv', 'min_scored_frames_eta2': MIN_FRAMES,
               'eta2_T': 'equal-time bins with the number of rel segments present in the trial',
               'tracking': 'S7 leave-one-trial-out gates, original tempo, all frames'},
              open(out / 'params.json', 'w'), indent=2)
    print(tab.round(3).to_string())


if __name__ == '__main__':
    main()
