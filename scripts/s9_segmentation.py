"""S9 result one: segmentation comparison rel vs T (method section 5.3; decisions CT12-1, CT12-2a, CT12-2b).

Per unit, on all its trials (original tempo): s, f_rel pruning and robust z + PCA 8 fitted on all trials -> z_rel;
rel = ordered segmentation of [z_rel, phi] with k = k_rel (S6), labels decoded per trial; T = equal-time bins with
the same k. Per unit:
    AMI         AMI(rel, T) per trial, mean over the unit's trials
    tracking    share of a held-out trial's frames where the online gate's most likely stage equals the trial's
                offline label (leave one trial out, original tempo, all frames), mean over trials: the Staged-rel
                gate vs the rel labels and the Staged-T gate vs the T bins; read from S7 (out/s7/pred)
Copied in function from the old repository (a7bbdc8: analysis/paper_segmentation.py uniform, tracking).
eta2 of y per segmentation is no longer computed (CT12-2b, T12.a): only AMI and online tracking are compared.

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s5/<trial>.npz, <BG_OUT>/s6/k.csv, <BG_OUT>/s8/<unit>.npz (y, mask),
        <BG_OUT>/s7/pred/<unit>.npz
Output: <BG_OUT>/s9/segmentation/units.csv         per unit: k, AMI, tracking rel / T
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
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'labels' / f'{unit}.npz', trial_ids=np.array(ids), k=k,
                        **{f'{t}_rel': np.asarray(r, np.int8) for t, r in zip(ids, rel)},
                        **{f'{t}_T': np.asarray(b, np.int8) for t, b in zip(ids, T)},
                        **{f'{t}_y': y.astype(np.float32) for t, y in zip(ids, ys)},
                        **{f'{t}_mask': m for t, m in zip(ids, ms)})
    return {'unit': unit, 'participant': row['participant'], 'task': row['task'], 'c_hand': row['c_hand'], 'k': k,
            'n_trials': len(ids),
            'segments_rel_mean': float(np.mean([len(np.unique(r)) for r in rel])),
            'AMI_rel_T': float(np.mean([ami(a, b) for a, b in zip(rel, T)])), **tracking(unit)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    out = C.step_dir('s9') / 'segmentation'
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(unit_job, DA.units().to_dict('records'))))
    df.to_csv(out / 'units.csv', index=False)
    cols = ['AMI_rel_T', 'track_rel', 'track_T']
    tab = pd.DataFrame({'median': df[cols].median(), 'q25': df[cols].quantile(0.25), 'q75': df[cols].quantile(0.75)})
    tab.loc['units_track_rel_gt_T', 'median'] = int((df.track_rel > df.track_T).sum())
    for kk, n in df.k.value_counts().sort_index().items():
        tab.loc[f'units_k{kk}', 'median'] = int(n)
    tab.loc['n_units', 'median'] = len(df)
    res = C.REPO / 'results'
    res.mkdir(exist_ok=True)
    tab.round(6).to_csv(res / 'table3_segmentation.csv', index_label='quantity')  # 6 places: no double rounding in the LaTeX table
    json.dump({'k': 'k_rel from out/s6/k.csv', 'T': 'equal-time bins with k = k_rel',
               'tracking': 'S7 leave-one-trial-out gates, original tempo, all frames'},
              open(out / 'params.json', 'w'), indent=2)
    print(tab.round(3).to_string())


if __name__ == '__main__':
    main()
