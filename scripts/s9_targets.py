"""S9 result two: target candidates per unit (method sections 3.6, 5.4; decision C16). Methods in bgclean/targets.py.

Per unit, on all its trials (original tempo, assisted-hand-detected frames): PCA1 fitted, DBA alignment on the 6
static f_rel features (s from all trials), consistency and roughness of the 6 candidates, noise ceiling (unfiltered
candidates, G = 0.1852); then leave one trial out: Direct-GB on the fold's 72-D state (as S7) for each candidate,
PCA1 refitted on the training trials. Check: the thumb-fingers row reproduces the S7 Direct-GB R2 (same state,
learner and target).
C16: the target stays y whatever the result; the table only decides whether the paper keeps the target section
(y must have the highest median consistency).

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s3/<trial>.npz (cand, ang_off, cand_raw, ang_raw, det),
        <BG_OUT>/s8/<unit>.npz (original-tempo feature parts), <BG_OUT>/s7/units.csv (identity check)
Output: <BG_OUT>/s9/targets/units.csv          unit x candidate: consistency, roughness, corr with opening, PCA1
                                               variance, noise SD, target SD, R2_max (robust / plain), R2, R2 / R2_max
        <BG_OUT>/s9/targets/aligned/<unit>.npz z-scored candidates of every trial on the DBA template axis (figure A),
                                               trial ids, template length, PCA1 axis
        results/table2_target_candidates.csv   median over the 38 units per candidate, mean consistency, units where
                                               the candidate is the most consistent, units where y is more consistent
        <BG_OUT>/s9/targets/params.json

Run:  python scripts/s9_targets.py
      python scripts/s9_targets.py --table-only    (rebuild the table from units.csv)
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
from bgclean import evaluation as EV  # noqa: E402
from bgclean import features as F  # noqa: E402
from bgclean import models as MD  # noqa: E402
from bgclean import preprocess as PP  # noqa: E402
from bgclean import targets as TG  # noqa: E402

G = PP.fb_ema_noise_gain()


def unit_job(row: dict) -> list[dict]:
    warnings.filterwarnings('ignore')
    out = C.step_dir('s9') / 'targets'
    unit, a, c = row['unit'], int(row['a_slot']), int(row['c_slot'])
    ids = DA.trial_ids(row)
    S3 = [DA.s3(t, ('cand', 'ang_off', 'cand_raw', 'ang_raw', 'det')) for t in ids]
    cand5 = [s['cand'][:, a] for s in S3]
    ang = [s['ang_off'][:, a] for s in S3]
    masks = [s['det'][:, a].astype(bool) for s in S3]
    n = len(ids)
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as z:
        assert [str(t) for t in z['trial_ids']] == ids
        parts = [{k: z[f't{i}_none_{k}'] for k in F.PART_KEYS} for i in range(n)]
        for i in range(n):
            assert np.array_equal(z[f't{i}_none_mask'], masks[i])

    pca_all, pc1_var = TG.fit_pca1([g[m] for g, m in zip(ang, masks)], [x[m, 0] for x, m in zip(cand5, masks)])
    Cn = [TG.with_pca1(x, g, pca_all) for x, g in zip(cand5, ang)]

    # consistency and roughness: DBA on the static f_rel features
    s = F.scale(parts)
    idx = [F.REL_NAMES.index(k) for k in TG.ALIGN]
    R = [F.assemble(p, s)['f_rel'][:, idx] for p in parts]
    st = np.vstack(R)
    mu, sd = st.mean(0), st.std(0) + 1e-9
    paths, M = TG.dba([(r - mu) / sd for r in R])
    cm = np.vstack([x[m] for x, m in zip(Cn, masks)])
    cmu, csd = cm.mean(0), cm.std(0) + 1e-12
    Zc = [(x - cmu) / csd for x in Cn]
    aligned = np.stack([TG.onto(zz, pth, M, m) for zz, pth, m in zip(Zc, paths, masks)])
    cons = TG.consistency(aligned)
    rough = TG.roughness(Zc, masks)
    corr = np.corrcoef(cm.T)[0]

    # noise ceiling: unfiltered candidates (PCA1 with the unit's axis from the offline angles)
    Xraw = [TG.with_pca1(s_['cand_raw'][:, a], s_['ang_raw'][:, a], pca_all) for s_ in S3]
    dets = [s_['det'][:, a].astype(bool) for s_ in S3]

    # predictability: Direct-GB on the fold's 72-D state
    acc = {k: ([], []) for k in TG.CANDS}
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        stf = F.StateTransform().fit([parts[j] for j in tr])
        Xtr = np.vstack([stf.transform(parts[j])['x'] for j in tr])
        Xt = stf.transform(parts[i])['x']
        pca_i, _ = TG.fit_pca1([ang[j][masks[j]] for j in tr], [cand5[j][masks[j], 0] for j in tr])
        Ytr = np.vstack([TG.with_pca1(cand5[j], ang[j], pca_i) for j in tr])
        Yt = TG.with_pca1(cand5[i], ang[i], pca_i)
        for k, name in enumerate(TG.CANDS):
            yh = MD.gb().fit(Xtr, Ytr[:, k]).predict(Xt)
            acc[name][0].append(Yt[masks[i], k])
            acc[name][1].append(yh[masks[i]])

    rows = []
    for k, name in enumerate(TG.CANDS):
        y, yh = np.concatenate(acc[name][0]), np.concatenate(acc[name][1])
        r2, _ = EV.r2_rmse(y, yh)
        nv, nv_plain = TG.noise_var([x[:, k] for x in Xraw], dets)
        vy = float(np.concatenate([x[m, k] for x, m in zip(Cn, masks)]).var())
        rows.append({'unit': unit, 'participant': row['participant'], 'task': row['task'], 'c_hand': row['c_hand'],
                     'candidate': name, 'consistency': float(cons[k]), 'roughness': float(rough[k]),
                     'corr_with_opening': float(corr[k]), 'pc1_var': pc1_var,
                     'noise_sd_raw': float(np.sqrt(nv)), 'noise_sd_target': float(np.sqrt(nv * G)),
                     'target_sd': float(np.sqrt(vy)), 'R2_ceiling': float(1 - nv * G / vy),
                     'R2_ceiling_nonrobust': float(1 - nv_plain * G / vy), 'R2': r2})
    (out / 'aligned').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'aligned' / f'{unit}.npz', aligned=aligned.astype(np.float32), M=M,
                        trial_ids=np.array(ids), candidates=np.array(TG.CANDS), pca_axis=pca_all[1],
                        pca_mean=pca_all[0])
    print(unit, 'done', flush=True)
    return rows


def table(df: pd.DataFrame, diff: float) -> pd.DataFrame:
    """Median over units per candidate, plus the mean consistency, the units where the candidate has the highest
    consistency and the units where y (thumb_fingers) has a higher consistency than the candidate."""
    cols = ['consistency', 'R2', 'roughness', 'R2_ceiling', 'R2_ceiling_nonrobust', 'noise_sd_target', 'target_sd',
            'R2_share_of_ceiling', 'corr_with_opening']
    med = df.groupby('candidate')[cols].median().reindex(TG.CANDS)
    med.insert(0, 'n_units', df.groupby('candidate').unit.nunique().reindex(TG.CANDS))
    med['consistency_mean'] = df.groupby('candidate').consistency.mean().reindex(TG.CANDS)
    best = df.loc[df.groupby('unit').consistency.idxmax()].candidate.value_counts().reindex(TG.CANDS).fillna(0)
    med['units_highest_consistency'] = best.astype(int)
    w = df.pivot_table(index='unit', columns='candidate', values='consistency')
    med['units_y_more_consistent'] = [int((w['thumb_fingers'] > w[c]).sum()) for c in TG.CANDS]
    return med


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--units', nargs='*')
    ap.add_argument('--table-only', action='store_true', help='rebuild the table from existing units.csv')
    args = ap.parse_args()
    out = C.step_dir('s9') / 'targets'
    if args.table_only:
        df = pd.read_csv(out / 'units.csv')
    else:
        units = DA.units()
        if args.units:
            units = units[units.unit.isin(args.units)]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = [r for rs in ex.map(unit_job, units.to_dict('records')) for r in rs]
        df = pd.DataFrame(rows)
        df['R2_share_of_ceiling'] = df.R2 / df.R2_ceiling
        df.to_csv(out / 'units.csv', index=False)
    s7 = pd.read_csv(C.out_root() / 's7' / 'units.csv')
    gb = s7[(s7.model == 'Direct-GB') & (s7.tempo == 'none')].set_index('unit').R2
    tf = df[df.candidate == 'thumb_fingers'].set_index('unit').R2
    diff = float((tf - gb.reindex(tf.index)).abs().max())
    med = table(df, diff)
    res = C.REPO / 'results'
    res.mkdir(exist_ok=True)
    med.round(4).to_csv(res / 'table2_target_candidates.csv')
    json.dump({'candidates': list(TG.CANDS), 'align_features': list(TG.ALIGN), 'band': TG.BAND,
               'dba_iterations': TG.DBA_ITER, 'dba_tolerance': TG.DBA_TOL, 'noise_gain_G': G,
               'gb': 'as S7 Direct-GB', 'identity_thumb_fingers_vs_s7_direct_gb_maxdiff': diff},
              open(out / 'params.json', 'w'), indent=2)
    pd.set_option('display.width', 200)
    print(med.round(3).to_string())
    print('PCA1 variance, median', round(df.pc1_var.median(), 3), '; identity with S7 Direct-GB, max |diff|', diff)


if __name__ == '__main__':
    main()
