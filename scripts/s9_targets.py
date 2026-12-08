"""S9 result two: target candidates per unit (method sections 3.6, 5.4; decisions CT11-1d, CT11-2). Methods in
bgclean/targets.py.

Per unit, on all its trials (original tempo, assisted-hand-detected frames): DBA alignment on the 6 static f_rel
features (s from all trials), consistency and roughness of the 5 candidates, noise ceiling (unfiltered candidates,
G = 0.1852) (CT11-2). The target stays y whatever the result (CT11-1b);
the paper says that y is best overall on consistency and smoothness and lists the table in the appendix (CT11-1d).

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s3/<trial>.npz (cand, cand_raw, det),
        <BG_OUT>/s8/<unit>.npz (original-tempo feature parts)
Output: <BG_OUT>/s9/targets/units.csv          unit x candidate: consistency, roughness, corr with opening, noise SD,
                                               target SD, R2_max (robust / plain)
        <BG_OUT>/s9/targets/aligned/<unit>.npz z-scored candidates of every trial on the DBA template axis (figure A),
                                               trial ids, template length
        p/tables/table2_target_candidates.csv  median over the 38 units per candidate; for consistency also the mean,
                                               the units where the candidate is highest and the units where y is more
                                               consistent than the candidate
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
from bgclean import features as F  # noqa: E402
from bgclean import preprocess as PP  # noqa: E402
from bgclean import targets as TG  # noqa: E402

G = PP.fb_ema_noise_gain()


def unit_job(row: dict) -> list[dict]:
    warnings.filterwarnings('ignore')
    out = C.step_dir('s9') / 'targets'
    unit, a, c = row['unit'], int(row['a_slot']), int(row['c_slot'])
    ids = DA.trial_ids(row)
    S3 = [DA.s3(t, ('cand', 'cand_raw', 'det')) for t in ids]
    Cn = [s['cand'][:, a] for s in S3]
    masks = [s['det'][:, a].astype(bool) for s in S3]
    n = len(ids)
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as z:
        assert [str(t) for t in z['trial_ids']] == ids
        parts = [{k: z[f't{i}_none_{k}'] for k in F.PART_KEYS} for i in range(n)]
        for i in range(n):
            assert np.array_equal(z[f't{i}_none_mask'], masks[i])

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

    # noise ceiling: unfiltered candidates
    Xraw = [s_['cand_raw'][:, a] for s_ in S3]
    dets = [s_['det'][:, a].astype(bool) for s_ in S3]

    rows = []
    for k, name in enumerate(TG.CANDS):
        nv, nv_plain = TG.noise_var([x[:, k] for x in Xraw], dets)
        vy = float(np.concatenate([x[m, k] for x, m in zip(Cn, masks)]).var())
        rows.append({'unit': unit, 'participant': row['participant'], 'task': row['task'], 'c_hand': row['c_hand'],
                     'candidate': name, 'consistency': float(cons[k]), 'roughness': float(rough[k]),
                     'corr_with_opening': float(corr[k]),
                     'noise_sd_raw': float(np.sqrt(nv)), 'noise_sd_target': float(np.sqrt(nv * G)),
                     'target_sd': float(np.sqrt(vy)), 'R2_ceiling': float(1 - nv * G / vy),
                     'R2_ceiling_nonrobust': float(1 - nv_plain * G / vy)})
    (out / 'aligned').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'aligned' / f'{unit}.npz', aligned=aligned.astype(np.float32), M=M,
                        trial_ids=np.array(ids), candidates=np.array(TG.CANDS))
    print(unit, 'done', flush=True)
    return rows


def table(df: pd.DataFrame) -> pd.DataFrame:
    """Median over units per candidate, plus, for consistency: the mean over units, the units where the candidate is
    the most consistent of the 5 and the units where y (thumb_fingers) is more consistent than the candidate."""
    cols = ['consistency', 'roughness', 'R2_ceiling', 'R2_ceiling_nonrobust', 'noise_sd_target', 'target_sd',
            'corr_with_opening']
    med = df.groupby('candidate')[cols].median().reindex(TG.CANDS)
    med.insert(0, 'n_units', df.groupby('candidate').unit.nunique().reindex(TG.CANDS))
    for col, mean_name, best_name, y_name in (('consistency', 'consistency_mean', 'units_highest_consistency',
                                               'units_y_more_consistent'),):
        med[mean_name] = df.groupby('candidate')[col].mean().reindex(TG.CANDS)
        best = df.loc[df.groupby('unit')[col].idxmax()].candidate.value_counts().reindex(TG.CANDS).fillna(0)
        med[best_name] = best.astype(int)
        w = df.pivot_table(index='unit', columns='candidate', values=col)
        med[y_name] = [int((w['thumb_fingers'] > w[c]).sum()) for c in TG.CANDS]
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
        df.to_csv(out / 'units.csv', index=False)
    med = table(df)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    med.round(6).to_csv(C.TABLES / 'table2_target_candidates.csv')  # 6 places: the LaTeX table rounds to 3 (no double rounding)
    json.dump({'candidates': list(TG.CANDS), 'align_features': list(TG.ALIGN), 'band': TG.BAND,
               'dba_iterations': TG.DBA_ITER, 'dba_tolerance': TG.DBA_TOL, 'noise_gain_G': G},
              open(out / 'params.json', 'w'), indent=2)
    pd.set_option('display.width', 200)
    print(med.round(3).to_string())


if __name__ == '__main__':
    main()
