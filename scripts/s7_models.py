"""S7: leave-one-trial-out evaluation of the six main models and Direct-GB (method sections 4.5-4.6, 5.1-5.2,
decisions CT9-1, CT9-2, CT9-3, CT6-2).

Per unit, k = k_rel (S6). In each fold, on the training trials only: s, f_rel pruning, robust z + PCA 8 (z_rel),
posture PCA 8 (z_post), a-wrist z-score -> 72-D state; rel ordered segmentation and equal-time T (both k_rel), their
online HMMs on z_rel, run in-sample on the training trials -> S_t; then
    Direct-Linear        ridge on x
    Staged-T-Linear      ridge on [x, S_T, x (x) gamma_T]
    Staged-rel-Linear    ridge on [x, S_rel, x (x) gamma_rel]
    Direct-GMR           joint GMM on [PCA10(x), y]
    Staged-T-GMR         the Direct-GMR mixture with phase-modulated weights from gamma_T (CT9-3, kappa = 10)
    Staged-rel-GMR       the same with gamma_rel
    Direct-GB            gradient boosting on x
The held-out trial is predicted at the four tempos (S8 cache) and scored on frames with the assisted hand
detected; scored frames of all held-out trials are pooled per unit, model and tempo.
Check in every fold: Staged-GMR with w_{k|j} = w_k reproduces Direct-GMR (`gmr_identity_maxdiff`).

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s6/k.csv, <BG_OUT>/s8/<unit>.npz
Output: <BG_OUT>/s7/units.csv            unit x model x tempo: R2, RMSE, scored frames (Direct-LSTM rows from
                                         lstm_units.csv merged in when scripts/s7_lstm.py has run)
        <BG_OUT>/s7/folds.csv            per fold: s, k, kept f_rel columns, ridge alphas, GMR K, EM convergence,
                                         identity check
        <BG_OUT>/s7/pred/<unit>.npz      per held-out trial and tempo: y, mask, predictions, gamma_T, gamma_rel;
                                         original tempo also the offline rel / T labels of the trial
        <BG_OUT>/s7/params.json

Run:  python scripts/s7_models.py                 (all units; per-unit results are reused if present)
      python scripts/s7_models.py --units p3_bp_cL --force
"""

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')          # one thread per worker (HistGradientBoosting uses OpenMP)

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
from bgclean import models as MD  # noqa: E402
from bgclean import phases as PH  # noqa: E402
from bgclean.features import PART_KEYS, StateTransform  # noqa: E402

LEARNERS = ('Linear', 'GMR')
STRUCTURES = ('Direct', 'Staged-T', 'Staged-rel')
MODELS = [f'{s}-{r}' for r in LEARNERS for s in STRUCTURES] + ['Direct-GB']


def load_unit(unit: str) -> list[dict]:
    """Per trial: {tempo: {'parts', 'y', 'mask'}} from the S8 cache."""
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as z:
        ids = [str(t) for t in z['trial_ids']]
        trials = []
        for i, tid in enumerate(ids):
            tr = {'trial_id': tid}
            for w in EV.TEMPOS:
                tr[w] = {'parts': {k: z[f't{i}_{w}_{k}'] for k in PART_KEYS}, 'y': z[f't{i}_{w}_y'],
                         'mask': z[f't{i}_{w}_mask']}
            trials.append(tr)
    return trials


def fit_fold(train: list[dict], k: int) -> dict:
    """Everything fitted on the training trials of one fold."""
    from sklearn.decomposition import PCA
    parts = [t['none']['parts'] for t in train]
    st = StateTransform().fit(parts)
    tf = [st.transform(p) for p in parts]
    X = [f['x'] for f in tf]
    Z = [f['z_rel'] for f in tf]
    ph = PH.Phases().fit(Z, k)
    gam = {p: [ph.gate[p].proba(z) for z in Z] for p in PH.PHASES}
    y = np.concatenate([t['none']['y'] for t in train])
    groups = np.concatenate([np.full(len(t['none']['y']), j) for j, t in enumerate(train)])
    Xc = np.vstack(X)
    m = {'Direct-Linear': MD.Linear().fit(Xc, y, groups)}
    for p in PH.PHASES:
        S = [PH.stage_cols(g) for g in gam[p]]
        m[f'Staged-{p}-Linear'] = MD.Linear().fit(np.vstack([MD.interact(x, s) for x, s in zip(X, S)]), y, groups)
    pca = PCA(MD.GMR_PCA).fit(Xc)
    Zp = pca.transform(Xc)
    gmr = MD.GMR().fit(Zp, y)
    resp = gmr.responsibilities(Zp, y)
    W = {p: MD.phase_weights(resp, np.vstack(gam[p]), gmr.weights) for p in PH.PHASES}
    gbm = MD.gb().fit(Xc, y)
    return {'st': st, 'ph': ph, 'models': m, 'pca': pca, 'gmr': gmr, 'W': W, 'gb': gbm,
            'meta': {'s': st.s, 'k': k, 'f_rel_kept': len(st.keep), 'gmr_K': gmr.K,
                     'gmr_converged': bool(gmr.gmm.converged_), 'gmr_n_iter': int(gmr.gmm.n_iter_),
                     **{f'alpha_{name}': mod.alpha for name, mod in m.items()}}}


def predict(fit: dict, parts: dict) -> tuple[dict, dict, np.ndarray]:
    """Predictions of all models for one trial version, the online posteriors and z_rel."""
    f = fit['st'].transform(parts)
    x, z = f['x'], f['z_rel']
    gam = {p: fit['ph'].gate[p].proba(z) for p in PH.PHASES}
    pred = {'Direct-Linear': fit['models']['Direct-Linear'].predict(x)}
    for p in PH.PHASES:
        pred[f'Staged-{p}-Linear'] = fit['models'][f'Staged-{p}-Linear'].predict(MD.interact(x, PH.stage_cols(gam[p])))
    zp = fit['pca'].transform(x)
    terms = fit['gmr'].component_terms(zp)
    pred['Direct-GMR'] = fit['gmr'].predict(zp, terms=terms)
    for p in PH.PHASES:
        pred[f'Staged-{p}-GMR'] = fit['gmr'].predict(zp, MD.frame_weights(gam[p], fit['W'][p]), terms=terms)
    pred['Direct-GB'] = fit['gb'].predict(x)
    return pred, gam, z


def identity_check(fit: dict, parts: dict) -> float:
    """max |Staged-GMR with w_{k|j} = w_k - Direct-GMR| on one trial."""
    f = fit['st'].transform(parts)
    zp = fit['pca'].transform(f['x'])
    gam = fit['ph'].gate['rel'].proba(f['z_rel'])
    Wid = np.tile(fit['gmr'].weights, (fit['ph'].k, 1))
    a = fit['gmr'].predict(zp)
    b = fit['gmr'].predict(zp, MD.frame_weights(gam, Wid))
    return float(np.abs(a - b).max())


def run_unit(row: dict, force: bool = False) -> str:
    warnings.filterwarnings('ignore')
    unit = row['unit']
    out = C.step_dir('s7')
    done = out / 'units' / f'{unit}.csv'
    if done.exists() and not force:
        return unit
    k = int(pd.read_csv(C.out_root() / 's6' / 'k.csv').set_index('unit').loc[unit, 'k_rel'])
    trials = load_unit(unit)
    acc = {(mname, w): ([], []) for mname in MODELS for w in EV.TEMPOS}
    folds, store = [], {}
    for i, test in enumerate(trials):
        fit = fit_fold([t for j, t in enumerate(trials) if j != i], k)
        meta = {'unit': unit, 'fold': i, 'trial_id': test['trial_id'], **fit['meta'],
                'gmr_identity_maxdiff': identity_check(fit, test['none']['parts'])}
        folds.append(meta)
        for w in EV.TEMPOS:
            v = test[w]
            pred, gam, z = predict(fit, v['parts'])
            mk = v['mask']
            for mname in MODELS:
                acc[(mname, w)][0].append(v['y'][mk])
                acc[(mname, w)][1].append(pred[mname][mk])
            key = f'{test["trial_id"]}_{w}'
            store[f'{key}_y'], store[f'{key}_mask'] = v['y'].astype(np.float32), mk
            for mname in MODELS:
                store[f'{key}_pred_{mname}'] = pred[mname].astype(np.float32)
            for p in PH.PHASES:
                store[f'{key}_gamma_{p}'] = gam[p].astype(np.float32)
            if w == 'none':
                for p, lab in fit['ph'].offline_labels(z).items():
                    store[f'{key}_offline_{p}'] = lab.astype(np.int8)
    rows = []
    for (mname, w), (ys, yh) in acc.items():
        y, yhat = np.concatenate(ys), np.concatenate(yh)
        r2, rmse = EV.r2_rmse(y, yhat)
        rows.append({'unit': unit, 'participant': row['participant'], 'task': row['task'], 'c_hand': row['c_hand'],
                     'model': mname, 'tempo': w, 'n_frames': len(y), 'R2': r2, 'RMSE': rmse})
    (out / 'pred').mkdir(parents=True, exist_ok=True)
    (out / 'units').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'pred' / f'{unit}.npz', trial_ids=np.array([t['trial_id'] for t in trials]), k=k,
                        **store)
    pd.DataFrame(folds).to_csv(out / 'units' / f'{unit}_folds.csv', index=False)
    pd.DataFrame(rows).to_csv(done, index=False)
    return unit


def summary(out: Path) -> pd.DataFrame:
    units = sorted(f for f in (out / 'units').glob('*.csv') if not f.stem.endswith('_folds'))
    df = pd.concat([pd.read_csv(f) for f in units], ignore_index=True)
    lstm = out / 'lstm_units.csv'                       # Direct-LSTM (scripts/s7_lstm.py), if already run
    full = pd.concat([df, pd.read_csv(lstm)], ignore_index=True) if lstm.exists() else df
    full.to_csv(out / 'units.csv', index=False)
    folds = pd.concat([pd.read_csv(f) for f in sorted((out / 'units').glob('*_folds.csv'))], ignore_index=True)
    folds.to_csv(out / 'folds.csv', index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--units', nargs='*')
    ap.add_argument('--force', action='store_true', help='recompute units whose results exist')
    args = ap.parse_args()
    units = DA.units()
    if args.units:
        units = units[units.unit.isin(args.units)]
    out = C.step_dir('s7')
    with ProcessPoolExecutor(args.workers) as ex:
        for u in ex.map(run_unit, units.to_dict('records'), [args.force] * len(units)):
            print(u, 'done', flush=True)
    json.dump({'models': MODELS, 'ridge_alphas': list(MD.RIDGE_ALPHAS), 'gmr': {'pca': MD.GMR_PCA,
               'max_components': MD.GMR_COMP, 'reg_covar': MD.GMR_REG, 'max_iter': 300, 'random_state': 0},
               'staged_gmr': {'kappa': MD.KAPPA, 'responsibilities': 'joint mixture, inputs and target'},
               'gb': 'HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, '
                     'l2_regularization=1.0, random_state=0)', 'tempos': list(EV.TEMPOS),
               'mask': 'assisted hand detected (warped detection > 1 - 1e-9)'},
              open(out / 'params.json', 'w'), indent=2)
    df = summary(out)
    pd.set_option('display.width', 200)
    for met in ('R2', 'RMSE'):
        med = df.pivot_table(index='model', columns='tempo', values=met, aggfunc='median').reindex(MODELS)
        print(f'\n{met}, median over {df.unit.nunique()} units')
        print(med[list(EV.TEMPOS)].round(3).to_string())


if __name__ == '__main__':
    main()
