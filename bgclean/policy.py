"""The seven policies of S7 fitted on one set of training trials, and their predictions (method sections 4.5-4.6,
decisions CT9-1, CT9-2, CT9-3, CT6-2, CO1-1).

`fit_fold` fits everything of one fold on its training trials: s, f_rel pruning, robust z + PCA 8 (z_rel), posture
PCA 8 (z_post), a-wrist z-score -> 72-D state; the rel ordered segmentation and the equal-time T (both k), their
online HMMs on z_rel, run in-sample on the training trials -> S_t; then
    Direct-Linear        ridge on x
    Staged-T-Linear      ridge on [x, S_T, x (x) gamma_T]
    Staged-rel-Linear    ridge on [x, S_rel, x (x) gamma_rel]
    Direct-GMR           joint GMM on [PCA10(x), y]
    Staged-T-GMR         the Direct-GMR mixture with phase-modulated weights from gamma_T (CT9-3, kappa = 10)
    Staged-rel-GMR       the same with gamma_rel
    Direct-GB            gradient boosting on x
`predict` gives every model's prediction for one trial; `predict_state` the named models' predictions from the
state and the online posteriors, row by row, so the online console (glove_console/online.py) calls the same code one
frame at a time. Used by scripts/s7_models.py (leave one trial out) and glove_console/deploy.py (all trials of a
unit or a session); moved here from scripts/s7_models.py unchanged (O1).
"""

from __future__ import annotations

import numpy as np

from . import models as MD
from . import phases as PH
from .features import StateTransform

LEARNERS = ('Linear', 'GMR')
STRUCTURES = ('Direct', 'Staged-T', 'Staged-rel')
MODELS = [f'{s}-{r}' for r in LEARNERS for s in STRUCTURES] + ['Direct-GB']
PHASES = PH.PHASES


def phase_of(model: str) -> str | None:
    """'T' or 'rel' for a Staged model, None for a Direct one."""
    struct = model.rsplit('-', 1)[0]
    return struct.split('-', 1)[1] if struct.startswith('Staged-') else None


def fit_fold(train: list[dict], k: int) -> dict:
    """Everything fitted on the training trials of one fold. train: [{'none': {'parts', 'y', ...}}] (S8 layout)."""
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


def predict_state(fit: dict, x: np.ndarray, gam: dict, names=MODELS) -> dict:
    """Predictions of the named models from the state x (T, 72) and the online posteriors gam {phase: (T, k)}
    (only the phases of the named Staged models are needed). Rows are independent."""
    out, zp, terms = {}, None, None
    for name in names:
        learner, p = name.rsplit('-', 1)[1], phase_of(name)
        if learner == 'Linear':
            out[name] = fit['models'][name].predict(x if p is None else MD.interact(x, PH.stage_cols(gam[p])))
        elif learner == 'GMR':
            if terms is None:
                zp = fit['pca'].transform(x)
                terms = fit['gmr'].component_terms(zp)
            out[name] = fit['gmr'].predict(zp, None if p is None else MD.frame_weights(gam[p], fit['W'][p]),
                                           terms=terms)
        elif name == 'Direct-GB':
            out[name] = fit['gb'].predict(x)
        else:
            raise KeyError(f'unknown model {name}')
    return out


def predict(fit: dict, parts: dict) -> tuple[dict, dict, np.ndarray]:
    """Predictions of all models for one trial version, the online posteriors and z_rel."""
    f = fit['st'].transform(parts)
    x, z = f['x'], f['z_rel']
    gam = {p: fit['ph'].gate[p].proba(z) for p in PH.PHASES}
    return predict_state(fit, x, gam, MODELS), gam, z


def identity_check(fit: dict, parts: dict) -> float:
    """max |Staged-GMR with w_{k|j} = w_k - Direct-GMR| on one trial."""
    f = fit['st'].transform(parts)
    zp = fit['pca'].transform(f['x'])
    gam = fit['ph'].gate['rel'].proba(f['z_rel'])
    Wid = np.tile(fit['gmr'].weights, (fit['ph'].k, 1))
    a = fit['gmr'].predict(zp)
    b = fit['gmr'].predict(zp, MD.frame_weights(gam, Wid))
    return float(np.abs(a - b).max())
