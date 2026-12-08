"""S5: features, state and the LSTM sequence (method sections 3.2-3.5, decisions CT7-1, CT6-1, CT6-2).

Per trial and per choice of the contralateral hand c (slot 0 = left, 1 = right), from the causal keypoints p(t):
    post   (30)  c hand posture: 15 joint angles, 5 finger flexion sums, wrist image position (pixels), 4 grip
                 apertures, opening, palm normal                                     -> z-score -> PCA 8 = z_post
    a_wrist (2)  assisted-hand wrist image position (pixels)                         -> z-score      = x_wr
    f_rel  (24)  relation of the c hand and the a wrist: 12 static + 12 dynamic      -> pruning, robust z,
                                                                                        PCA 8         = z_rel
    q      (68)  LSTM input: c landmarks in the c hand frame (60), both wrists' image position and velocity (8),
                 divided by s; units with c = left hand are mirrored first (x -> W - x)
State x_t = H[z_post, x_wr, z_rel] with H = [x(t), x(t - 3), x(t - 6), E_1s[x](t)] (18 x 4 = 72).
Distances and velocities in f_rel and q are divided by the scale s (median c hand length of the fold's training
trials), so a trial is stored as s-independent parts (`trial_parts`, cached by scripts/s5_features.py) and
assembled for a given s (`assemble`). Fold transforms (`StateTransform`) are fitted on training trials only.
Copied in function from the old repository (a7bbdc8: analysis/paper_data.py, analysis/paper_models.py,
requests/R02/r02_features.py, r02_data.Prep, r02_analysisB.history), not imported; F1 dynamics and z1 are gone (CT7-1).
"""

from __future__ import annotations

import numpy as np

from . import hand as H
from . import preprocess as PP

EPS = 1e-8
POST_NAMES = ([f'angle_{f}_{k}' for f in range(5) for k in range(3)] + [f'flex_{f}' for f in range(5)]
              + ['wrist_x', 'wrist_y'] + [f'aperture_0{i}' for i in (1, 2, 3, 4)] + ['opening']
              + [f'palm_normal_{a}' for a in 'xyz'])
REL_NAMES = (['wrist_dist', 'rel_x', 'rel_y', 'rel_z'] + [f'tip{i}_to_a_wrist' for i in range(5)]
             + ['palm_to_a_wrist', 'cos_palm', 'cos_index', 'approach_speed', 'rel_v_x', 'rel_v_y', 'rel_v_z',
                'vel_dir_cos', 'log_speed_ratio', 'rel_phase_sin', 'rel_phase_cos', 'xcorr_peak', 'xcorr_lag',
                'nearest_tip_rate', 'wrist_dist_acc'])
LAGS = (0, 3, 6)
EMA_TAUS = (1.0,)
N_PCA = 8


# ---------------------------------------------------------------------------
# causal helpers of f_rel (3.2)
# ---------------------------------------------------------------------------

def running_z(x: np.ndarray) -> np.ndarray:
    """Expanding-window z-score; the SD floor (0.2 x median of the past SDs) uses past frames only."""
    n = np.arange(1, len(x) + 1)
    m = np.cumsum(x) / n
    sd = np.sqrt(np.maximum(np.cumsum(x ** 2) / n - m ** 2, 0))
    floor = 0.2 * np.array([np.median(sd[:t + 1]) for t in range(len(sd))]) + EPS
    return (x - m) / np.maximum(sd, floor)


def causal_phase(u: np.ndarray) -> np.ndarray:
    """Phase in the causal phase plane (z-scored value, z-scored rate)."""
    return np.arctan2(running_z(PP.ddt(u)), running_z(u))


def causal_xcorr(a: np.ndarray, b: np.ndarray, win: int = 30, max_lag: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Peak Pearson correlation of a(tau) and b(tau - L) over the past `win` frames, L in -max_lag..max_lag, and its
    lag in seconds; lags with < 5 samples or zero SD are skipped; peak = lag = 0 for t < max_lag + 5."""
    T = len(a)
    peak, lag = np.zeros(T), np.zeros(T)
    for t in range(max_lag + 5, T):
        lo = max(0, t - win + 1)
        best, bl = -2.0, 0
        for L in range(-max_lag, max_lag + 1):
            i0, i1 = lo + max(L, 0), t + 1 + min(L, 0)
            if i1 - i0 < 5:
                continue
            xa, xb = a[i0:i1], b[i0 - L:i1 - L]
            sa, sb = xa.std(), xb.std()
            if sa < EPS or sb < EPS:
                continue
            r = float(((xa - xa.mean()) * (xb - xb.mean())).mean() / (sa * sb))
            if r > best:
                best, bl = r, L
        peak[t] = max(best, 0.0) if best > -2 else 0.0
        lag[t] = bl / PP.FPS
    return peak, lag


# ---------------------------------------------------------------------------
# per trial, independent of s
# ---------------------------------------------------------------------------

def mirror_x(P: np.ndarray, width: int) -> np.ndarray:
    """Horizontal mirror of pixel keypoints: x -> W - x (both hands)."""
    M = np.array(P, np.float64, copy=True)
    M[..., 0] = width - M[..., 0]
    return M


def sequence_raw(P: np.ndarray, c: int) -> np.ndarray:
    """q(t) before the division by s: c landmarks 1..20 relative to the c wrist in the c hand frame (60), the
    image position of both wrists (4) and their image-plane velocity (4)."""
    Pc, w = P[:, c], P[:, 1 - c, 0]
    rel = Pc[:, 1:] - Pc[:, :1]
    return np.hstack([np.einsum('tij,tkj->tki', H.hand_frame(Pc), rel).reshape(len(P), -1), Pc[:, 0, :2], w[:, :2],
                      H.plane(PP.ddt(Pc[:, 0]))[:, :2], H.plane(PP.ddt(w))[:, :2]])


def trial_parts(P: np.ndarray, c: int, width: int) -> dict:
    """s-independent parts of one trial's causal keypoints P (T, 2, 21, 3) with c = slot of the contralateral hand.
    Columns that are divided by s are kept separately (`rel_raw`, `seq_raw`, speeds)."""
    Pc, Pa = P[:, c], P[:, 1 - c]
    ang = H.joint_angles(Pc)
    flex = ang.reshape(len(P), 5, 3).sum(2)
    rel = Pc - Pc[:, :1]
    ell = np.maximum(H.palm_size(Pc), EPS)
    aperture = np.linalg.norm(rel[:, [8, 12, 16, 20]] - rel[:, [4]], axis=-1) / ell[:, None]
    n_c = H.palm_normal(Pc)
    post = np.column_stack([ang, flex, Pc[:, 0, :2], aperture, H.opening(Pc), n_c])           # (T, 30)

    R = H.hand_frame(Pc)
    w = Pa[:, 0]
    delta = H.plane(w - Pc[:, 0])
    d = np.linalg.norm(delta, axis=1)
    r = np.einsum('tij,tj->ti', R, delta)
    tips = np.linalg.norm(H.plane(w[:, None] - Pc[:, H.TIPS]), axis=-1)
    to_c = H.plane(w - Pc[:, H.PALM].mean(1))
    to_5 = H.plane(w - Pc[:, 5])
    v_c, v_a = H.plane(PP.ddt(Pc[:, 0])), H.plane(PP.ddt(w))
    nc, na = np.linalg.norm(v_c, axis=1), np.linalg.norm(v_a, axis=1)
    u_c = np.linalg.norm(H.plane(Pc[:, 0] - PP.ema_tau(Pc[:, 0], 1.0)), axis=1)
    u_a = np.linalg.norm(H.plane(w - PP.ema_tau(w, 1.0)), axis=1)
    dphi = causal_phase(u_c) - causal_phase(u_a)
    peak, lag = causal_xcorr(nc, na)
    rel_raw = np.column_stack([d, r, tips, np.linalg.norm(to_c, axis=1), PP.ddt(d), PP.ddt(r), PP.ddt(tips.min(1)),
                               PP.ddt(PP.ddt(d))])                                            # (T, 16), / s
    rel_free = np.column_stack([(n_c * H.unit(to_c)).sum(1), (H.unit(Pc[:, 8] - Pc[:, 5]) * H.unit(to_5)).sum(1),
                                np.sin(dphi), np.cos(dphi), peak, lag])                       # (T, 6)
    seq = sequence_raw(mirror_x(P, width) if c == 0 else P, c)
    return {'post': post, 'rel_raw': rel_raw, 'rel_free': rel_free, 'dot': (v_c * v_a).sum(1), 'nc': nc, 'na': na,
            'a_wrist': w[:, :2].copy(), 'hand_len': H.hand_length(Pc), 'seq_raw': seq}


PART_KEYS = ('post', 'rel_raw', 'rel_free', 'dot', 'nc', 'na', 'a_wrist', 'hand_len', 'seq_raw')


def scale(parts_list: list[dict]) -> float:
    """s = median c hand length over all frames of the given (training) trials."""
    return float(np.median(np.concatenate([p['hand_len'] for p in parts_list])))


def assemble(parts: dict, s: float) -> dict:
    """f_rel (24, REL_NAMES order), post (30), a_wrist (2) and q (68) for scale s."""
    rr = parts['rel_raw'] / s
    nc, na = parts['nc'] / s, parts['na'] / s
    cos_v = (parts['dot'] / s ** 2) / (nc * na + 1e-3)
    ratio = np.log((nc + 0.05) / (na + 0.05))
    f_rel = np.column_stack([rr[:, 0:10], parts['rel_free'][:, 0:2], rr[:, 10:14], cos_v, ratio,
                             parts['rel_free'][:, 2:6], rr[:, 14:16]])
    return {'f_rel': f_rel, 'post': parts['post'], 'a_wrist': parts['a_wrist'], 'q': parts['seq_raw'] / s}


# ---------------------------------------------------------------------------
# fold transforms (3.3, 3.4)
# ---------------------------------------------------------------------------

def prune_redundant(X_list: list[np.ndarray], thr: float = 0.9) -> list[int]:
    """Drop columns with SD < 1e-8, then scan in column order and drop a column whose |r| with an already kept
    column exceeds thr. Returns the kept column indices."""
    X = np.vstack(X_list)
    sd = X.std(0)
    keep: list[int] = []
    Z = np.zeros_like(X)
    ok = sd >= EPS
    Z[:, ok] = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]
    for j in range(X.shape[1]):
        if not ok[j]:
            continue
        if keep and np.max(np.abs(Z[:, keep].T @ Z[:, j]) / len(X)) > thr:
            continue
        keep.append(j)
    return keep


class RobustPCA:
    """Robust z-score (median, IQR / 1.349; columns with a scale < 1e-8 use SD + 1e-8), clip +-5, PCA to d
    (centred, not whitened). As the old r02_data.Prep."""

    def __init__(self, d: int = N_PCA, clip: float = 5.0):
        self.d, self.clip = d, clip

    def fit(self, X_list: list[np.ndarray]) -> 'RobustPCA':
        from sklearn.decomposition import PCA
        X = np.vstack(X_list)
        self.med = np.median(X, 0)
        q = np.percentile(X, [25, 75], axis=0)
        self.sc = (q[1] - q[0]) / 1.349
        small = self.sc < 1e-8
        self.sc[small] = X.std(0)[small] + 1e-8
        Z = self._z(X)
        self.pca = PCA(self.d).fit(Z) if Z.shape[1] > self.d else None
        return self

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.med) / self.sc, -self.clip, self.clip)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self._z(X)
        return self.pca.transform(Z) if self.pca is not None else Z

    @property
    def explained(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_ if self.pca is not None else np.array([])


class PosturePCA:
    """z-score (SD < 1e-8 -> 1) -> PCA 8 of the 30 c-hand posture columns: z_post."""

    def fit(self, X_list: list[np.ndarray]) -> 'PosturePCA':
        from sklearn.decomposition import PCA
        X = np.vstack(X_list)
        self.m, self.s = X.mean(0), X.std(0)
        self.s[self.s < 1e-8] = 1.0
        self.pca = PCA(N_PCA).fit((X - self.m) / self.s)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform((X - self.m) / self.s)


def history(x: np.ndarray, lags=LAGS, taus=EMA_TAUS) -> np.ndarray:
    """H[x](t) = [x(t), x(max(t - 3, 0)), x(max(t - 6, 0)), E_1s[x](t)]."""
    T = len(x)
    return np.hstack([x[np.maximum(np.arange(T) - L, 0)] for L in lags] + [PP.ema_tau(x, tau) for tau in taus])


class StateTransform:
    """Everything of 3.2-3.4 that is fitted on a fold's training trials: s, f_rel pruning + robust z + PCA 8,
    posture z-score + PCA 8, a-wrist z-score. `transform` gives z_rel (8), z_post (8), x_wr (2) and x (72)."""

    def fit(self, parts_list: list[dict]) -> 'StateTransform':
        self.s = scale(parts_list)
        A = [assemble(p, self.s) for p in parts_list]
        self.keep = prune_redundant([a['f_rel'] for a in A])
        self.rel = RobustPCA().fit([a['f_rel'][:, self.keep] for a in A])
        self.post = PosturePCA().fit([a['post'] for a in A])
        W = np.vstack([a['a_wrist'] for a in A])
        self.wm, self.ws = W.mean(0), W.std(0) + 1e-9
        return self

    def base(self, parts: dict) -> dict:
        """z_rel, z_post, x_wr and b = [z_post, x_wr, z_rel] (18) before the history. Every row depends only on the
        same row of the parts, so the online policy calls this one frame at a time (glove_console/online.py)."""
        a = assemble(parts, self.s)
        z_rel = self.rel.transform(a['f_rel'][:, self.keep])
        z_post = self.post.transform(a['post'])
        x_wr = (a['a_wrist'] - self.wm) / self.ws
        return {'z_rel': z_rel, 'z_post': z_post, 'x_wr': x_wr, 'b': np.hstack([z_post, x_wr, z_rel])}

    def transform(self, parts: dict) -> dict:
        out = self.base(parts)
        out['x'] = history(out.pop('b'))
        return out
