"""S9 result two: choice of the regression target (method sections 3.6 and 5.4, decision CT11-1a).

Six candidates of the assisted hand, oriented so that larger = more open: opening, thumb-fingers (= y),
thumb-index, four-finger (- mean MCP/PIP bend of index..little), total bend (- sum of the 15 bends), and PCA1 of the
15 joint angles (sign: positive correlation with opening; fitted on detected frames).
Per unit (frames with the assisted hand undetected are left out of every statistic):
    consistency  DBA alignment of all trials on 6 static f_rel features (z-scored on all frames of the unit; the
                 candidates are not used): DTW with Euclidean frame distance and a Sakoe-Chiba band of 0.2 in
                 normalised time; the template starts at the medoid trial (smallest total DTW cost) and is the mean
                 of the frames aligned to each template frame; stop when the total cost improves by less than
                 1e-4 (relative) or after 20 iterations. Each candidate (z-scored on the unit's detected frames) is
                 mapped onto the template axis (frames aligned to the same template frame averaged);
                 C = 1 - mean (a_nm - a_.m)^2 / mean (a_nm - a_..)^2 over all (n, m) with a value
    roughness    mean squared difference of consecutive detected frames of the z-scored candidate
    ceiling      R2_max = 1 - G sigma_noise^2 / sigma_y^2 with sigma_noise^2 = (1.4826 MAD(d))^2 / 1.5,
                 d_t = x_t - (x_{t-1} + x_{t+1}) / 2 of the unfiltered candidate where the three frames are detected,
                 G = 0.1852 (forward-backward EMA on white noise, analytic), sigma_y^2 the variance of the offline
                 candidate over the scored frames
    R2           Direct-GB from the 72-D state, leave one trial out, original tempo, scored frames pooled; PCA1
                 refitted on the training trials
Copied in function from the old repository (a7bbdc8: analysis/target_candidates.py candidates, fit_pca1, dtw, dba,
onto; analysis/target_ceiling.py); the DTW recursion is computed row by row with a cumulative minimum instead of the
old double loop (same recursion).
"""

from __future__ import annotations

import numpy as np

CANDS = ('opening', 'thumb_fingers', 'thumb_index', 'four_finger', 'total_bend', 'PCA1')
ALIGN = ('wrist_dist', 'rel_x', 'rel_y', 'rel_z', 'cos_palm', 'cos_index')
BAND = 0.2
DBA_ITER, DBA_TOL = 20, 1e-4


def fit_pca1(ang_list: list[np.ndarray], open_list: list[np.ndarray]) -> tuple[tuple, float]:
    """(mean, axis) of the first principal component of the joint angles, sign positive with opening; explained
    variance share."""
    from sklearn.decomposition import PCA
    A = np.vstack(ang_list)
    p = PCA(1).fit(A)
    axis = p.components_[0]
    if np.corrcoef((A - p.mean_) @ axis, np.concatenate(open_list))[0, 1] < 0:
        axis = -axis
    return (p.mean_, axis), float(p.explained_variance_ratio_[0])


def with_pca1(cand5: np.ndarray, ang: np.ndarray, pca: tuple) -> np.ndarray:
    """(T, 6): the five stored candidates and PCA1 = (angles - mean) . axis."""
    return np.column_stack([cand5, (ang - pca[0]) @ pca[1]])


def dtw(A: np.ndarray, B: np.ndarray, band: float = BAND) -> tuple[list, float]:
    """DTW path [(i, j), ...] and total cost of A (N, d) against B (M, d); Euclidean frame distance, steps
    (1,1), (1,0), (0,1), Sakoe-Chiba band |i/(N-1) - j/(M-1)| <= band."""
    N, M = len(A), len(B)
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    jn = np.arange(M) / (M - 1)
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, N + 1):
        ok = np.abs((i - 1) / (N - 1) - jn) <= band
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        lo, hi = idx[0] + 1, idx[-1] + 1                     # columns of D (1-based) inside the band
        c = C[i - 1, lo - 1:hi]
        t = c + np.minimum(D[i - 1, lo - 1:hi], D[i - 1, lo:hi + 1])    # diagonal and vertical predecessors
        S = np.cumsum(c)
        # D[i, j] = min(t_j, c_j + D[i, j-1]) with D[i, lo-1] = inf  ->  S_j + min_{k<=j} (t_k - S_k)
        with np.errstate(invalid='ignore'):
            D[i, lo:hi + 1] = S + np.minimum.accumulate(t - S)
    path, i, j = [], N, M
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return path[::-1], float(D[N, M])


def dtw_reference(A: np.ndarray, B: np.ndarray, band: float = BAND) -> tuple[list, float]:
    """The old double-loop DTW (for the test)."""
    N, M = len(A), len(B)
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    ii, jj = np.meshgrid(np.arange(N) / (N - 1), np.arange(M) / (M - 1), indexing='ij')
    C[np.abs(ii - jj) > band] = np.inf
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            if C[i - 1, j - 1] < np.inf:
                D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    path, i, j = [], N, M
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return path[::-1], float(D[N, M])


def dba(Z: list[np.ndarray]) -> tuple[list, int]:
    """Group-wise alignment of the trials Z (each (T_n, d)): DTW paths onto the final template and its length M."""
    n = len(Z)
    cost = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            cost[a, b] = cost[b, a] = dtw(Z[a], Z[b])[1]
    tmpl = Z[int(np.argmin(cost.sum(1)))].copy()
    prev = np.inf
    for _ in range(DBA_ITER):
        res = [dtw(z, tmpl) for z in Z]
        tot = sum(c for _, c in res)
        new, cnt = np.zeros_like(tmpl), np.zeros(len(tmpl))
        for z, (pth, _) in zip(Z, res):
            for i, j in pth:
                new[j] += z[i]
                cnt[j] += 1
        tmpl = new / cnt[:, None]
        if prev - tot < DBA_TOL * prev:
            break
        prev = tot
    return [dtw(z, tmpl)[0] for z in Z], len(tmpl)


def onto(x: np.ndarray, path: list, M: int, valid: np.ndarray) -> np.ndarray:
    """x (T, ...) on the template axis (M, ...): mean of the valid frames aligned to each template frame, NaN else."""
    out = np.full((M,) + x.shape[1:], np.nan)
    acc = {}
    for i, j in path:
        if valid[i]:
            acc.setdefault(j, []).append(i)
    for j, ii in acc.items():
        out[j] = x[ii].mean(0)
    return out


def consistency(aligned: np.ndarray) -> np.ndarray:
    """C per candidate from aligned (n, M, K)."""
    with np.errstate(all='ignore'):
        tmpl = np.nanmean(aligned, axis=0, keepdims=True)
        resid = np.nanmean((aligned - tmpl) ** 2, axis=(0, 1))
        total = np.nanmean((aligned - np.nanmean(aligned, axis=(0, 1), keepdims=True)) ** 2, axis=(0, 1))
    return 1 - resid / total


def roughness(Zc: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    """Mean squared difference of consecutive detected frames per candidate (z units)."""
    d2 = np.vstack([np.diff(z, axis=0)[m[1:] & m[:-1]] ** 2 for z, m in zip(Zc, masks)])
    return d2.mean(0)


def noise_var(x_list: list[np.ndarray], det_list: list[np.ndarray]) -> tuple[float, float]:
    """Robust and plain white-noise variance of one unfiltered candidate from the second difference."""
    d2 = []
    for x, det in zip(x_list, det_list):
        ok = det[1:-1] & det[:-2] & det[2:]
        v = x[1:-1] - 0.5 * (x[:-2] + x[2:])
        d2.append(v[ok & np.isfinite(v)])
    d2 = np.concatenate(d2)
    return float((1.4826 * np.median(np.abs(d2 - np.median(d2)))) ** 2 / 1.5), float(d2.var() / 1.5)
