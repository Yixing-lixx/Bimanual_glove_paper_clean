"""S6: phases (method sections 4.2-4.4, decisions CT7-1, CT6-2).

Two phase definitions, both with k = k_rel and the same online estimator input z_rel:
    rel  ordered segmentation of [z_rel, phi] (left-to-right HMM with diagonal Gaussian emissions, fitted by
         segmental k-means on the training trials; phi = normalised time, standardised as a uniform variable)
    T    equal-time bins s(t) = floor(t k / T), no fitting
k_rel is chosen once per unit on all its trials: K = 2..6, 5 random trial folds (seed 0), held-out NLL per frame
under ordered Viterbi decoding, knee of the curve (Kneedle).
Online: a left-to-right HMM with full-covariance Gaussian emissions on z_rel, fitted by counting on the teacher
labels (no iterations), forward filtering only; output S_t = [gamma_t(1..k), psi_t].
Copied in function from the old repository (a7bbdc8: Multifeature/ordered_segmentation.py,
Multifeature/cross_hand_test.py OrderedHMMGate, requests/R02/r02_data.time_bins, r02_analysisB.stage_cols).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VAR_FLOOR = 1e-2
MIN_RUN = 8
K_RANGE = range(2, 7)
N_FOLDS = 5
SEED = 0


def add_time(Z_list: list[np.ndarray], w: float = 1.0) -> list[np.ndarray]:
    """Append phi(t) = (t / (T - 1) - 0.5) / sqrt(1 / 12) (the weight w only switches it on: per-state diagonal
    variances make the cost invariant to its scale)."""
    out = []
    for x in Z_list:
        phi = (np.linspace(0, 1, len(x)) - 0.5) / np.sqrt(1 / 12)
        out.append(np.hstack([x, w * phi[:, None]]))
    return out


def time_bins(T: int, k: int) -> np.ndarray:
    """Equal-time labels floor(t k / T)."""
    return np.minimum((np.arange(T) * k) // T, k - 1)


def emission_cost(X: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """(T, K) per-frame negative log-likelihood under each diagonal Gaussian state."""
    d = X[:, None, :] - mu[None]
    return 0.5 * ((d ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(-1)


def ordered_viterbi(cost_list: list[np.ndarray]) -> list[np.ndarray]:
    """Minimum-cost non-decreasing state path of every trial (may start in any state and skip states; ties
    stay in the current state). Batched over trials."""
    N = len(cost_list)
    K = cost_list[0].shape[1]
    lens = np.array([c.shape[0] for c in cost_list])
    Tm = lens.max()
    em = np.zeros((N, Tm, K))
    for i, c in enumerate(cost_list):
        em[i, :len(c)] = c
    back = np.zeros((Tm, N, K), dtype=np.int16)
    delta = em[:, 0].copy()
    back[0] = np.arange(K)
    ks = np.arange(K)
    for t in range(1, Tm):
        pre_val = np.full((N, K), np.inf)
        pre_arg = np.zeros((N, K), dtype=np.int16)
        run_val = delta[:, 0].copy()
        run_arg = np.zeros(N, dtype=np.int16)
        for k in range(1, K):
            pre_val[:, k] = run_val
            pre_arg[:, k] = run_arg
            better = delta[:, k] < run_val
            run_val = np.where(better, delta[:, k], run_val)
            run_arg = np.where(better, k, run_arg)
        stay = delta <= pre_val
        new = np.where(stay, delta, pre_val) + em[:, t]
        bp = np.where(stay, ks[None], pre_arg)
        active = (t < lens)[:, None]
        delta = np.where(active, new, delta)
        back[t] = np.where(active, bp, ks[None])
    state = delta.argmin(1)
    path = np.zeros((N, Tm), dtype=int)
    path[:, -1] = state
    for t in range(Tm - 1, 0, -1):
        state = back[t, np.arange(N), state]
        path[:, t - 1] = state
    return [path[i, :lens[i]] for i in range(N)]


def merge_short_runs(lab: np.ndarray, min_len: int = MIN_RUN) -> np.ndarray:
    """Runs shorter than min_len join the previous run (a leading run joins the next one)."""
    lab = lab.copy()
    while True:
        b = np.flatnonzero(np.diff(lab)) + 1
        starts, ends = np.r_[0, b], np.r_[b, len(lab)]
        short = [(s, e) for s, e in zip(starts, ends) if e - s < min_len]
        if not short or len(starts) == 1:
            return lab
        s, e = short[0]
        lab[s:e] = lab[s - 1] if s > 0 else lab[e]


@dataclass
class OrderedModel:
    mu: np.ndarray
    var: np.ndarray

    def cost(self, X_list):
        return [emission_cost(x, self.mu, self.var) for x in X_list]

    def label(self, X_list, min_len: int = MIN_RUN) -> list[np.ndarray]:
        return [merge_short_runs(lab, min_len) for lab in ordered_viterbi(self.cost(X_list))]

    def nll_per_frame(self, X_list) -> float:
        costs = self.cost(X_list)
        paths = ordered_viterbi(costs)
        return float(sum(c[np.arange(len(p)), p].sum() for c, p in zip(costs, paths)) / sum(len(p) for p in paths))


def _fit_params(X_list, lab_list, K, prev=None) -> OrderedModel:
    X, lab = np.vstack(X_list), np.concatenate(lab_list)
    D = X.shape[1]
    mu = np.zeros((K, D)) if prev is None else prev.mu.copy()
    var = np.ones((K, D)) if prev is None else prev.var.copy()
    for k in range(K):
        m = lab == k
        if m.sum() >= 2:
            mu[k] = X[m].mean(0)
            var[k] = np.maximum(X[m].var(0), VAR_FLOOR)
    return OrderedModel(mu, var)


def fit_ordered(X_list: list[np.ndarray], K: int, n_iter: int = 20) -> OrderedModel:
    """Segmental k-means: equal-time start, refit, ordered Viterbi, until the labels stop changing (<= n_iter)."""
    lab = [time_bins(len(x), K) for x in X_list]
    model = _fit_params(X_list, lab, K)
    for _ in range(n_iter):
        new = ordered_viterbi(model.cost(X_list))
        if all(np.array_equal(a, b) for a, b in zip(new, lab)):
            break
        lab = new
        model = _fit_params(X_list, lab, K, prev=model)
    return model


def knee(curve: dict) -> int:
    """Kneedle: x = (K - K_min) / (K_max - K_min), y = min-max normalised NLL, k = argmax (1 - x) - y."""
    ks = np.array(sorted(curve))
    y = np.array([curve[k][0] for k in ks])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    return int(ks[np.argmax((1 - x) - y)])


def select_k(X_list: list[np.ndarray], k_range=K_RANGE, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """Held-out NLL per frame for each K (mean and SE over trial folds) and the knee."""
    n = len(X_list)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), min(n_folds, n))
    curve = {}
    for K in k_range:
        scores = []
        for f in folds:
            fs = set(f.tolist())
            tr = [X_list[i] for i in range(n) if i not in fs]
            scores.append(fit_ordered(tr, K).nll_per_frame([X_list[i] for i in f]))
        curve[K] = (float(np.mean(scores)), float(np.std(scores) / np.sqrt(len(scores))))
    return {'k': knee(curve), 'curve': curve}


class OnlineHMM:
    """Causal left-to-right HMM fitted on teacher labels (4.4): full-covariance Gaussian emissions (+1e-3 I;
    states with <= D + 2 frames use the pooled mean and covariance), add-one transition counts, add-one initial
    frequencies; forward filtering only."""

    def fit(self, X_list: list[np.ndarray], lab_list: list[np.ndarray], K: int) -> 'OnlineHMM':
        self.K = K
        X, lab = np.vstack(X_list), np.concatenate(lab_list)
        D = X.shape[1]
        self.mu = np.zeros((K, D))
        self.cov = np.tile(np.eye(D), (K, 1, 1))
        g_mu, g_cov = X.mean(0), np.cov(X.T) + 1e-3 * np.eye(D)
        for k in range(K):
            m = lab == k
            if m.sum() > D + 2:
                self.mu[k], self.cov[k] = X[m].mean(0), np.cov(X[m].T) + 1e-3 * np.eye(D)
            else:
                self.mu[k], self.cov[k] = g_mu, g_cov
        stay, move = np.ones(K), np.ones((K, K))
        for seq in lab_list:
            for a, b in zip(seq[:-1], seq[1:]):
                if a == b:
                    stay[a] += 1
                elif b > a:
                    move[a, b] += 1
        A = np.zeros((K, K))
        for i in range(K):
            later = np.arange(i + 1, K)
            if len(later):
                p_stay = stay[i] / (stay[i] + move[i, later].sum() - len(later) + 1)
                A[i, i] = p_stay
                A[i, later] = (1 - p_stay) * move[i, later] / move[i, later].sum()
            else:
                A[i, i] = 1.0
        self.A = A
        self.logA = np.log(A + 1e-12)
        first = np.bincount([seq[0] for seq in lab_list], minlength=K) + 1.0
        self.logpi = np.log(first / first.sum())
        return self

    def log_emission(self, X: np.ndarray) -> np.ndarray:
        """(T, K) log N(z_t; mu_k, Sigma_k); also for a single row (scipy returns a scalar then)."""
        from scipy.stats import multivariate_normal
        return np.stack([np.atleast_1d(multivariate_normal.logpdf(X, self.mu[k], self.cov[k], allow_singular=True))
                         for k in range(self.K)], axis=1)

    def forward(self, prev: np.ndarray | None, logb: np.ndarray) -> np.ndarray:
        """One step of the forward filter: log gamma_t (K,) from log gamma_{t-1} (None at the trial start) and the
        log emissions of frame t. `proba` and the online policy (glove_console/online.py) both use it."""
        from scipy.special import logsumexp
        la = self.logpi + logb if prev is None else logsumexp(prev[:, None] + self.logA, axis=0) + logb
        return la - logsumexp(la)

    def proba(self, X: np.ndarray) -> np.ndarray:
        """(T, K) filtered posteriors gamma_t; reset at the start of every trial."""
        logB = self.log_emission(X)
        out = np.zeros_like(logB)
        out[0] = self.forward(None, logB[0])
        for t in range(1, len(X)):
            out[t] = self.forward(out[t - 1], logB[t])
        return np.exp(out)


def stage_cols(gamma: np.ndarray) -> np.ndarray:
    """S_t = [gamma_t(1..k), psi_t] with psi_t = sum_j (j - 1) / (k - 1) gamma_t(j)."""
    k = gamma.shape[1]
    return np.hstack([gamma, (gamma @ (np.arange(k) / max(k - 1, 1)))[:, None]])


PHASES = ('T', 'rel')


class Phases:
    """Offline teacher labels on the training trials (rel: ordered segmentation of [z_rel, phi]; T: equal-time
    bins), both with k = k_rel, and their online estimators on z_rel."""

    def fit(self, Z_list: list[np.ndarray], k: int) -> 'Phases':
        self.k = k
        X = add_time(Z_list)
        self.seg = fit_ordered(X, k)
        self.train_labels = {'rel': self.seg.label(X), 'T': [time_bins(len(z), k) for z in Z_list]}
        self.gate = {p: OnlineHMM().fit(Z_list, self.train_labels[p], k) for p in PHASES}
        return self

    def gamma(self, z: np.ndarray) -> dict:
        return {p: self.gate[p].proba(z) for p in PHASES}

    def offline_labels(self, z: np.ndarray) -> dict:
        """Offline labels of one trial (decoded with its duration; analysis and figures only, never an input)."""
        return {'rel': self.seg.label(add_time([z]))[0], 'T': time_bins(len(z), self.k)}
