"""S7: policies (method sections 4.5-4.6, decisions CT9-1, CT9-2, CT9-3).

Learners
    Linear  ridge on z-scored inputs; alpha from {0.1, 1, 10, 100, 1e3, 1e4} by grouped 5-fold CV over the
            training trials (pooled squared error). Direct: x (72); Staged: [x, S, x (x) gamma].
    GMR     PCA 10 of x (centred, not whitened) fitted on the training frames; inputs and target z-scored
            (SD + 1e-6); full-covariance GMM on [PCA10(x), y], K = min(6, floor(N / (D + 2))), reg_covar 1e-3,
            300 EM iterations, k-means init, random_state 0; prediction = conditional expectation.
            Staged-GMR (CT9-3) reuses the fold's Direct-GMR mixture and only changes the component weights:
                w_{k|j} = (sum_n gamma_n(j) r_nk + kappa w_k) / (sum_n gamma_n(j) + kappa), kappa = 10 frames,
                w_k(t) = sum_j gamma_t(j) w_{k|j},
            with r_nk the responsibilities of the training frames under the joint mixture (x and y) and gamma_n
            the in-sample online posteriors of the training frames.
    GB      HistGradientBoostingRegressor(150 iterations, learning rate 0.1, 15 leaves, L2 1.0, random_state 0);
            Direct only (CT9-2).
Copied in function from the old repository (a7bbdc8: analysis/paper_models.py, analysis/regressor_grid.GMR,
analysis/phase_regressors.ridge_alpha, Multifeature/regression._fit_joint_gmm / gmr_predict,
requests/R02/r02_analysisB.regressor); Staged-GMR is new (CT9-3).
"""

from __future__ import annotations

import numpy as np

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
GMR_PCA, GMR_COMP, GMR_REG = 10, 6, 1e-3
KAPPA = 10.0
W_EPS = 1e-9


def gb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0,
                                         random_state=0)


def interact(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    """[x, S, x (x) gamma] with gamma = S without its last column (psi)."""
    g = S[:, :-1]
    return np.hstack([x, S, (x[:, :, None] * g[:, None, :]).reshape(len(x), -1)])


def ridge_alpha(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Alpha with the smallest pooled squared error over GroupKFold(min(5, #trials)) of the training trials."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sse = {}
    for a in RIDGE_ALPHAS:
        sse[a] = 0.0
        for itr, iva in GroupKFold(min(5, len(np.unique(groups)))).split(X, y, groups):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X[itr], y[itr])
            sse[a] += float(((m.predict(X[iva]) - y[iva]) ** 2).sum())
    return min(sse, key=sse.get)


class Linear:
    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> 'Linear':
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.alpha = ridge_alpha(X, y, groups)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class GMR:
    """Joint GMM regression on already PCA-reduced inputs Z (N, D)."""

    def fit(self, Z: np.ndarray, y: np.ndarray) -> 'GMR':
        from sklearn.mixture import GaussianMixture
        self.zm, self.zs = Z.mean(0), Z.std(0) + 1e-6
        self.ym, self.ys = y.mean(), y.std() + 1e-6
        J = np.hstack([(Z - self.zm) / self.zs, ((y - self.ym) / self.ys)[:, None]])
        self.K = max(1, min(GMR_COMP, J.shape[0] // (J.shape[1] + 2)))
        self.gmm = GaussianMixture(self.K, covariance_type='full', reg_covar=GMR_REG, max_iter=300,
                                   random_state=0).fit(J)
        self.dx = Z.shape[1]
        self.weights = self.gmm.weights_
        return self

    def _zx(self, Z):
        return (np.asarray(Z, np.float64) - self.zm) / self.zs

    def component_terms(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """log N(z; mu_x^k, S_xx^k) (K, N) and the per-component conditional means (K, N), both in z units."""
        from scipy.stats import multivariate_normal
        X = self._zx(Z)
        mu, cov, dx = self.gmm.means_, self.gmm.covariances_, self.dx
        logn = np.stack([multivariate_normal.logpdf(X, mu[k, :dx], cov[k, :dx, :dx], allow_singular=True)
                         for k in range(self.K)]).reshape(self.K, len(X))
        cond = np.stack([mu[k, dx] + (X - mu[k, :dx]) @ np.linalg.solve(cov[k, :dx, :dx], cov[k, dx, :dx])
                         for k in range(self.K)])
        return logn, cond

    def predict(self, Z: np.ndarray, weights: np.ndarray | None = None, terms=None) -> np.ndarray:
        """E[y | z] with the global weights (Direct-GMR) or per-frame weights (N, K) (Staged-GMR)."""
        logn, cond = terms if terms is not None else self.component_terms(Z)
        logw = np.log((self.weights[:, None] if weights is None else weights.T) + W_EPS)
        logp = logn + logw
        logp = logp - logp.max(axis=0, keepdims=True)
        resp = np.exp(logp)
        resp /= resp.sum(axis=0, keepdims=True) + W_EPS
        return (resp * cond).sum(0) * self.ys + self.ym

    def responsibilities(self, Z: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(N, K) responsibilities of training frames under the joint mixture (inputs and target)."""
        J = np.hstack([self._zx(Z), ((y - self.ym) / self.ys)[:, None]])
        return self.gmm.predict_proba(J)


def phase_weights(resp: np.ndarray, gamma: np.ndarray, w: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    """(k, K) w_{k|j} = (sum_n gamma_n(j) r_nk + kappa w_k) / (sum_n gamma_n(j) + kappa)."""
    return (gamma.T @ resp + kappa * w[None]) / (gamma.sum(0)[:, None] + kappa)


def frame_weights(gamma: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(T, K) w_k(t) = sum_j gamma_t(j) w_{k|j}."""
    return gamma @ W
