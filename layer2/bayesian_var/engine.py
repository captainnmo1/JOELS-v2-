"""
FlightPnL v2.0 — Layer 2 | Bayesian VAR (Vector Autoregression)

Multi-variate time series model for revenue, cost, and load factor
with Minnesota prior for regularisation.

Use cases:
  - Joint forecasting of RASK, CASK, fuel price
  - Impulse response: how does a fuel price shock propagate to CASK and margins?
  - Variance decomposition: what fraction of EBIT variance is due to demand vs cost?
  - Scenario analysis: stress RASK by -20%, what happens to EBIT over 12 periods?
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class BVARResult:
    model_name:     str  = "BayesianVAR"
    n_obs:          int  = 0
    n_vars:         int  = 0
    n_lags:         int  = 2
    var_names:      List[str]  = field(default_factory=list)
    coef_matrix:    Optional[np.ndarray] = None   # (n_vars, n_vars*n_lags+1)
    sigma:          Optional[np.ndarray] = None   # residual covariance
    fitted:         Optional[np.ndarray] = None
    residuals:      Optional[np.ndarray] = None
    aic:            float = 0.0
    irf:            Dict[str, np.ndarray] = field(default_factory=dict)   # impulse responses
    fevd:           Dict[str, float] = field(default_factory=dict)        # forecast error variance decomp
    forecasts:      Optional[np.ndarray] = None   # (h, n_vars)
    alerts:         List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "n_obs": self.n_obs,
            "n_vars": self.n_vars,
            "n_lags": self.n_lags,
            "var_names": self.var_names,
            "aic": round(self.aic, 2),
            "fevd_summary": {k: round(v, 4) for k, v in self.fevd.items()},
            "alerts": self.alerts,
        }


class BayesianVAR:
    """
    Bayesian VAR with Minnesota prior.

    Minnesota prior shrinks coefficients toward:
      - Own first lag: λ₁ (random-walk-like)
      - Own higher lags: decay as 1/lag^λ₃
      - Cross-variable lags: shrink by λ₂ relative to own

    Parameters
    ----------
    n_lags  : int    — number of lags
    lambda1 : float  — overall tightness (smaller = more shrinkage)
    lambda2 : float  — cross-variable shrinkage relative to own
    lambda3 : float  — lag decay
    """

    def __init__(
        self,
        n_lags: int   = 2,
        lambda1: float = 0.2,
        lambda2: float = 0.5,
        lambda3: float = 1.0,
        var_names: list[str] | None = None,
    ):
        self.n_lags  = n_lags
        self.lam1    = lambda1
        self.lam2    = lambda2
        self.lam3    = lambda3
        self.var_names = var_names

    def fit(self, Y: np.ndarray, horizon: int = 8) -> BVARResult:
        """
        Parameters
        ----------
        Y : (T, n_vars) array — multivariate time series
        horizon : int         — forecast horizon
        """
        Y = np.asarray(Y, dtype=float)
        T, n = Y.shape
        p = self.n_lags
        names = self.var_names or [f"var{i}" for i in range(n)]

        # Build lag matrix
        X, y = self._build_lag_matrix(Y, p)
        T_eff, k = X.shape

        # Minnesota prior precision matrix
        V_prior_inv = self._minnesota_prior(n, p, Y)

        # Posterior coefficients (equation-by-equation GLS)
        B_hat = np.zeros((k, n))
        for j in range(n):
            yj     = y[:, j]
            Vpost  = np.linalg.pinv(V_prior_inv + X.T @ X)
            b_post = Vpost @ (X.T @ yj)  # prior mean = 0 except own first lag
            B_hat[:, j] = b_post

        # Fitted values and residuals
        fitted    = X @ B_hat
        residuals = y - fitted
        sigma     = (residuals.T @ residuals) / (T_eff - k)

        # AIC
        try:
            log_det = float(np.linalg.slogdet(sigma)[1])
        except Exception:
            log_det = 0.0
        aic = float(T_eff * log_det + 2 * n * k)

        # Impulse Response Functions (Cholesky identification)
        irf = self._compute_irf(B_hat[1:].reshape(p, n, n), sigma, n, horizon)

        # Forecast Error Variance Decomposition
        fevd = self._compute_fevd(irf, n, horizon)

        # Forecast
        forecasts = self._forecast(Y, B_hat, p, horizon)

        result = BVARResult(
            n_obs=T, n_vars=n, n_lags=p,
            var_names=names,
            coef_matrix=B_hat,
            sigma=sigma,
            fitted=fitted,
            residuals=residuals,
            aic=round(aic, 2),
            irf=irf,
            fevd=fevd,
            forecasts=forecasts,
        )

        # Alerts
        for j, nm in enumerate(names):
            own_key  = f"{nm}_to_{nm}"
            cross_keys = {f"{names[i]}_to_{nm}" for i in range(n) if i != j}
            if irf.get(own_key) is not None:
                cum_own = float(np.abs(irf[own_key]).sum())
                cum_cross = sum(float(np.abs(irf.get(ck, np.zeros(1))).sum())
                                for ck in cross_keys)
                if cum_cross > cum_own and cum_own > 0:
                    result.alerts.append(
                        f"CROSS_SHOCK_DOMINANT: {nm} driven more by other vars than own shocks"
                    )

        logger.debug("BVAR | T=%d n=%d p=%d AIC=%.1f", T, n, p, aic)
        return result

    def _build_lag_matrix(self, Y, p):
        T, n = Y.shape
        T_eff = T - p
        X = np.ones((T_eff, 1 + n * p))
        y = Y[p:]
        for lag in range(1, p + 1):
            cols = slice(1 + (lag - 1) * n, 1 + lag * n)
            X[:, cols] = Y[p - lag: T - lag]
        return X, y

    def _minnesota_prior(self, n, p, Y):
        """Minnesota prior precision (diagonal, equation-specific)."""
        # OLS residual SDs for scaling
        ar_sds = np.zeros(n)
        for j in range(n):
            yj = Y[:, j]
            if len(yj) > p + 1:
                Xar = np.column_stack([yj[i: len(yj)-p+i] for i in range(p)])
                res = yj[p:] - Xar @ np.linalg.lstsq(Xar, yj[p:], rcond=None)[0]
                ar_sds[j] = max(float(res.std()), 1e-6)
            else:
                ar_sds[j] = 1.0

        k = 1 + n * p
        diag = np.zeros(k)
        diag[0] = 1e6  # loose prior on intercept
        for lag in range(1, p + 1):
            for j in range(n):
                # Own lag: tighter, cross lag: looser
                for i in range(n):
                    idx = 1 + (lag - 1) * n + i
                    if i == j:
                        v = (self.lam1 * ar_sds[i]) ** 2 / (lag ** self.lam3)
                    else:
                        v = (self.lam1 * self.lam2 * ar_sds[i]) ** 2 / (lag ** self.lam3)
                    diag[idx] = 1.0 / max(v, 1e-12)

        return np.diag(diag)

    def _compute_irf(self, A, sigma, n, h):
        """Cholesky-identified impulse responses."""
        try:
            P = np.linalg.cholesky(sigma + 1e-9 * np.eye(n))
        except np.linalg.LinAlgError:
            P = np.diag(np.sqrt(np.diag(sigma) + 1e-9))

        irf_dict = {}
        for shock_j in range(n):
            e_j = np.zeros(n)
            e_j[shock_j] = 1.0
            impulse = P @ e_j

            responses = [impulse.copy()]
            history   = [impulse.copy()] + [np.zeros(n)] * (len(A) - 1)
            for _ in range(h - 1):
                resp = sum(A[lag] @ history[lag] for lag in range(min(len(A), len(history))))
                responses.append(resp)
                history = [resp] + history[:-1]

            for resp_i in range(n):
                key = f"var{shock_j}_to_var{resp_i}"
                irf_dict[key] = np.array([r[resp_i] for r in responses])

        return irf_dict

    def _compute_fevd(self, irf, n, h):
        """Forecast error variance decomposition at horizon h."""
        fevd = {}
        for resp_i in range(n):
            total_var = sum(
                float(np.sum([irf.get(f"var{shock_j}_to_var{resp_i}",
                                       np.zeros(h))[:h] ** 2]))
                for shock_j in range(n)
            )
            for shock_j in range(n):
                key  = f"shock_var{shock_j}_in_var{resp_i}"
                own  = float(np.sum(
                    irf.get(f"var{shock_j}_to_var{resp_i}", np.zeros(h))[:h] ** 2
                ))
                fevd[key] = own / (total_var + 1e-9)
        return fevd

    def _forecast(self, Y, B, p, h):
        """Recursive h-step ahead point forecast."""
        T, n    = Y.shape
        history = list(Y[-p:])
        forecasts = []
        for _ in range(h):
            x = np.ones(1 + n * p)
            for lag in range(p):
                x[1 + lag * n: 1 + (lag + 1) * n] = history[-(lag + 1)]
            yhat = x @ B
            forecasts.append(yhat)
            history.append(yhat)
        return np.array(forecasts)
