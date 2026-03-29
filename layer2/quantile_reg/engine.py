"""
FlightPnL v2.0 — Layer 2 | Quantile Regression

Estimates conditional quantiles of cost/revenue distributions.
Critical for risk management: tail cost exposure (90th, 95th percentiles).

Use cases:
  - P95 CASK for stress-testing (worst-case cost scenario)
  - Median yield by route (robust to outliers vs OLS mean)
  - Distribution of delay costs across quantiles
  - Revenue at risk: P5 revenue under demand shock scenarios

Uses iteratively reweighted least squares (IRWLS) to minimise
the tilted absolute loss (pinball loss).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List
from scipy import stats
from layer2.base import add_constant

logger = logging.getLogger(__name__)


@dataclass
class QuantileResult:
    quantile:    float
    params:      Dict[str, float]  = field(default_factory=dict)
    std_errors:  Dict[str, float]  = field(default_factory=dict)
    t_stats:     Dict[str, float]  = field(default_factory=dict)
    p_values:    Dict[str, float]  = field(default_factory=dict)
    pseudo_r2:   float = 0.0       # Koenker-Machado R1
    n_obs:       int   = 0


@dataclass
class QuantileRegressionResult:
    model_name:  str              = "QuantileRegression"
    quantiles:   List[float]      = field(default_factory=list)
    results:     List[QuantileResult] = field(default_factory=list)
    n_obs:       int              = 0
    feature_names: List[str]      = field(default_factory=list)
    alerts:      List[str]        = field(default_factory=list)

    def get_quantile(self, q: float) -> QuantileResult | None:
        for r in self.results:
            if abs(r.quantile - q) < 1e-6:
                return r
        return None

    def to_dict(self):
        return {
            "model": self.model_name,
            "n_obs": self.n_obs,
            "quantiles_fitted": self.quantiles,
            "results": [
                {"q": r.quantile,
                 "params": {k: round(v, 6) for k, v in r.params.items()},
                 "pseudo_r2": round(r.pseudo_r2, 4)}
                for r in self.results
            ],
            "alerts": self.alerts,
        }


class QuantileRegression:
    """
    Linear quantile regression via IRWLS (interior point approximation).

    For quantile τ, minimises:
      Σ ρ_τ(y_i - x_i'β)
    where ρ_τ(u) = u(τ - 1{u<0})  (tilted absolute value / pinball loss)

    Parameters
    ----------
    quantiles : list[float]  — quantiles to fit, e.g. [0.1, 0.5, 0.9]
    max_iter  : int
    tol       : float
    """

    def __init__(
        self,
        quantiles: list[float] | None = None,
        max_iter: int = 200,
        tol: float = 1e-6,
        feature_names: list[str] | None = None,
    ):
        self.quantiles    = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        self.max_iter     = max_iter
        self.tol          = tol
        self.feature_names = feature_names

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantileRegressionResult:
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        Xc = add_constant(X)
        n, k = Xc.shape
        names = ["intercept"] + (self.feature_names or [f"x{i}" for i in range(k-1)])

        result = QuantileRegressionResult(
            n_obs=n,
            quantiles=sorted(self.quantiles),
            feature_names=names,
        )

        for q in sorted(self.quantiles):
            beta    = self._fit_single(Xc, y, q)
            se, t, p = self._inference(Xc, y, beta, q, n, k)
            pr2     = self._pseudo_r2(y, Xc @ beta, q)

            qr = QuantileResult(
                quantile=q,
                params=dict(zip(names, [round(float(b), 6) for b in beta])),
                std_errors=dict(zip(names, [round(float(s), 6) for s in se])),
                t_stats=dict(zip(names, [round(float(t_), 4) for t_ in t])),
                p_values=dict(zip(names, [round(float(p_), 4) for p_ in p])),
                pseudo_r2=round(pr2, 4),
                n_obs=n,
            )
            result.results.append(qr)

        # Check quantile crossing
        if len(result.results) >= 2:
            for i in range(len(result.results) - 1):
                b_lo = np.array(list(result.results[i].params.values()))
                b_hi = np.array(list(result.results[i+1].params.values()))
                # Approximate check at mean X
                if np.dot(b_lo, np.ones(k)) > np.dot(b_hi, np.ones(k)):
                    result.alerts.append(
                        f"QUANTILE_CROSSING: q={result.results[i].quantile} "
                        f"and q={result.results[i+1].quantile} may cross"
                    )

        logger.debug("QReg | n=%d | %d quantiles fitted", n, len(result.results))
        return result

    def _fit_single(self, Xc, y, q, eps=1e-6):
        """IRWLS for quantile regression."""
        n, k = Xc.shape
        beta = np.linalg.lstsq(Xc, y, rcond=None)[0]

        for _ in range(self.max_iter):
            resid = y - Xc @ beta
            # Weights: ρ_τ' derivative approximation
            w = np.where(
                np.abs(resid) < eps, 1.0,
                np.where(resid >= 0, q / np.abs(resid), (1 - q) / np.abs(resid))
            )
            w = np.clip(w, 1e-8, 1e8)
            W = np.diag(w)
            try:
                beta_new = np.linalg.solve(Xc.T @ W @ Xc, Xc.T @ W @ y)
            except np.linalg.LinAlgError:
                break
            if np.max(np.abs(beta_new - beta)) < self.tol:
                beta = beta_new
                break
            beta = beta_new

        return beta

    def _inference(self, Xc, y, beta, q, n, k):
        """Asymptotic standard errors for quantile regression (Koenker 1978)."""
        resid = y - Xc @ beta
        # Bandwidth for density estimation (Hall-Sheather)
        h = max(0.05, (stats.norm.ppf(0.975) ** (2/3)
                       * ((1.5 * stats.norm.pdf(stats.norm.ppf(q)) ** 2
                           / (2 * stats.norm.ppf(q) ** 2 + 1)) ** (1/3))
                       * n ** (-1/3)))
        # Density estimate at 0
        f0 = np.mean(np.abs(resid) <= h) / (2 * h + 1e-9)
        hs = np.linalg.pinv(Xc.T @ Xc) * q * (1 - q) / (f0 ** 2 + 1e-9)
        se = np.sqrt(np.diag(hs) / n)
        t  = beta / (se + 1e-9)
        p  = 2 * stats.t.sf(np.abs(t), df=n - k)
        return se, t, p

    @staticmethod
    def _pseudo_r2(y, yhat, q):
        """Koenker-Machado pseudo-R1."""
        resid = y - yhat
        null  = y - np.quantile(y, q)
        loss_fit  = np.where(resid  >= 0, q * resid,  (q-1) * resid ).sum()
        loss_null = np.where(null   >= 0, q * null,   (q-1) * null  ).sum()
        return float(1 - loss_fit / (loss_null + 1e-9))
