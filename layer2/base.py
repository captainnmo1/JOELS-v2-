"""
FlightPnL v2.0 — Layer 2 Base
Shared base class, result dataclass, and helpers for all econometric models.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class EconResult:
    model_name:   str
    n_obs:        int
    params:       Dict[str, float]        = field(default_factory=dict)
    std_errors:   Dict[str, float]        = field(default_factory=dict)
    t_stats:      Dict[str, float]        = field(default_factory=dict)
    p_values:     Dict[str, float]        = field(default_factory=dict)
    conf_int:     Dict[str, Tuple]        = field(default_factory=dict)
    r_squared:    float                   = 0.0
    adj_r_squared:float                   = 0.0
    f_stat:       float                   = 0.0
    f_pvalue:     float                   = 1.0
    aic:          float                   = 0.0
    bic:          float                   = 0.0
    residuals:    Optional[np.ndarray]    = None
    fitted:       Optional[np.ndarray]    = None
    diagnostics:  Dict[str, Any]          = field(default_factory=dict)
    alerts:       List[str]               = field(default_factory=list)

    def significant_vars(self, alpha: float = 0.05) -> List[str]:
        return [k for k, p in self.p_values.items() if p < alpha]

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "n_obs": self.n_obs,
            "params": {k: round(v, 6) for k, v in self.params.items()},
            "p_values": {k: round(v, 6) for k, v in self.p_values.items()},
            "r_squared": round(self.r_squared, 4),
            "adj_r_squared": round(self.adj_r_squared, 4),
            "f_stat": round(self.f_stat, 4),
            "f_pvalue": round(self.f_pvalue, 6),
            "aic": round(self.aic, 2),
            "significant_at_5pct": self.significant_vars(),
            "diagnostics": self.diagnostics,
            "alerts": self.alerts,
        }


def add_constant(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones for intercept."""
    return np.column_stack([np.ones(len(X)), X])


def robust_se_hc3(X: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """
    HC3 heteroskedasticity-consistent (robust) standard errors.
    HC3: var_i = e_i^2 / (1 - h_ii)^2   where h_ii = leverage
    More conservative than HC1/HC2, preferred in small samples.
    """
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    H = X @ XtX_inv @ X.T
    h = np.diag(H)
    omega = np.diag((residuals / (1 - h)) ** 2)
    sandwich = XtX_inv @ X.T @ omega @ X @ XtX_inv
    return np.sqrt(np.diag(sandwich))


def aic_bic(n: int, k: int, rss: float) -> Tuple[float, float]:
    """Compute AIC and BIC from residual sum of squares."""
    sigma2 = rss / n
    ll = -n / 2 * (np.log(2 * np.pi * sigma2) + 1)
    aic = -2 * ll + 2 * k
    bic = -2 * ll + np.log(n) * k
    return aic, bic
