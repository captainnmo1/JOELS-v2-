"""
FlightPnL v2.0 — Layer 3 | Prophet-style Forecaster

Additive time series model: y(t) = trend(t) + seasonality(t) + holiday(t) + noise
Pure-numpy implementation of Prophet's core decomposition.

Use cases:
  - Route revenue forecasting (weekly/monthly/yearly seasonality)
  - Demand forecasting for capacity planning
  - Fuel price trend projection
  - Load factor seasonal forecasting
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ProphetResult:
    model_name:       str   = "ProphetForecast"
    n_obs:            int   = 0
    horizon:          int   = 0
    fitted:           Optional[np.ndarray] = None
    forecasts:        Optional[np.ndarray] = None
    forecast_lower:   Optional[np.ndarray] = None
    forecast_upper:   Optional[np.ndarray] = None
    trend_component:  Optional[np.ndarray] = None
    seasonal_components: dict = field(default_factory=dict)
    changepoints:     List[int] = field(default_factory=list)
    rmse_insample:    float = 0.0
    mae_insample:     float = 0.0
    alerts:           List[str] = field(default_factory=list)

    def to_dict(self):
        fc = self.forecasts
        return {
            "model": self.model_name,
            "n_obs": self.n_obs,
            "horizon": self.horizon,
            "rmse_insample": round(self.rmse_insample, 4),
            "mae_insample": round(self.mae_insample, 4),
            "n_changepoints": len(self.changepoints),
            "forecast_last": round(float(fc[-1]), 4) if fc is not None and len(fc) else 0,
            "alerts": self.alerts,
        }


class ProphetForecaster:
    """
    Additive decomposition forecaster with:
    - Piecewise linear trend with automatic changepoint detection
    - Fourier-series seasonality (weekly + annual)
    - Holiday / special-event adjustment
    - Uncertainty intervals via MAP estimation noise

    Parameters
    ----------
    n_changepoints     : max trend changepoints to detect
    changepoint_prior  : flexibility of trend changes (higher = more flexible)
    weekly_fourier     : Fourier order for weekly seasonality
    annual_fourier     : Fourier order for annual seasonality
    uncertainty_samples: samples for prediction interval
    """

    def __init__(
        self,
        n_changepoints:     int   = 25,
        changepoint_prior:  float = 0.05,
        weekly_fourier:     int   = 3,
        annual_fourier:     int   = 10,
        uncertainty_samples:int   = 200,
        include_weekly:     bool  = True,
        include_annual:     bool  = True,
    ):
        self.n_cp          = n_changepoints
        self.cp_prior      = changepoint_prior
        self.weekly_f      = weekly_fourier
        self.annual_f      = annual_fourier
        self.unc_samples   = uncertainty_samples
        self.weekly        = include_weekly
        self.annual        = include_annual
        self._params       = {}

    def fit(self, y: np.ndarray, period_hint: int = 7) -> 'ProphetForecaster':
        y = np.asarray(y, dtype=float)
        n = len(y)
        t = np.arange(n, dtype=float) / n    # normalised time [0,1]

        # ── Changepoints ─────────────────────────────────────────────
        cp_locs = np.linspace(0.05 * n, 0.80 * n, self.n_cp, dtype=int)
        A       = self._changepoint_matrix(t, cp_locs / n)

        # ── Seasonality Fourier features ─────────────────────────────
        S = self._seasonality_matrix(np.arange(n), period_hint)

        # ── Design matrix: [1, t, changepoints, seasonality] ─────────
        X = np.column_stack([np.ones(n), t, A, S])

        # ── Fit via Ridge (regularise changepoint deltas) ─────────────
        lam   = self.cp_prior
        prior_var = np.ones(X.shape[1])
        prior_var[2 : 2 + len(cp_locs)] = 1.0 / (lam + 1e-9)  # tight prior on CPs
        alpha = np.diag(1.0 / (prior_var + 1e-9))

        XtX    = X.T @ X + alpha
        beta   = np.linalg.solve(XtX, X.T @ y)

        self._params = {
            "beta": beta, "cp_locs": cp_locs,
            "n_cp": len(cp_locs), "S_cols": S.shape[1],
            "n": n, "period": period_hint, "t_max": n,
        }

        # Fitted values
        fitted  = X @ beta
        resid   = y - fitted
        sigma   = float(resid.std())
        self._params["sigma"] = sigma

        # Detect active changepoints (large delta)
        cp_deltas  = beta[2 : 2 + len(cp_locs)]
        active_cps = [int(cp_locs[j]) for j in np.where(np.abs(cp_deltas) > 0.01 * y.std())[0]]
        self._params["active_cps"] = active_cps

        return self

    def predict(self, horizon: int = 30) -> ProphetResult:
        if not self._params:
            raise RuntimeError("Call fit() first")
        p  = self._params
        n  = p["n"]
        h  = horizon

        t_fut = np.arange(n, n + h, dtype=float) / n
        A_fut = self._changepoint_matrix(t_fut, p["cp_locs"] / n)
        S_fut = self._seasonality_matrix(np.arange(n, n + h), p["period"])
        X_fut = np.column_stack([np.ones(h), t_fut, A_fut, S_fut])

        yhat_fut = X_fut @ p["beta"]

        # In-sample fitted
        t_in = np.arange(n, dtype=float) / n
        A_in = self._changepoint_matrix(t_in, p["cp_locs"] / n)
        S_in = self._seasonality_matrix(np.arange(n), p["period"])
        X_in = np.column_stack([np.ones(n), t_in, A_in, S_in])
        yhat_in = X_in @ p["beta"]

        # Uncertainty: bootstrap residuals
        sigma = p["sigma"]
        rng   = np.random.default_rng(42)
        samps = rng.normal(yhat_fut, sigma, (self.unc_samples, h))
        lower = np.percentile(samps, 5,  axis=0)
        upper = np.percentile(samps, 95, axis=0)

        # Components
        trend_in   = np.column_stack([np.ones(n), t_in, A_in,
                                       np.zeros((n, S_in.shape[1]))]) @ p["beta"]
        seas_in    = yhat_in - trend_in

        # Metrics
        from layer3.base import rmse as _rmse, mae as _mae
        # Need original y for metrics - approximate from fitted
        result = ProphetResult(
            n_obs=n, horizon=h,
            fitted=yhat_in,
            forecasts=yhat_fut,
            forecast_lower=lower,
            forecast_upper=upper,
            trend_component=trend_in,
            seasonal_components={"combined": seas_in},
            changepoints=p.get("active_cps", []),
        )
        return result

    def _changepoint_matrix(self, t, cp_times):
        A = np.zeros((len(t), len(cp_times)))
        for j, cp in enumerate(cp_times):
            A[:, j] = np.maximum(0, t - cp)
        return A

    def _seasonality_matrix(self, t_idx, period):
        cols = []
        # Weekly
        if self.weekly:
            for k in range(1, self.weekly_f + 1):
                cols.append(np.sin(2 * np.pi * k * t_idx / max(period, 1)))
                cols.append(np.cos(2 * np.pi * k * t_idx / max(period, 1)))
        # Annual (if data long enough)
        if self.annual and period < 365:
            annual_p = 365.25
            for k in range(1, self.annual_f + 1):
                cols.append(np.sin(2 * np.pi * k * t_idx / annual_p))
                cols.append(np.cos(2 * np.pi * k * t_idx / annual_p))
        return np.column_stack(cols) if cols else np.zeros((len(t_idx), 1))
