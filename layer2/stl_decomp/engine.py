"""
FlightPnL v2.0 — Layer 2 | STL Decomposition (Seasonal-Trend-Loess)

Decomposes time-series revenue/cost into:
  - Trend component (long-run trajectory)
  - Seasonal component (weekly / monthly patterns)
  - Residual component (noise / anomalies)

Pure-numpy STL implementation (Cleveland et al. 1990 algorithm).
Use cases:
  - Route revenue seasonality (peak vs trough quantification)
  - Fuel cost trend extraction from noisy daily price series
  - Delay pattern seasonal decomposition (summer vs winter)
  - Demand forecasting pre-processing
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class STLResult:
    model_name:  str            = "STL"
    n_obs:       int            = 0
    period:      int            = 7
    trend:       np.ndarray     = field(default_factory=lambda: np.array([]))
    seasonal:    np.ndarray     = field(default_factory=lambda: np.array([]))
    residual:    np.ndarray     = field(default_factory=lambda: np.array([]))
    trend_strength:   float     = 0.0
    seasonal_strength:float     = 0.0
    peak_period:      int       = 0    # index of max seasonal factor
    trough_period:    int       = 0    # index of min seasonal factor
    seasonal_range_pct: float   = 0.0  # peak-to-trough as % of mean
    anomaly_indices:  List[int] = field(default_factory=list)  # high residual obs
    alerts:           List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "n_obs": self.n_obs,
            "period": self.period,
            "trend_strength": round(self.trend_strength, 4),
            "seasonal_strength": round(self.seasonal_strength, 4),
            "peak_period": self.peak_period,
            "trough_period": self.trough_period,
            "seasonal_range_pct": round(self.seasonal_range_pct, 2),
            "n_anomalies": len(self.anomaly_indices),
            "alerts": self.alerts,
        }


class STLDecomposition:
    """
    STL decomposition using LOESS smoothing.

    Parameters
    ----------
    period : int      — seasonality period (7=weekly, 12=monthly, 52=yearly-weekly)
    n_inner : int     — inner loop iterations (1-2 typically sufficient)
    n_outer : int     — outer loop iterations for robustness (0 = no robustness)
    s_window : int    — seasonal LOESS window (odd integer, larger = smoother)
    t_window : int    — trend LOESS window (auto if None)
    """

    def __init__(
        self,
        period: int  = 7,
        n_inner: int = 2,
        n_outer: int = 1,
        s_window: int | None = None,
        t_window: int | None = None,
    ):
        self.period   = period
        self.n_inner  = n_inner
        self.n_outer  = n_outer
        self.s_window = s_window or (period * 7 + 1) | 1   # odd, ~7 full cycles
        self.t_window = t_window

    def fit(self, y: np.ndarray) -> STLResult:
        y  = np.asarray(y, dtype=float)
        n  = len(y)
        p  = self.period
        t_win = self.t_window or (int(1.5 * p / (1 - 1.5 / self.s_window)) | 1)

        # Initialise
        trend    = self._loess(np.arange(n), y, t_win)
        seasonal = np.zeros(n)
        resid    = y.copy()
        weights  = np.ones(n)

        for outer in range(max(1, self.n_outer)):
            for inner in range(self.n_inner):
                # Step 1: detrend
                detrended = y - trend

                # Step 2: cycle-subseries smoothing
                seasonal = self._cycle_subseries_smooth(detrended, p)

                # Step 3: low-pass filter of seasonal
                seasonal -= self._loess(np.arange(n), seasonal, t_win)

                # Step 4: deseasonalise
                deseason = y - seasonal

                # Step 5: trend smoothing
                trend = self._loess(np.arange(n), deseason, t_win, weights)

            # Robustness weights
            resid   = y - trend - seasonal
            h       = 6 * np.median(np.abs(resid))
            u       = np.abs(resid) / (h + 1e-9)
            weights = np.where(u < 1, (1 - u**2)**2, 0.0)

        resid = y - trend - seasonal

        # Diagnostics
        var_resid    = float(resid.var())
        var_detrend  = float((y - trend).var())
        var_deseas   = float((y - seasonal).var())

        trend_strength    = max(0.0, 1 - var_resid / (var_deseas + 1e-9))
        seasonal_strength = max(0.0, 1 - var_resid / (var_detrend + 1e-9))

        # Seasonal pattern per period
        s_avg = np.array([seasonal[i::p].mean() for i in range(p)])
        peak    = int(np.argmax(s_avg))
        trough  = int(np.argmin(s_avg))
        mean_y  = float(np.abs(y).mean()) or 1.0
        s_range_pct = float((s_avg.max() - s_avg.min()) / mean_y * 100)

        # Anomalies: residuals beyond 3 σ
        sigma_r = float(resid.std())
        anomalies = [int(i) for i in np.where(np.abs(resid) > 3 * sigma_r)[0]]

        result = STLResult(
            n_obs=n, period=p,
            trend=trend, seasonal=seasonal, residual=resid,
            trend_strength=round(trend_strength, 4),
            seasonal_strength=round(seasonal_strength, 4),
            peak_period=peak, trough_period=trough,
            seasonal_range_pct=round(s_range_pct, 2),
            anomaly_indices=anomalies,
        )

        if seasonal_strength > 0.6:
            result.alerts.append(
                f"STRONG_SEASONALITY: strength={seasonal_strength:.3f} — "
                f"peak period={peak}, trough={trough}, range={s_range_pct:.1f}%"
            )
        if len(anomalies) > 0:
            result.alerts.append(
                f"ANOMALIES_DETECTED: {len(anomalies)} obs > 3σ residual"
            )

        logger.debug("STL | n=%d period=%d trend=%.3f seasonal=%.3f",
                     n, p, trend_strength, seasonal_strength)
        return result

    @staticmethod
    def _loess(x, y, window, weights=None):
        """LOESS smoother: local polynomial regression at each point."""
        n = len(y)
        w = window
        fitted = np.zeros(n)
        ext_w  = weights if weights is not None else np.ones(n)

        for i in range(n):
            dists = np.abs(x - x[i])
            nn    = min(w, n)
            thresh = np.partition(dists, nn - 1)[nn - 1] + 1e-9
            tri_w = (1 - (dists / thresh) ** 3) ** 3
            tri_w = np.where(dists <= thresh, tri_w, 0.0)
            tri_w *= ext_w
            if tri_w.sum() < 1e-9:
                fitted[i] = y[i]
                continue
            # Weighted least squares (linear)
            W  = np.diag(tri_w)
            xi = np.column_stack([np.ones(n), x])
            try:
                beta = np.linalg.solve(xi.T @ W @ xi, xi.T @ W @ y)
                fitted[i] = beta[0] + beta[1] * x[i]
            except np.linalg.LinAlgError:
                fitted[i] = y[i]
        return fitted

    @staticmethod
    def _cycle_subseries_smooth(y, p):
        """Smooth each subseries (period p) independently."""
        n = len(y)
        smoothed = np.zeros(n)
        for j in range(p):
            idx  = np.arange(j, n, p)
            vals = y[idx]
            # Simple 3-point running average for subseries
            sm   = np.convolve(vals, [1/3, 1/3, 1/3], mode='same')
            # Fix edges
            sm[0] = (vals[0] + vals[1]) / 2 if len(vals) > 1 else vals[0]
            sm[-1]= (vals[-1] + vals[-2]) / 2 if len(vals) > 1 else vals[-1]
            for k, i in enumerate(idx):
                smoothed[i] = sm[k]
        return smoothed
