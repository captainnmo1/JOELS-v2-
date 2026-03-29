"""
FlightPnL v2.0 — Layer 3 | Conformal Prediction (MAPIE-style)

Distribution-free prediction intervals with guaranteed coverage.
Unlike standard confidence intervals, conformal intervals are valid
for ANY underlying model and distribution.

Coverage guarantee: P(y ∈ [ŷ - q, ŷ + q]) ≥ 1 - α  (finite-sample valid)

Use cases:
  - EBIT prediction intervals: "95% chance EBIT ∈ [$8k, $14k]"
  - Cost overrun risk bounds
  - Revenue forecast uncertainty quantification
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
class ConformalResult:
    model_name:    str   = "ConformalPrediction"
    alpha:         float = 0.10      # miscoverage level (1-alpha = coverage target)
    coverage_target: float = 0.90
    empirical_coverage: float = 0.0  # actual coverage on calibration set
    n_calib:       int   = 0
    q_hat:         float = 0.0       # conformal quantile
    predictions:   Optional[np.ndarray] = None
    lower:         Optional[np.ndarray] = None
    upper:         Optional[np.ndarray] = None
    interval_widths: Optional[np.ndarray] = None
    mean_width:    float = 0.0
    alerts:        List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "alpha": self.alpha,
            "coverage_target": self.coverage_target,
            "empirical_coverage": round(self.empirical_coverage, 4),
            "q_hat": round(self.q_hat, 6),
            "mean_interval_width": round(self.mean_width, 4),
            "alerts": self.alerts,
        }


class ConformalPredictor:
    """
    Split (inductive) conformal predictor.

    Protocol:
    1. Split data into proper training and calibration sets
    2. Fit base model on proper training set
    3. Compute nonconformity scores on calibration set: s_i = |y_i - ŷ_i|
    4. q̂ = (1-α)(1 + 1/n_calib) quantile of {s_i}
    5. Prediction interval: [ŷ - q̂,  ŷ + q̂]

    Parameters
    ----------
    base_model    : fitted model with .predict(X) method
    alpha         : miscoverage level (default 0.10 → 90% coverage)
    calib_frac    : fraction of data to use for calibration
    """

    def __init__(self, base_model, alpha: float = 0.10, calib_frac: float = 0.25):
        self.base_model  = base_model
        self.alpha       = alpha
        self.calib_frac  = calib_frac
        self._q_hat: float = 0.0

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
    ) -> float:
        """Compute the conformal quantile from calibration residuals."""
        X_calib = np.asarray(X_calib, dtype=float)
        y_calib = np.asarray(y_calib, dtype=float)
        n       = len(y_calib)

        y_hat  = self.base_model.predict(X_calib)
        scores = np.abs(y_calib - y_hat)          # nonconformity scores

        # Finite-sample corrected quantile
        level    = np.ceil((1 - self.alpha) * (n + 1)) / n
        level    = min(level, 1.0)
        self._q_hat = float(np.quantile(scores, level))

        logger.debug("Conformal | n_calib=%d q_hat=%.4f alpha=%.2f",
                     n, self._q_hat, self.alpha)
        return self._q_hat

    def predict(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray | None = None,
    ) -> ConformalResult:

        X_test = np.asarray(X_test, dtype=float)
        y_hat  = self.base_model.predict(X_test)
        q      = self._q_hat

        lower  = y_hat - q
        upper  = y_hat + q
        widths = upper - lower

        # Empirical coverage if labels available
        coverage = 0.0
        if y_test is not None:
            y_test   = np.asarray(y_test, dtype=float)
            coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))

        result = ConformalResult(
            alpha=self.alpha,
            coverage_target=1 - self.alpha,
            empirical_coverage=round(coverage, 4),
            q_hat=round(q, 6),
            predictions=y_hat,
            lower=lower,
            upper=upper,
            interval_widths=widths,
            mean_width=round(float(widths.mean()), 4),
        )

        if y_test is not None and coverage < (1 - self.alpha - 0.05):
            result.alerts.append(
                f"UNDERCOVERAGE: empirical={coverage:.3f} < target={1-self.alpha:.2f} "
                f"— check calibration set representativeness"
            )
        if result.mean_width > 2 * float(np.abs(y_hat).mean()):
            result.alerts.append(
                f"WIDE_INTERVALS: mean width={result.mean_width:.2f} — model uncertainty is high"
            )

        return result

    @classmethod
    def fit_and_predict(
        cls,
        base_model,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = 0.10,
        calib_frac: float = 0.25,
    ) -> ConformalResult:
        """Convenience: split, calibrate, and predict in one call."""
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        n  = len(y)
        rng = np.random.default_rng(42)
        idx = rng.permutation(n)
        cut = int(n * (1 - calib_frac))
        tr, ca = idx[:cut], idx[cut:]

        base_model.fit(X[tr], y[tr])
        cp = cls(base_model, alpha=alpha, calib_frac=calib_frac)
        cp.calibrate(X[ca], y[ca])
        return cp.predict(X, y)
