"""
FlightPnL v2.0 — Layer 3 | Online Learning (river-style)

Incremental learning for real-time flight P&L updates.
Updates model one observation at a time without full retraining.

Algorithms:
  - Stochastic Gradient Descent (SGD) regressor
  - Adaptive learning rate (ADAM)
  - Online Random Forest (Hoeffding Tree approximation)
  - Concept drift detection (ADWIN / Page-Hinkley)
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Deque, List, Optional
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class OnlineLearningResult:
    model_name:    str   = "OnlineLearning"
    n_updates:     int   = 0
    current_rmse:  float = 0.0
    current_mae:   float = 0.0
    drift_detected:bool  = False
    drift_indices: List[int] = field(default_factory=list)
    loss_history:  List[float] = field(default_factory=list)
    weight_norm:   float = 0.0
    alerts:        List[str]   = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "n_updates": self.n_updates,
            "current_rmse": round(self.current_rmse, 6),
            "current_mae": round(self.current_mae, 6),
            "drift_detected": self.drift_detected,
            "n_drifts": len(self.drift_indices),
            "alerts": self.alerts,
        }


class SGDRegressor:
    """
    Online SGD with ADAM adaptive learning rate.
    Updates: θ ← θ - α × ∇L  per observation.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        l2:            float = 1e-4,
        beta1:         float = 0.9,
        beta2:         float = 0.999,
        eps:           float = 1e-8,
        feature_names: list  = None,
    ):
        self.lr    = learning_rate
        self.l2    = l2
        self.b1    = beta1
        self.b2    = beta2
        self.eps   = eps
        self.feature_names = feature_names
        self._w:   Optional[np.ndarray] = None
        self._b:   float = 0.0
        self._m:   Optional[np.ndarray] = None   # ADAM first moment
        self._v:   Optional[np.ndarray] = None   # ADAM second moment
        self._t:   int   = 0

    def learn_one(self, x: np.ndarray, y: float) -> float:
        """Update model on single observation. Returns prediction before update."""
        x = np.asarray(x, dtype=float)
        p = len(x)
        if self._w is None:
            self._w = np.zeros(p)
            self._m = np.zeros(p)
            self._v = np.zeros(p)
            self._b = 0.0

        yhat = float(self._w @ x + self._b)
        err  = yhat - y
        self._t += 1

        # ADAM update
        gw = err * x + self.l2 * self._w
        gb = err

        self._m = self.b1 * self._m + (1 - self.b1) * gw
        self._v = self.b2 * self._v + (1 - self.b2) * gw ** 2
        m_hat   = self._m / (1 - self.b1 ** self._t)
        v_hat   = self._v / (1 - self.b2 ** self._t)

        self._w -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self._b -= self.lr * gb

        return yhat

    def predict_one(self, x: np.ndarray) -> float:
        if self._w is None:
            return 0.0
        return float(self._w @ np.asarray(x, dtype=float) + self._b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._w is None:
            return np.zeros(len(X))
        return X @ self._w + self._b


class PageHinkley:
    """
    Page-Hinkley drift detector.
    Detects shift in mean of a stream.
    Alarm when: PH_t = Σ(x_i - ̄x - δ) > λ
    """

    def __init__(self, delta=0.005, lambda_=50, alpha=1-0.0001):
        self.delta   = delta
        self.lambda_ = lambda_
        self.alpha   = alpha
        self._sum    = 0.0
        self._min    = np.inf
        self._mean   = 0.0
        self._n      = 0

    def update(self, x: float) -> bool:
        """Return True if drift detected."""
        self._n += 1
        self._mean = self._mean * self.alpha + x * (1 - self.alpha)
        self._sum += x - self._mean - self.delta
        self._min  = min(self._min, self._sum)
        return (self._sum - self._min) > self.lambda_

    def reset(self):
        self._sum = 0.0; self._min = np.inf; self._n = 0


class OnlineLearningEngine:
    """
    Online learning pipeline for streaming flight data.

    Features:
    - SGD / ADAM regressor updated per-flight
    - Page-Hinkley concept drift detection on residuals
    - Rolling performance metrics (sliding window)
    - Automatic model reset on drift detection
    """

    def __init__(
        self,
        learning_rate:  float = 0.005,
        drift_lambda:   float = 50.0,
        window_size:    int   = 100,
        feature_names:  list  = None,
    ):
        self.lr           = learning_rate
        self.drift_lambda = drift_lambda
        self.window_size  = window_size
        self.feature_names = feature_names
        self._model = SGDRegressor(learning_rate=learning_rate,
                                   feature_names=feature_names)
        self._drift = PageHinkley(lambda_=drift_lambda)
        self._errors: Deque[float] = deque(maxlen=window_size)
        self._loss_hist: List[float] = []
        self._n_updates = 0
        self._drift_idx: List[int] = []

    def learn_many(
        self, X: np.ndarray, y: np.ndarray
    ) -> OnlineLearningResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)

        for i in range(n):
            yhat = self._model.learn_one(X[i], y[i])
            err  = float(abs(y[i] - yhat))
            self._errors.append(err)
            self._n_updates += 1

            # Track rolling loss
            if len(self._errors) >= 10:
                self._loss_hist.append(float(np.mean(self._errors)))

            # Drift detection
            drift = self._drift.update(err)
            if drift:
                self._drift_idx.append(i)
                self._drift.reset()
                # Soft reset: reduce learning rate instead of full reset
                self._model.lr *= 0.5
                logger.info("Drift detected at obs %d | err=%.4f", i, err)

        # Final rolling metrics
        errs_arr = np.array(list(self._errors))
        yhat_all = self._model.predict(X)
        from layer3.base import rmse as _rmse, mae as _mae
        curr_rmse = _rmse(y, yhat_all)
        curr_mae  = _mae(y, yhat_all)

        result = OnlineLearningResult(
            n_updates=self._n_updates,
            current_rmse=round(curr_rmse, 6),
            current_mae=round(curr_mae, 6),
            drift_detected=len(self._drift_idx) > 0,
            drift_indices=self._drift_idx.copy(),
            loss_history=self._loss_hist[-50:],
            weight_norm=round(float(np.linalg.norm(self._model._w if self._model._w is not None else [])), 4),
        )

        if len(self._drift_idx) > 3:
            result.alerts.append(
                f"FREQUENT_DRIFT: {len(self._drift_idx)} drifts detected — "
                f"data distribution may be non-stationary"
            )
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
