"""
FlightPnL v2.0 — Layer 3 Base
Shared base class, result dataclass, and helpers for all ML models.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class MLResult:
    model_name:      str
    task:            str             # regression | classification | anomaly
    n_obs:           int  = 0
    n_features:      int  = 0
    feature_names:   List[str]               = field(default_factory=list)
    predictions:     Optional[np.ndarray]    = None
    pred_proba:      Optional[np.ndarray]    = None   # classification only
    residuals:       Optional[np.ndarray]    = None
    # Regression metrics
    rmse:            float = 0.0
    mae:             float = 0.0
    r_squared:       float = 0.0
    # Classification metrics
    accuracy:        float = 0.0
    f1:              float = 0.0
    # Shared
    feature_importance: Dict[str, float]     = field(default_factory=dict)
    hyperparams:     Dict[str, Any]          = field(default_factory=dict)
    train_time_s:    float = 0.0
    alerts:          List[str]               = field(default_factory=list)
    diagnostics:     Dict[str, Any]          = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model":    self.model_name,
            "task":     self.task,
            "n_obs":    self.n_obs,
            "metrics": {
                "rmse":       round(self.rmse, 6),
                "mae":        round(self.mae, 6),
                "r_squared":  round(self.r_squared, 4),
                "accuracy":   round(self.accuracy, 4),
                "f1":         round(self.f1, 4),
            },
            "feature_importance": {k: round(v, 4) for k, v in self.feature_importance.items()},
            "hyperparams":  self.hyperparams,
            "diagnostics":  self.diagnostics,
            "alerts":       self.alerts,
        }


# ── Shared metric helpers ─────────────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))

def f1_score(y_true: np.ndarray, y_pred: np.ndarray, pos=1) -> float:
    tp = int(((y_pred == pos) & (y_true == pos)).sum())
    fp = int(((y_pred == pos) & (y_true != pos)).sum())
    fn = int(((y_pred != pos) & (y_true == pos)).sum())
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (tp + fn + 1e-9)
    return float(2 * prec * rec / (prec + rec + 1e-9))

def train_test_split(X, y, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n   = len(y)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te], tr, te

def gini_impurity(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(1 - (probs ** 2).sum())

def mse_split(y: np.ndarray) -> float:
    return float(((y - y.mean()) ** 2).mean()) if len(y) > 0 else 0.0
