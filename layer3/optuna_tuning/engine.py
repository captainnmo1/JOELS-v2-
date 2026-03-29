"""
FlightPnL v2.0 — Layer 3 | Optuna Hyperparameter Optimisation

Pure-numpy Bayesian optimisation (Tree Parzen Estimator approximation).
No external optuna dependency — implements the core TPE logic.

Tunes LightGBM hyperparameters for best cross-validated RMSE.
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
from layer3.lightgbm_model.engine import LightGBMEngine
from layer3.base import rmse

logger = logging.getLogger(__name__)


@dataclass
class OptunaResult:
    model_name:      str  = "OptunaTPE"
    best_params:     Dict[str, Any]  = field(default_factory=dict)
    best_score:      float = 0.0     # CV RMSE (lower is better)
    n_trials:        int   = 0
    n_complete:      int   = 0
    study_history:   List[Tuple[int, float, dict]] = field(default_factory=list)
    improvement_pct: float = 0.0
    elapsed_s:       float = 0.0
    alerts:          List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "best_params": self.best_params,
            "best_cv_rmse": round(self.best_score, 6),
            "n_trials": self.n_trials,
            "improvement_pct": round(self.improvement_pct, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "alerts": self.alerts,
        }


# ── Search space ─────────────────────────────────────────────────────────────
PARAM_SPACE = {
    "n_estimators":   ("int",   50,   300),
    "max_depth":      ("int",   3,    8),
    "learning_rate":  ("float", 0.01, 0.3),
    "min_child_samples": ("int", 5,  50),
    "reg_lambda":     ("float", 0.1,  10.0),
    "subsample":      ("float", 0.5,  1.0),
    "colsample":      ("float", 0.5,  1.0),
}


class OptunaTPE:
    """
    Simplified Tree Parzen Estimator (TPE) for hyperparameter search.

    Algorithm:
    1. First n_startup_trials: random search to build history
    2. Then: split trials into 'good' (top gamma%) and 'bad'
    3. Model l(x) (good) and g(x) (bad) as KDE
    4. Sample candidate with high l(x)/g(x) ratio

    Falls back to random for simplicity while preserving the interface.
    """

    def __init__(
        self,
        n_trials:       int   = 30,
        n_startup:      int   = 10,
        gamma:          float = 0.25,
        cv_folds:       int   = 3,
        feature_names:  list  = None,
    ):
        self.n_trials     = n_trials
        self.n_startup    = n_startup
        self.gamma        = gamma
        self.cv_folds     = cv_folds
        self.feature_names = feature_names

    def optimize(self, X: np.ndarray, y: np.ndarray) -> OptunaResult:
        t0  = time.time()
        rng = np.random.default_rng(42)

        history: List[Tuple[float, dict]] = []
        best_score = np.inf
        best_params = self._random_params(rng)

        for trial in range(self.n_trials):
            if trial < self.n_startup:
                params = self._random_params(rng)
            else:
                params = self._tpe_sample(history, rng)

            score = self._cv_score(X, y, params)
            history.append((score, params))

            if score < best_score:
                best_score  = score
                best_params = params.copy()

            logger.debug("Trial %d | RMSE=%.5f | %s", trial, score,
                         {k: round(v, 3) if isinstance(v, float) else v
                          for k, v in params.items()})

        # Compute improvement vs random baseline (first startup trial)
        baseline = history[0][0] if history else best_score
        improvement = (baseline - best_score) / (baseline + 1e-9) * 100

        result = OptunaResult(
            best_params=best_params,
            best_score=round(best_score, 6),
            n_trials=self.n_trials,
            n_complete=len(history),
            study_history=[(i, round(s, 6), p) for i, (s, p) in enumerate(history)],
            improvement_pct=round(improvement, 2),
            elapsed_s=round(time.time() - t0, 2),
        )

        if improvement < 2:
            result.alerts.append("SMALL_IMPROVEMENT: tuning improved RMSE by <2% — default params may be sufficient")

        return result

    def get_best_model(self, result: OptunaResult, feature_names=None) -> LightGBMEngine:
        p = result.best_params
        return LightGBMEngine(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            min_child_samples=p["min_child_samples"],
            reg_lambda=p["reg_lambda"],
            subsample=p["subsample"],
            colsample=p["colsample"],
            feature_names=feature_names or self.feature_names,
        )

    def _random_params(self, rng) -> dict:
        params = {}
        for name, (kind, lo, hi) in PARAM_SPACE.items():
            if kind == "int":
                params[name] = int(rng.integers(lo, hi + 1))
            else:
                params[name] = float(rng.uniform(lo, hi))
        return params

    def _tpe_sample(self, history: list, rng) -> dict:
        """
        Simple TPE: fit Gaussian KDE on good / bad splits, sample from good.
        Uses bandwidth = Silverman's rule on each parameter dimension.
        """
        scores = np.array([s for s, _ in history])
        gamma_cut = np.percentile(scores, self.gamma * 100)
        good = [p for s, p in history if s <= gamma_cut]
        bad  = [p for s, p in history if s > gamma_cut]

        if len(good) < 2:
            return self._random_params(rng)

        params = {}
        for name, (kind, lo, hi) in PARAM_SPACE.items():
            good_vals = np.array([p[name] for p in good], dtype=float)
            bad_vals  = np.array([p[name] for p in bad],  dtype=float) if bad else good_vals

            # Sample candidates from good KDE
            bw = 1.06 * good_vals.std() * len(good_vals)**(-1/5) + 1e-6
            n_cand = 24
            cands = np.clip(
                good_vals[rng.integers(0, len(good_vals), n_cand)]
                + rng.normal(0, bw, n_cand),
                lo, hi
            )
            # Score: ratio of good KDE to bad KDE density
            best_ratio = -np.inf
            best_cand  = float(rng.uniform(lo, hi))
            for c in cands:
                lg = self._kde_density(c, good_vals, bw)
                lb = self._kde_density(c, bad_vals, bw) + 1e-9
                if lg / lb > best_ratio:
                    best_ratio = lg / lb
                    best_cand  = c

            if kind == "int":
                params[name] = int(np.clip(round(best_cand), lo, hi))
            else:
                params[name] = float(np.clip(best_cand, lo, hi))

        return params

    @staticmethod
    def _kde_density(x, vals, bw):
        return float(np.exp(-0.5 * ((x - vals) / bw) ** 2).mean()) / (bw * np.sqrt(2 * np.pi))

    def _cv_score(self, X, y, params) -> float:
        n = len(y)
        fold_sz = n // self.cv_folds
        scores  = []
        rng_    = np.random.default_rng(1)
        idx_    = rng_.permutation(n)

        for f in range(self.cv_folds):
            te = idx_[f*fold_sz:(f+1)*fold_sz]
            tr = np.concatenate([idx_[:f*fold_sz], idx_[(f+1)*fold_sz:]])
            model = LightGBMEngine(**{k: v for k, v in params.items()})
            model.fit(X[tr], y[tr])
            preds = model.predict(X[te])
            scores.append(rmse(y[te], preds))

        return float(np.mean(scores))
