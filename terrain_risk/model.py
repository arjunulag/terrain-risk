"""Predict the hidden 95th-percentile slope of a cell from coarse-map features.

Linear quantile regression (pinball loss). Aiming at a high quantile means the
model leans toward over-estimating danger rather than under-estimating it.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def fit_quantile(X: np.ndarray, y: np.ndarray, q: float = 0.9) -> np.ndarray:
    """Exact linear quantile regression as a linear program.

    minimise sum(q * u + (1 - q) * v)  s.t.  X b + u - v = y,  u, v >= 0
    """
    n, p = X.shape
    c = np.concatenate([np.zeros(2 * p), q * np.ones(n), (1 - q) * np.ones(n)])
    A_eq = np.hstack([X, -X, np.eye(n), -np.eye(n)])
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:p] - res.x[p : 2 * p]


def fit_quantile_sampled(X, y, q=0.9, n=3000, seed=0):
    """Fit on a random subsample so the LP stays small."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    return fit_quantile(X[idx], y[idx], q)


def predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ beta
