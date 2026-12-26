"""Classical mean-squared-displacement (MSD) analysis, the standard method in the field.

Two baselines for estimating the anomalous exponent alpha from one trajectory:

1. ``fit_loglog``  straight-line fit of log TA-MSD vs log lag over the first lags. This is what
                   most SPT papers do.
2. ``fit_noise``   fits MSD(tau) = A * tau^alpha + c, where the offset c absorbs localization
                   noise (c = 4 sigma^2 in 2-D). Solved by a grid over alpha with non-negative
                   least squares for (A, c) at each alpha.
"""
from __future__ import annotations

import numpy as np


def ta_msd(xy: np.ndarray, max_lag: int) -> np.ndarray:
    """Time-averaged MSD for lags 1..max_lag. xy: (B, N, 2) -> (B, max_lag)."""
    out = np.empty((xy.shape[0], max_lag))
    for lag in range(1, max_lag + 1):
        d = xy[:, lag:] - xy[:, :-lag]
        out[:, lag - 1] = (d ** 2).sum(-1).mean(1)
    return out


def default_max_lag(n: int) -> int:
    """Common rule of thumb: use lags up to ~N/4 (but at least 4) so averages stay reliable."""
    return max(4, n // 4)


def fit_loglog(msd: np.ndarray, n_lags: int | None = None) -> np.ndarray:
    lags = np.arange(1, msd.shape[1] + 1)
    if n_lags is not None:
        lags, msd = lags[:n_lags], msd[:, :n_lags]
    x = np.log(lags)
    y = np.log(np.maximum(msd, 1e-12))
    xc = x - x.mean()
    return ((y - y.mean(1, keepdims=True)) * xc).sum(1) / (xc ** 2).sum()


ALPHA_GRID = np.linspace(0.02, 2.0, 100)


def fit_noise(msd: np.ndarray) -> np.ndarray:
    """Fit A*tau^alpha + c (A, c >= 0), minimising relative squared error."""
    lags = np.arange(1, msd.shape[1] + 1, dtype=float)
    w = 1.0 / np.maximum(msd, 1e-12)  # relative error weights (B, L)
    best_err = np.full(msd.shape[0], np.inf)
    best_a = np.full(msd.shape[0], np.nan)
    for a in ALPHA_GRID:
        f = lags ** a
        # weighted normal equations for y ~ A f + c, per trajectory
        s_ff = (w ** 2 * f ** 2).sum(1); s_f1 = (w ** 2 * f).sum(1); s_11 = (w ** 2).sum(1)
        s_fy = (w ** 2 * f * msd).sum(1); s_1y = (w ** 2 * msd).sum(1)
        det = s_ff * s_11 - s_f1 ** 2
        A = (s_fy * s_11 - s_1y * s_f1) / det
        c = (s_ff * s_1y - s_f1 * s_fy) / det
        # enforce c >= 0 (noise variance cannot be negative): refit A alone where violated
        neg = c < 0
        A = np.where(neg, s_fy / s_ff, A)
        c = np.where(neg, 0.0, c)
        A = np.maximum(A, 1e-12)
        err = (w ** 2 * (msd - A[:, None] * f - c[:, None]) ** 2).sum(1)
        better = err < best_err
        best_err[better] = err[better]
        best_a[better] = a
    return best_a


def ensemble_msd(xy: np.ndarray, max_lag: int) -> np.ndarray:
    """Ensemble-averaged MSD from the first frame: <|r(t) - r(0)|^2> over trajectories."""
    d = xy[:, 1 : max_lag + 1] - xy[:, :1]
    return (d ** 2).sum(-1).mean(0)
