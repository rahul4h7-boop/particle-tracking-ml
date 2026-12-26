"""Hand-engineered, physically interpretable features of a trajectory.

All features are computed after rescaling each track by the RMS of its frame-to-frame
displacements, so they describe the *shape* of the motion and not its overall speed.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from .msd import default_max_lag, fit_loglog, fit_noise, ta_msd


def normalise(xy: np.ndarray) -> np.ndarray:
    d = np.diff(xy, axis=1)
    rms = np.sqrt((d ** 2).sum(-1).mean(1))
    return (xy - xy[:, :1]) / np.maximum(rms, 1e-12)[:, None, None]


def _autocorr(x: np.ndarray, lag: int) -> np.ndarray:
    """Autocorrelation at one lag along axis 1, per row."""
    x = x - x.mean(1, keepdims=True)
    num = (x[:, lag:] * x[:, :-lag]).mean(1)
    return num / np.maximum((x ** 2).mean(1), 1e-12)


def features(xy: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """xy: (B, N, 2) of a single length. Returns (B, F) features and their names."""
    b, n, _ = xy.shape
    xy = normalise(xy)
    d = np.diff(xy, axis=1)                    # steps (B, N-1, 2)
    step = np.linalg.norm(d, axis=-1)          # step lengths (B, N-1)
    f: dict[str, np.ndarray] = {}

    # --- MSD shape -----------------------------------------------------------------
    L = default_max_lag(n)
    msd = ta_msd(xy, L)
    f["msd_slope_1_4"] = fit_loglog(msd, 4)
    f["msd_slope_all"] = fit_loglog(msd)
    f["msd_alpha_noisefit"] = fit_noise(msd)
    half = max(2, L // 2)
    # slope between lag L/2 and lag L: drops towards 0 when a confined particle hits its walls
    f["msd_slope_late"] = np.log(msd[:, L - 1] / msd[:, half - 1]) / np.log(L / half)
    f["msd_ratio_end"] = np.log(msd[:, -1] / (L * msd[:, 0]))      # 0 for Brownian
    f["msd_ratio_2"] = np.log(msd[:, 1] / (2 * msd[:, 0]))          # short-time curvature / noise

    # --- step-increment statistics ------------------------------------------------------
    for lag in (1, 2, 3):
        f[f"vacf_{lag}"] = 0.5 * (_autocorr(d[..., 0], lag) + _autocorr(d[..., 1], lag))
    f["step_len_acf_1"] = _autocorr(step, 1)                        # bursty / trapping
    f["kurt_dx"] = 0.5 * (kurtosis(d[..., 0], axis=1) + kurtosis(d[..., 1], axis=1))
    rms = np.sqrt((step ** 2).mean(1))
    f["frac_small_steps"] = (step < 0.3 * rms[:, None]).mean(1)       # CTRW waiting periods
    f["max_step_ratio"] = step.max(1) / rms
    f["gauss_param_1"] = (step ** 4).mean(1) / (2 * (step ** 2).mean(1) ** 2) - 1

    # --- directionality ---------------------------------------------------------------
    mean_step = d.mean(1)
    f["drift_snr"] = np.linalg.norm(mean_step, axis=1) * np.sqrt(n - 1) / rms
    v1, v2 = d[:, :-1], d[:, 1:]
    cos_turn = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-12)
    f["mean_cos_turn"] = cos_turn.mean(1)
    net = np.linalg.norm(xy[:, -1] - xy[:, 0], axis=1)
    f["straightness"] = net / step.sum(1)
    f["efficiency"] = net ** 2 / ((n - 1) * (step ** 2).sum(1))

    # --- spatial extent / confinement -----------------------------------------------------
    c = xy - xy.mean(1, keepdims=True)
    gxx = (c[..., 0] ** 2).mean(1); gyy = (c[..., 1] ** 2).mean(1); gxy = (c[..., 0] * c[..., 1]).mean(1)
    tr = gxx + gyy
    disc = np.sqrt(np.maximum((gxx - gyy) ** 2 + 4 * gxy ** 2, 0))
    l1, l2 = (tr + disc) / 2, (tr - disc) / 2
    f["log_rg2_per_step"] = np.log(tr / (n - 1))                     # shrinks for confined/subdiffusive
    f["asymmetry"] = (l1 - l2) ** 2 / np.maximum(tr ** 2, 1e-12)
    f["max_excursion"] = np.linalg.norm(c, axis=-1).max(1) / np.sqrt(n - 1)
    # fraction of the track spent far from the centre: low for a particle bouncing in a disc
    rad = np.linalg.norm(c, axis=-1)
    f["radial_cv"] = rad.std(1) / np.maximum(rad.mean(1), 1e-12)

    f["log_length"] = np.full(b, np.log(n))
    names = list(f)
    return np.column_stack([f[k] for k in names]), names
