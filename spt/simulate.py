"""Simulators for 2-D single-particle trajectories.

Four motion models that are commonly used to describe molecules in living cells:

* ``fbm``      fractional Brownian motion. Correlated Gaussian steps; anomalous exponent
               alpha = 2H in (0, 2). alpha < 1 is subdiffusion (e.g. crowding, viscoelastic
               cytoplasm), alpha = 1 is ordinary Brownian motion, alpha > 1 is superdiffusion.
* ``ctrw``     continuous-time random walk. Gaussian jumps separated by heavy-tailed waiting
               times psi(t) ~ t^-(1+alpha), alpha in (0, 1) (e.g. transient binding/trapping).
               Non-ergodic: the time-averaged MSD of a single track does NOT scale as t^alpha.
* ``confined`` Brownian motion inside a reflecting disc (e.g. a receptor in a membrane corral).
* ``directed`` Brownian motion plus constant drift (e.g. motor-driven transport on a filament).

Every trajectory is sampled at unit frame interval, with per-axis diffusive step size 1, and
then corrupted with Gaussian localization noise, as a microscope would record it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODELS = ("fbm", "ctrw", "confined", "directed")


@dataclass
class TrajectorySet:
    """A batch of equal-length trajectories and their ground truth."""

    xy: np.ndarray        # (B, N, 2) observed positions (with localization noise)
    model: np.ndarray     # (B,) int index into MODELS
    alpha: np.ndarray     # (B,) anomalous exponent; NaN where the model has none
    noise: np.ndarray     # (B,) localization noise std, in units of the diffusive step
    param: np.ndarray     # (B,) model-specific parameter (confinement radius or drift speed)


# --------------------------------------------------------------------------------------
# Individual models
# --------------------------------------------------------------------------------------

def fgn(alpha: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fractional Gaussian noise (unit variance) via Davies-Harte circulant embedding.

    alpha: (B,) anomalous exponents in (0, 2). Returns (B, n) increments.
    """
    h2 = alpha[:, None]  # 2H
    k = np.arange(n + 1)[None, :].astype(float)
    gamma = 0.5 * (np.abs(k + 1) ** h2 - 2 * np.abs(k) ** h2 + np.abs(k - 1) ** h2)
    # first row of the 2n circulant: gamma_0..gamma_n, gamma_{n-1}..gamma_1
    c = np.concatenate([gamma, gamma[:, -2:0:-1]], axis=1)
    lam = np.fft.fft(c, axis=1).real
    lam = np.clip(lam, 0.0, None)  # tiny negative eigenvalues from round-off
    m = c.shape[1]
    w = rng.standard_normal((len(alpha), m)) + 1j * rng.standard_normal((len(alpha), m))
    z = np.fft.fft(np.sqrt(lam / m) * w, axis=1)
    return z.real[:, :n]


def sim_fbm(alpha: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    steps = np.stack([fgn(alpha, n - 1, rng), fgn(alpha, n - 1, rng)], axis=-1)
    return np.concatenate([np.zeros((len(alpha), 1, 2)), np.cumsum(steps, axis=1)], axis=1)


def sim_ctrw(alpha: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """CTRW with Pareto waiting times (minimum 1 frame) and N(0, 1) jumps per axis.

    The walker starts at a random point of its renewal process (a uniformly random first
    waiting time), so the first frame is not always a jump.
    """
    out = np.zeros((len(alpha), n, 2))
    t_obs = np.arange(n)
    for i, a in enumerate(alpha):
        # at most n jumps can happen in n frames because every waiting time is >= 1
        tau = rng.uniform(size=n + 1) ** (-1.0 / a)
        tau[0] *= rng.uniform()  # random phase of the first wait
        t_jump = np.cumsum(tau)
        jumps = rng.standard_normal((n + 1, 2))
        pos = np.vstack([np.zeros((1, 2)), np.cumsum(jumps, axis=0)])
        n_done = np.searchsorted(t_jump, t_obs, side="right")
        out[i] = pos[n_done]
    return out


def sim_confined(radius: np.ndarray, n: int, rng: np.random.Generator, substeps: int = 10) -> np.ndarray:
    """Brownian motion in a reflecting disc of the given radius (in step units)."""
    b = len(radius)
    r0 = radius * np.sqrt(rng.uniform(size=b))
    th = rng.uniform(0, 2 * np.pi, size=b)
    p = np.stack([r0 * np.cos(th), r0 * np.sin(th)], axis=1)
    out = np.empty((b, n, 2))
    out[:, 0] = p
    s = 1.0 / np.sqrt(substeps)
    for t in range(1, n):
        for _ in range(substeps):
            p = p + s * rng.standard_normal((b, 2))
            d = np.linalg.norm(p, axis=1)
            over = d > radius
            if over.any():
                # mirror back into the disc: new distance = 2R - d
                p[over] *= ((2 * radius[over] - d[over]) / d[over])[:, None]
        out[:, t] = p
    return out


def sim_directed(speed: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    th = rng.uniform(0, 2 * np.pi, size=len(speed))
    v = speed[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
    steps = rng.standard_normal((len(speed), n - 1, 2)) + v[:, None, :]
    return np.concatenate([np.zeros((len(speed), 1, 2)), np.cumsum(steps, axis=1)], axis=1)


# --------------------------------------------------------------------------------------
# Dataset generation
# --------------------------------------------------------------------------------------

ALPHA_RANGE = {"fbm": (0.2, 1.8), "ctrw": (0.2, 1.0)}
RADIUS_RANGE = (1.5, 6.0)     # disc radius / step size
SPEED_RANGE = (0.1, 1.0)      # drift per frame / step size (Peclet-like number)


def generate(
    n_per_model: int,
    length: int,
    rng: np.random.Generator,
    noise_range: tuple[float, float] = (0.0, 1.0),
) -> TrajectorySet:
    """Equal numbers of each model, all of one trajectory length."""
    xs, models, alphas, params = [], [], [], []
    for mi, name in enumerate(MODELS):
        nan = np.full(n_per_model, np.nan)
        if name == "fbm":
            a = rng.uniform(*ALPHA_RANGE["fbm"], n_per_model)
            xs.append(sim_fbm(a, length, rng)); alphas.append(a); params.append(nan)
        elif name == "ctrw":
            a = rng.uniform(*ALPHA_RANGE["ctrw"], n_per_model)
            xs.append(sim_ctrw(a, length, rng)); alphas.append(a); params.append(nan)
        elif name == "confined":
            r = rng.uniform(*RADIUS_RANGE, n_per_model)
            xs.append(sim_confined(r, length, rng)); alphas.append(nan); params.append(r)
        else:
            v = rng.uniform(*SPEED_RANGE, n_per_model)
            xs.append(sim_directed(v, length, rng)); alphas.append(nan); params.append(v)
        models.append(np.full(n_per_model, mi))
    xy = np.concatenate(xs)
    noise = rng.uniform(*noise_range, len(xy))
    xy = xy + noise[:, None, None] * rng.standard_normal(xy.shape)
    perm = rng.permutation(len(xy))
    return TrajectorySet(
        xy=xy[perm],
        model=np.concatenate(models)[perm],
        alpha=np.concatenate(alphas)[perm],
        noise=noise[perm],
        param=np.concatenate(params)[perm],
    )
