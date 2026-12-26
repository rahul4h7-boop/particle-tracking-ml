"""Physics sanity checks: each simulator must reproduce its known scaling law."""
import numpy as np
import pytest

from spt.msd import ensemble_msd, fit_loglog, fit_noise, ta_msd
from spt.simulate import generate, sim_confined, sim_ctrw, sim_directed, sim_fbm


def ensemble_alpha(xy, lags=(5, 50)):
    msd = ensemble_msd(xy, lags[1])
    t = np.arange(1, lags[1] + 1)
    sl = slice(lags[0] - 1, lags[1])
    return np.polyfit(np.log(t[sl]), np.log(msd[sl]), 1)[0]


@pytest.mark.parametrize("alpha", [0.3, 1.0, 1.6])
def test_fbm_ensemble_msd_scales_as_t_alpha(alpha):
    rng = np.random.default_rng(0)
    xy = sim_fbm(np.full(3000, alpha), 100, rng)
    assert ensemble_alpha(xy) == pytest.approx(alpha, abs=0.05)


def test_fbm_unit_step_variance():
    rng = np.random.default_rng(1)
    d = np.diff(sim_fbm(np.full(2000, 0.5), 50, rng), axis=1)
    assert d.var() == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize("alpha", [0.4, 0.8])
def test_ctrw_ensemble_msd_is_anomalous(alpha):
    rng = np.random.default_rng(2)
    xy = sim_ctrw(np.full(4000, alpha), 400, rng)
    assert ensemble_alpha(xy, (20, 300)) == pytest.approx(alpha, abs=0.1)


def test_ctrw_time_averaged_msd_is_linear_weak_ergodicity_breaking():
    """Single-track TA-MSD of a CTRW is ~linear in lag even when alpha << 1."""
    rng = np.random.default_rng(3)
    xy = sim_ctrw(np.full(500, 0.4), 1000, rng)
    msd = ta_msd(xy, 20)
    moving = msd[:, 0] > 0
    assert np.median(fit_loglog(msd[moving])) > 0.8


def test_confined_stays_in_disc():
    rng = np.random.default_rng(4)
    r = np.full(200, 2.0)
    xy = sim_confined(r, 200, rng)
    assert np.linalg.norm(xy, axis=-1).max() <= 2.0 + 1e-9


def test_directed_drift_recovered():
    rng = np.random.default_rng(5)
    xy = sim_directed(np.full(2000, 0.5), 200, rng)
    v = (xy[:, -1] - xy[:, 0]) / 199
    assert np.linalg.norm(v, axis=1).mean() == pytest.approx(0.5, abs=0.03)


def test_noise_fit_recovers_alpha_with_localisation_noise():
    rng = np.random.default_rng(6)
    xy = sim_fbm(np.full(400, 0.5), 400, rng) + 1.0 * rng.standard_normal((400, 400, 2))
    msd = ta_msd(xy, 40)
    naive = np.median(fit_loglog(msd, 4))
    fitted = np.median(fit_noise(msd))
    assert abs(fitted - 0.5) < abs(naive - 0.5)  # naive fit is biased low by noise
    assert fitted == pytest.approx(0.5, abs=0.1)


def test_generate_balanced_and_shapes():
    rng = np.random.default_rng(7)
    ts = generate(10, 30, rng)
    assert ts.xy.shape == (40, 30, 2)
    assert np.bincount(ts.model).tolist() == [10, 10, 10, 10]
    assert np.isnan(ts.alpha[ts.model >= 2]).all()
    assert not np.isnan(ts.alpha[ts.model < 2]).any()
