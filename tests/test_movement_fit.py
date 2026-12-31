"""Fit of the whole movement, on movements with known parameters."""

import numpy as np
import pytest

import movement_fit
from analysis import AnalysisError

L, BETA, GAMMA, S_GZ = 170., 0.6 / 170, 0.3, 34.
TIMES = np.arange(0, 12.1, 0.5)
S = np.linspace(0, L, 400)


def simulate(profile=lambda x: np.ones_like(x), beta=BETA, gamma=GAMMA):
    """Independent (Euler) simulation of the AC model for a horizontal organ.

    'profile' is the intensity of growth along the growth zone, from 0 to 1.
    """
    ds, dt = S[1], 0.01
    x = (S - S_GZ) / (L - S_GZ)
    zone = np.where(x > 0, profile(x), 0)
    C, result = np.zeros_like(S), []
    for i in range(round(TIMES[-1] / dt) + 1):
        A = np.pi/2 + np.concatenate(([0], np.cumsum((C[1:] + C[:-1]) / 2 * ds)))
        if i % 50 == 0:
            result.append(A)
        C = C + dt * zone * (-beta * np.sin(A) - gamma * C)
    noise = np.random.default_rng(0).normal(0, np.deg2rad(0.5), (len(TIMES), 25))
    return np.array([A + np.interp(S, np.linspace(0, L, 25), n)
                     for A, n in zip(result, noise)])


def fit(angles, times=TIMES, unit="hours", **kwargs):
    s = np.ma.array(np.tile(S, (len(times), 1)))
    return movement_fit.fit_movement(times, s, np.ma.array(angles), unit, **kwargs)[0]


@pytest.mark.parametrize("sign", [1, -1])  # organ oriented to the left or right
def test_known_parameters_are_found(sign):
    data = fit(sign * simulate())
    assert data["beta"] == pytest.approx(BETA, rel=0.03)
    assert data["gamma"] == pytest.approx(GAMMA, rel=0.03)
    assert data["Lgz"] == pytest.approx(L - S_GZ, rel=0.02)
    assert data["B"] == pytest.approx(BETA * (L - S_GZ) / GAMMA, rel=0.03)
    assert data["warning"] == ""


def test_rates_are_per_hour():
    angles = simulate()
    in_hours, in_minutes = fit(angles), fit(angles, TIMES * 60, "min")
    for key in ("beta", "beta_error", "gamma", "Lgz"):
        assert in_minutes[key] == pytest.approx(in_hours[key], rel=1e-3)


def test_wrong_model_is_reported():
    assert fit(simulate(lambda x: 2 * x))["warning"] == "misfit"


def test_motionless_organ_is_reported():
    assert fit(simulate(beta=0, gamma=0))["warning"] == "undetermined"


def test_time_range():
    data = fit(simulate(), t1=2, t2=8)
    assert (data["i1"], data["i2"]) == (4, 16)
    assert data["beta"] == pytest.approx(BETA, rel=0.05)
    with pytest.raises(AnalysisError, match="not enough points"):
        fit(simulate(), t1=2, t2=3)


def test_no_balance_number_without_proprioception():
    data = fit(simulate(gamma=0))
    assert data["warning"] == "undetermined"
    assert np.isnan(data["B"])


def test_delay_is_not_hidden_by_the_initial_shape():
    """The organ does not move during the first two hours."""
    angles = simulate()
    delayed = np.concatenate([np.repeat(angles[:1], 4, axis=0), angles[:-4]])
    data = fit(delayed, with_delay=False)
    assert data["warning"] and data["misfit"] > 1


@pytest.mark.parametrize("delay", [0, 1.5])
def test_delay_is_found(delay):
    """The delay increases from the tip to the base."""
    s = S[::4]
    angles = movement_fit.solve(TIMES, s, np.full(len(s), np.pi/2), BETA, GAMMA,
                                S_GZ, delay)
    angles = np.array([np.interp(S, s, A) for A in angles])
    noise = np.random.default_rng(0).normal(0, np.deg2rad(0.5), (len(TIMES), 25))
    angles += np.array([np.interp(S, np.linspace(0, L, 25), n) for n in noise])
    data = fit(angles)
    assert data["delay"] == pytest.approx(delay, abs=0.1)
    assert data["beta"] == pytest.approx(BETA, rel=0.03)
    assert data["gamma"] == pytest.approx(GAMMA, rel=0.03)
