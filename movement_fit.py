# -*- coding: utf-8 -*-
"""
Estimation of β, γ and the growth zone from the whole movement of an organ.

The other estimations use a part of the recording only: the tip angle for β, a
phase on a clinostat for γ, one image for B. Here, the equation of the AC model
    ∂C/∂t = -β sin(A) - γ C    in the growth zone (C = ∂A/∂s: curvature)
is solved numerically, and its parameters are adjusted to the angles measured at
all points and all times.
See Bastien et al. (2013), https://doi.org/10.1073/pnas.1214301109

Real organs hardly move at first. The angle in the first term is therefore the
angle sensed some time before, with a delay which increases from the tip to the
base. This is not a part of the published model. On 29 wheat coleoptiles
(https://zenodo.org/records/1100953), it makes β much less dependent on the time
range, but the misfit remains well above the detection errors.

Limits:
- The orientation of the organ with respect to gravity must not change over the
  selected time range. In particular, it must not contain a clinostat phase.
- β and γ are supposed to be uniform in the growth zone, and the length
  of the organ to be constant.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares

from analysis import AnalysisError, PER_HOUR, fit_range

NB_POINTS = 80      # points along the organ
NB_STEPS = 400      # time steps over the whole range
MARGIN = 0.03       # fraction of the length ignored at both ends
MAX_DELAY = 0.5     # upper bound of the delay, per duration of the time range
SHAPE_WEIGHT = 2    # weight of the first image in the fit of the initial shape
SHAPE_DEGREE = 3    # degree of the polynomial describing the initial angles
MAX_RATE = 150      # upper bound of β × L and γ, per duration of the time range
# Above this misfit (see 'lasting_misfit'), in degrees, the model does not describe
# the movement well. On synthetic images, it is 0.3 to 0.5° when the model is
# right, and 0.9 to 1.1° when growth is not uniform in the growth zone.
MISFIT_THRESHOLD = 0.7


def solve(times, s, initial_angles, beta, gamma, s_gz, delay=0):
    """
    Angles A(t, s) according to the AC model, from the angles at times[0].

    's' has to be regularly spaced. Rates are per unit of 'times'. The reaction to
    gravity has a delay, which increases linearly from 0 at the tip to 'delay' at
    the base. No point moves before its delay has elapsed.
    """
    ds = s[1] - s[0]
    # Fraction of the cell around each point which is in the growth zone, for the
    # result to be a continuous function of 's_gz'. It weights the contribution
    # of the point to the angles, not its rate: otherwise, the curvature of a
    # partial cell would also reach steady state, and enlarge the growth zone.
    zone = np.clip((s - s_gz) / ds + 0.5, 0, 1)
    initial_curvature = np.gradient(initial_angles, ds)
    curvature = initial_curvature.copy()

    h = (times[-1] - times[0]) / NB_STEPS
    delay_steps = delay / h * (s[-1] - s) / (s[-1] - s[0])
    points = np.arange(len(s))
    history = np.empty((NB_STEPS + 1, len(s)))
    history[0] = initial_angles
    for i in range(NB_STEPS):
        # Angle sensed in the middle of the step, from the past angles
        position = i + 0.5 - delay_steps
        before = np.clip(np.floor(position).astype(int), 0, max(i - 1, 0))
        after = np.minimum(before + 1, i)
        sensed = history[before, points] + np.maximum(position - before, 0) * (
            history[after, points] - history[before, points])

        # Exact solution of dC/dt = -β sin(sensed) - γ C over the part of the
        # step which is after the delay
        duration = h * np.clip(i + 1 - delay_steps, 0, 1)
        decay = -np.expm1(-gamma * duration)
        gain = decay / gamma if gamma > 1e-9 else duration
        curvature = curvature * (1 - decay) - beta * np.sin(sensed) * gain

        change = zone * (curvature - initial_curvature)
        history[i + 1, 0] = initial_angles[0]
        history[i + 1, 1:] = initial_angles[1:] + np.cumsum(
            (change[1:] + change[:-1]) * (ds / 2))

    position = (times - times[0]) / h
    before = np.minimum(position.astype(int), NB_STEPS - 1)
    fraction = (position - before)[:, None]
    return history[before] * (1 - fraction) + history[before + 1] * fraction


def angles_on_grid(s, angles, s_grid):
    """Interpolate masked profiles of angles on the same grid."""
    result = []
    for s_i, angles_i in zip(s, angles):
        valid = ~(np.ma.getmaskarray(s_i) | np.ma.getmaskarray(angles_i))
        if valid.sum() < 2:
            raise AnalysisError("organ not detected")
        result.append(np.interp(s_grid, np.ma.getdata(s_i)[valid],
                                np.unwrap(np.ma.getdata(angles_i)[valid])))
    # The profiles of two images may differ by a whole turn.
    return np.unwrap(np.array(result), axis=0)


def standard_errors(jacobian, residuals, nb_blocks=6):
    """
    Standard errors which take into account that the residuals are correlated:
    all points of successive images are one block.

    They are lower bounds: they cover detection noise, but only a part of the
    natural irregularity of growth. The variability of a genotype has to be
    estimated from several plants.
    """
    nb_times = len(residuals)
    jacobian = jacobian.reshape(nb_times, -1, jacobian.shape[-1])
    blocks = np.array_split(np.arange(nb_times), min(nb_blocks, nb_times))
    scores = np.array([np.einsum("ijk,ij->k", jacobian[b], residuals[b])
                       for b in blocks])
    bread = np.linalg.pinv(np.einsum("ijk,ijl->kl", jacobian, jacobian))
    n = len(blocks)
    covariance = bread @ (scores.T @ scores) @ bread * n / max(n - 1, 1)
    variances = np.diag(covariance)
    # Rounding errors can give negative variances when the fit is degenerate.
    return np.sqrt(np.where(variances > 0, variances, np.nan))


def lasting_misfit(residuals):
    """
    Root mean square, in degrees, of the residuals which persist over 5
    successive images. Most of the detection noise averages out.
    """
    if len(residuals) >= 10:
        residuals = uniform_filter1d(residuals, 5, axis=0)
    return np.rad2deg(np.sqrt(np.mean(residuals**2)))


def fit_movement(times, s, angles, time_unit, t1=None, t2=None, with_delay=True):
    """
    Estimate β, γ, the beginning of the growth zone, and the delay of the reaction.

    Parameters
    ----------
    times : 1-D array
    s, angles : 2-D masked arrays (nb_times × nb_points)
        Arc lengths, and angles from the vertical in radians.
    t1, t2 : floats
        Time range of the fit, both included. By default, the whole recording.
    with_delay : bool
        If False, use the original AC model, without delay.

    Returns
    -------
    data : dict
        "beta" (per length and per hour), "gamma" (per hour), "s_gz", "Lgz",
        "delay" (at the base of the organ, in hours), "B", standard errors ("beta_error", "gamma_error", "Lgz_error"), "rms" and
        "misfit" (differences between measured and fitted angles, degrees), the time
        range ("t1", "t2", "i1", "i2") and "warning": "", "misfit" or "undetermined".
    s_grid : 1-D array
    measured, fitted : 2-D arrays, angles in radians in the time range
    """
    times = np.asarray(times, dtype=float)
    t1, t2, i1, i2 = fit_range(times, times[0] if t1 is None else t1,
                               times[-1] if t2 is None else t2)
    zone = slice(i1, i2 + 1)
    t = times[zone]
    if len(t) < 4:
        raise AnalysisError("not enough points")

    L = float(np.ma.median(s[zone].max(axis=1)))
    s_grid = np.linspace(MARGIN * L, (1 - MARGIN) * L, NB_POINTS)
    measured = angles_on_grid(s[zone], angles[zone], s_grid)
    duration = t[-1] - t[0]

    # The initial shape is adjusted too, as a polynomial. Taking the angles
    # measured on the first image instead would bias β and γ by about 5%,
    # because the model would have to keep their errors. The shape is kept close
    # to the first image, or it would hide a delay of the reaction.
    basis = np.polynomial.legendre.legvander(np.linspace(-1, 1, NB_POINTS), SHAPE_DEGREE)
    shape = np.linalg.lstsq(basis, measured[0], rcond=None)[0]

    def model(p):
        return solve(t, s_grid, basis @ p[4:], p[0] / (L * duration),
                     p[1] / duration, p[2] * L, p[3] * duration)

    # Parameters without dimension: β L T, γ T, s_gz / L, delay / T, initial shape.
    free = [np.inf] * len(shape)
    max_delay = MAX_DELAY if with_delay else 1e-9
    bounds = ([0, 0, 0, 0] + [-np.inf] * len(shape),
              [MAX_RATE, MAX_RATE, 0.95, max_delay] + free)

    def differences(p):
        return np.concatenate([(model(p) - measured).ravel(),
                               SHAPE_WEIGHT * (basis @ (p[4:] - shape))])

    results = [least_squares(differences, [*start, *shape],
                             bounds=bounds, x_scale=[1, 1, .1, .1] + [.1] * len(shape),
                             diff_step=[1e-3] * 4 + [1e-4] * len(shape))
               for start in ([3, 1, .1, .1 * max_delay], [3, 3, .5, .4 * max_delay])]  # local minima are possible
    best = min(results, key=lambda result: result.cost)
    fitted = model(best.x)
    residuals = fitted - measured
    errors = standard_errors(best.jac[:residuals.size], residuals)[:3]

    per_hour = PER_HOUR[time_unit]
    units = np.array([per_hour / (L * duration), per_hour / duration, L])
    beta, gamma, s_gz = best.x[:3] * units
    beta_error, gamma_error, s_gz_error = errors * units
    Lgz = L - s_gz
    data = {"t1": t1, "t2": t2, "i1": i1, "i2": i2,
            "beta": beta, "beta_error": beta_error,
            "gamma": gamma, "gamma_error": gamma_error,
            "delay": best.x[3] * duration / per_hour,
            "s_gz": s_gz, "Lgz": Lgz, "Lgz_error": s_gz_error,
            "B": beta * Lgz / gamma if gamma > 0 else np.nan,
            "rms": np.rad2deg(np.sqrt(np.mean(residuals**2))),
            "misfit": lasting_misfit(residuals)}

    # At a bound, the errors are meaningless. If γ is null, B is infinite.
    at_bound = (best.x[:2] > 0.99 * MAX_RATE) | (best.x[:2] < 0.01)
    # An error which is not a number means that the parameter is undetermined.
    determined = (not at_bound.any() and beta_error <= beta / 2
                  and gamma_error <= max(gamma, 0.1 * per_hour / duration) / 2)
    if not determined:
        data["B"] = np.nan
    data["warning"] = ("undetermined" if not determined else
                       "misfit" if data["misfit"] > MISFIT_THRESHOLD else "")
    return data, s_grid, measured, fitted
