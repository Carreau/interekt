# -*- coding: utf-8 -*-
"""
Quantitative analysis of organ movements.

Pure functions, which neither read files nor display anything. They receive
time series and profiles as arrays, and return the estimated quantities.

Time units are "min", "hours", "days", or "image" when the images have no time.
These are internal codes: they must be translated only for display.
"""

from numpy import (array, abs, deg2rad, exp, flatnonzero, gradient, ma, nan,
                   nonzero, rad2deg, sign, sin, zeros_like)
from scipy.optimize import fmin

from new_libgravimacro import moving_average

# To convert a rate from (time unit)^-1 to h^-1. Without image times, rates are
# expressed per image.
PER_HOUR = {"min": 60, "hours": 1, "days": 1/24, "image": 1}


class AnalysisError(Exception):
    """An analysis is not possible.

    'code' tells why, so that the graphical interface can display a
    translated message.
    """
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def nb_valid(values):
    """Number of valid points along a profile, invalid ones being at the end."""
    valid = flatnonzero(~ma.getmaskarray(values))
    return valid.max() + 1 if len(valid) else 0


def first_index_after(times, t):
    """Index of the first time which is not before t (the last time if none)."""
    after = flatnonzero(times >= t)
    return after[0] if len(after) else len(times) - 1


def fit_range(times, t1, t2):
    """Return ordered bounds within the available times, and their indices."""
    t1, t2 = sorted((float(t1), float(t2)))
    t1 = min(max(t1, times.min()), times.max())
    t2 = min(max(t2, times.min()), times.max())
    return t1, t2, first_index_after(times, t1), first_index_after(times, t2)


###############################################################################
#                                  GROWTH                                     #
###############################################################################

def growth_rate(times, point_1, point_2, time_unit):
    """Growth rate from two points (time, length) on the growth curve.

    Returns a dictionary with the ordered points and the growth rate dL/dt,
    per hour (or per image).
    """
    (t1, L1), (t2, L2) = sorted((point_1, point_2), key=lambda point: point[0])
    t_min, t_max = times.min(), times.max()
    if t1 == t2:
        # add a tiny difference to avoid division by zero
        t2 = t1 + ((t_max - t_min) / 1000 or 1)
    dLdt = (L2 - L1) / (t2 - t1) * PER_HOUR[time_unit]

    # Indices associated with times t1 and t2
    i1, i2 = ["out" if t < t_min or t > t_max else int(first_index_after(times, t))
              for t in (t1, t2)]

    return {"L1": L1, "L2": L2, "t1": t1, "t2": t2, "i1": i1, "i2": i2,
            "dLdt": dLdt}


def fitted_lengths(times, growth_data, time_unit):
    """Lengths over time according to the linear growth fit."""
    rate = growth_data["dLdt"] / PER_HOUR[time_unit]
    return rate * (times - growth_data["t1"]) + growth_data["L1"]


def growth_zone(times, s, growth_data, time_unit, model, s_gz0=None):
    """Position and length of the growth zone.

    Parameters
    ----------
    s : 2-D masked array, (nb_times × nb_points)
        Arc lengths along the organ.
    growth_data : dict
        For the models with growth, it must contain the growth rate.
    model : {"AC", "ACE", "Linear growth"}
    s_gz0 : float
        Arc length at the beginning of the growth zone, at initial time.
        If None, use the previous estimation, or the base of the organ.

    Returns
    -------
    zone : dict
        "i_gz0" and "s_gz0": beginning of the growth zone at initial time,
        "Lgz": length of the growth zone, and "RER": Relative Elongation Rate
        (only for models with growth).
    s_gz : 1-D array
        Beginning of the growth zone at all times.
    L : 1-D array
        Length of the organ at all times, according to the model.
    """
    s_initial = s[0][:nb_valid(s[0])]
    if not len(s_initial):
        raise AnalysisError("organ not detected")

    if s_gz0 is None:
        i_gz0 = min(max(int(growth_data.get("i_gz0", 0)), 0), len(s_initial) - 1)
        s_gz0 = float(s_initial[i_gz0])
    else:
        s_gz0 = float(min(max(s_gz0, 0), s_initial.max()))
        i_gz0 = int(flatnonzero(s_initial >= s_gz0)[0])

    zone = {"i_gz0": i_gz0, "s_gz0": s_gz0}
    if model == "AC":
        # No growth: take the difference between the median length and the
        # beginning of the growth zone.
        L = zeros_like(times, dtype=float) + float(ma.median(s.max(axis=1)))
        s_gz = zeros_like(L) + s_gz0
        zone["Lgz"] = float(L[0] - s_gz0)
    else:
        if growth_data.get("dLdt") is None:
            raise AnalysisError("no growth rate")
        L = fitted_lengths(times, growth_data, time_unit)
        # The beginning of the growth zone moves as the organ grows.
        s_gz = s_gz0 + L - L[0]
        zone["Lgz"] = float(L[0] - s_gz0)
        zone["RER"] = float(growth_data["dLdt"] / zone["Lgz"]) if zone["Lgz"] else nan

    return zone, s_gz, L


###############################################################################
#                 GRAVICEPTIVE AND PROPRIOCEPTIVE SENSITIVITIES               #
###############################################################################

def reference_orientation(angles, tip_angles):
    """Return the angles as if the organ was initially oriented to the right.

    The angles depend on the global orientation of the plant. In the reference
    orientation, A(s = 0) = -90°. If the plant is oriented toward the left,
    A(s = 0) = 90°, and the sign of the angles is inverted.
    """
    orientation = -sign(angles[0].mean())
    return angles * orientation, tip_angles * orientation


def default_beta_range(times, tip_angles):
    """Automatic boundaries (times) for the estimation of beta."""
    i2 = tip_angles.argmax() - 2
    if i2 <= 0:
        return times[0], times[-1]
    return times[tip_angles[:i2].argmin()], times[i2]


def linear_fit(x, y, weights=None):
    """(Weighted) linear regression. Return the slope, the intercept and R².

    R² is -1 if it cannot be computed (perfect fit through two points).
    """
    if ma.count(y) < 2:
        raise AnalysisError("not enough points")
    fit, residuals = ma.polyfit(x, y, 1, w=weights, full=True)[:2]
    if len(residuals) == 0:
        return fit[0], fit[1], -1
    # 'polyfit' minimizes the sum of (w × residuals)²
    w2 = ma.ones(len(y)) if weights is None else weights**2
    y_mean = ma.average(y, weights=ma.array(w2, mask=ma.getmaskarray(y)))
    S_tot = ma.sum(w2 * (y - y_mean)**2)
    return fit[0], fit[1], (1 - residuals[0] / S_tot if S_tot else -1)


def fit_beta(times, angles, tip_angles, time_unit, model, t1, t2,
             Lgz=None, dLdt=None, mean_radius=None):
    r"""Estimation of the graviceptive sensitivity.

    The angles have to be in the reference orientation, see
    'reference_orientation'. 'angles' are in radians, 'tip_angles' in degrees.

    - AC model: β, from the length of the growth zone 'Lgz'.
      Bastien et al. (2013), https://doi.org/10.1073/pnas.1214301109
    - ACĖ model: dimensionless β̃, from the growth rate 'dLdt' and the mean
      radius. Bastien et al. (2014), https://doi.org/10.3389/fpls.2014.00136

    Returns
    -------
    beta_data : dict
    line : (slope, intercept) of the fitted tip angle
    """
    t1, t2, i1, i2 = fit_range(times, t1, t2)
    zone = slice(i1, i2)
    slope, intercept, R2 = linear_fit(times[zone], tip_angles[zone])

    # Like the growth rate, dA/dt has to be per hour.
    dAdt = abs(deg2rad(slope)) * PER_HOUR[time_unit]
    # mean angle of the organ at initial time
    angle_init = abs(angles[0].mean())

    beta_data = {"t1": t1, "t2": t2, "i1": i1, "i2": i2,
                 "Ainit": angle_init, "dAdt": dAdt, "R2": R2}
    if model == "AC":
        beta_data["beta"] = dAdt / (Lgz * sin(angle_init))
    else:
        beta_data["beta_tilde"] = mean_radius / sin(angle_init) * (dAdt / dLdt)
        beta_data["radius"] = mean_radius
    return beta_data, (slope, intercept)


def angle_deviations_from_base(angles, tip_angles):
    """Angle difference between the tip and the base over time, in degrees.

    It is positive when the organ bends upward, whatever its orientation.
    """
    # Temporal mean, then spatial mean at the base of the organ
    base_angle = ma.mean(rad2deg(angles).mean(axis=0)[:10])
    return (tip_angles - base_angle) * -sign(base_angle)


def default_gamma_range(times, angle_deviations):
    """Automatic boundaries (times) for the estimation of gamma."""
    try:
        i1 = angle_deviations.argmax() + 2
        negative = nonzero(ma.filled(angle_deviations[i1:] <= 0, False))[0]
        i2 = i1 + negative[0] - 3 if len(negative) else len(times) - 5
        if i2 - i1 < 2:
            raise IndexError
        return times[i1], times[i2]
    except IndexError:
        return times[0], times[-1]


def fit_gamma(times, angle_deviations, time_unit, t1, t2, RER=None):
    r"""Estimation of the proprioceptive sensitivity.

    The experiment is supposed to be the following:
        1. The plant is initially horizontal, and the clinostat is off.
        2. It bends upward. Graviception dominates.
        3. The clinostat is started. The plant only reacts to its own
           curvature, and straightens. This is pure proprioception.

    During the last phase, if the curvature is uniform along the organ,
        A_tip - A_base = A0 exp(-γ t).
    This exponential is adjusted between times 't1' and 't2'.

    If the Relative Elongation Rate 'RER' is given, the dimensionless γ̃ of the
    ACĖ model is computed as well.

    See Bastien et al. (2013), https://doi.org/10.1073/pnas.1214301109

    Returns
    -------
    gamma_data : dict
    line : (slope, intercept) of the fitted logarithm of the angle deviation
    """
    t1, t2, i1, i2 = fit_range(times, t1, t2)
    zone = slice(i1, i2)
    # The regression on the logarithm is biased in favor of small deviations.
    # The weights correct this bias, see
    # http://mathworld.wolfram.com/LeastSquaresFittingExponential.html
    slope, intercept, R2 = linear_fit(
        times[zone], ma.log(angle_deviations[zone]),
        weights=ma.sqrt(angle_deviations[zone]))

    gamma = -slope * PER_HOUR[time_unit]
    gamma_data = {"t1": t1, "t2": t2, "i1": i1, "i2": i2, "gamma": gamma, "R2": R2}
    if RER is not None:
        gamma_data["gamma_tilde"] = gamma / RER
    return gamma_data, (slope, intercept)


def fit_balance_number(s, angles, i_gz, Lgz, window_width):
    """Estimation of the balance number B of the AC model.

    At steady state, the angle decreases exponentially along the growth zone,
    with the convergence length Lc: A(s) = A0 exp(-s / Lc), and B = Lgz / Lc.

    See Bastien et al. (2013), https://doi.org/10.1073/pnas.1214301109

    Parameters
    ----------
    s, angles : 1-D masked arrays
        Arc length and angles (in radians) along the organ at steady state.
    i_gz : int
        Index of the beginning of the growth zone.
    Lgz : float
        Length of the growth zone.
    window_width : int
        Width of the window for smoothing the angles.

    Returns
    -------
    B, Lc, R2 : floats
    s_gz : 1-D array
        Arc length from the beginning of the growth zone.
    angles_gz : 1-D array
        Smoothed angles in the growth zone.
    """
    nb_points = nb_valid(angles)
    if nb_points < max(window_width, 3):
        raise AnalysisError("not enough points")
    s, angles = s[:nb_points], angles[:nb_points]
    i_gz = min(max(int(i_gz), 0), nb_points - 1)

    s_gz = ma.filled(s[i_gz:] - s[i_gz], nan)
    angles_gz = array(moving_average(angles, window_width=window_width)[i_gz:])
    normalized = angles_gz / angles_gz[0]
    # Only positive ratios are compatible with an exponential.
    valid = normalized > 0
    if valid.sum() < 3:
        raise AnalysisError("not enough points")
    x, y = s_gz[valid], normalized[valid]

    Lc = fmin(lambda p: abs(exp(-x / p[0]) - y).sum(), [1.0], disp=False)[0]
    R2 = 1 - ((exp(-x / Lc) - y)**2).sum() / ((y - y.mean())**2).sum()
    return Lgz / Lc, Lc, R2, s_gz, angles_gz


###############################################################################
#                             CURVING AND MARKS                               #
###############################################################################

def curving_rate(times, C_reg):
    """Time derivative of the curvature given on a regular grid."""
    # Smooth curvatures over time, before differentiating
    window_width = min(6, len(times))
    smoothed_C = zeros_like(C_reg)
    for i, C_s in enumerate(C_reg.T):  # loop over positions along the organ
        smoothed_C[:, i] = moving_average(C_s, window_width=window_width)
    return gradient(smoothed_C, times, axis=0)


def intersection_index(A, B, x, y):
    """Index of the first segment of the line (x, y) which intersects AB.

    Return None if the line and the segment AB do not intersect.
    """
    points = array([x, y], dtype=float).T
    if len(points) < 2:
        return None
    A, B = array(A, dtype=float), array(B, dtype=float)

    def side(P, Q, R):
        """On which side of the line PQ is R?"""
        u, v = Q - P, R - P
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0] > 0

    C, D = points[:-1], points[1:]
    intersect = (side(C, D, A) != side(C, D, B)) & (side(A, B, C) != side(A, B, D))
    indices = flatnonzero(intersect)
    return int(indices[0]) if len(indices) else None
