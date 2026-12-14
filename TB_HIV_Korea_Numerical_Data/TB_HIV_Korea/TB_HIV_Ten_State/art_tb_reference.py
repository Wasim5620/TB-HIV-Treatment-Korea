"""Enrollment threshold and weighted Poisson calibration under an ART risk reference."""
from typing import Callable, cast

import numpy as np
from scipy.optimize import brentq

from compare_calibrations import calibrate, observation_weights
from fit_model import art_schedule
from model import Simulation
from policy_projection import SEARCH_CAP


def enrollment_for_both(gap: Callable[[float], float], baseline_gap: float) -> float:
    """Solve for the first crossing as increasing effective enrollment lowers both endpoint rates."""
    if baseline_gap <= 0:
        return 0.
    high = 1.e-3  # Initial numerical bracket, doubled until a root is enclosed.
    while gap(high) > 0 and high < SEARCH_CAP:
        high = min(2 * high, SEARCH_CAP)
    if gap(high) > 0:
        return np.nan
    root = cast(float, brentq(gap, 0., high, xtol=1e-14))
    # Report a rate on the feasible side even when the interpolated root
    # misses equality by a few floating-point units.
    return root if gap(root) <= 0 else min(high, root + 1e-12)


def fit_weighted_ple(data, years, observed, inputs):
    """Repeat the full-period comparison's weighted Poisson fit for an ART risk reference."""
    sim = Simulation(data["births"], data["background_mortality"], art_schedule(years, years[-1]),
                     steps=24, inputs=inputs)
    fit, theta = calibrate(sim, observed, observation_weights(observed, "inverse_sqrt_global"), "PLE")
    totals, _, valid = sim(theta)
    if not valid:
        raise ArithmeticError("Invalid weighted Poisson history.")
    residuals = totals[:, :2] - observed
    rmses = np.sqrt(np.mean(residuals**2, axis=0))
    fit.update(method="PLE", theta=theta, tb_RMSE=rmses[0], hiv_RMSE=rmses[1],
               historical_joint_NRMSE=np.sqrt(np.mean((residuals / observed.mean(axis=0))**2)))
    return sim, fit
