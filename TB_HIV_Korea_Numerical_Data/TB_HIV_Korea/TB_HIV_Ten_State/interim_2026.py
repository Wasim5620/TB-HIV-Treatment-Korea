"""Check the model against the matched partial 2026 HIV-surveillance window."""
from datetime import date

import numpy as np
from scipy.stats import nbinom
from fit_model import NextYearHIVWindow


WINDOW = NextYearHIVWindow(date(2026, 1, 4), date(2026, 11, 21), 612 - 0)


def window_result(fit, sim):
    theta = fit["theta"]
    _, states, valid = sim(theta)
    if not valid:
        raise ArithmeticError("Invalid historical trajectory.")
    mu = WINDOW.expected(sim, states[-1], theta)
    size = fit["phi_hiv"]
    # One common multiplicative gamma effect for the reporting year. Given that
    # effect, diagnoses follow a Poisson process. Marginalising leaves the same
    # NB size for this one interval and changes the mean to its event integral.
    dist = nbinom(size, size / (size + mu))
    lo, hi = dist.interval(.95)
    return {"mean": mu, "observed": WINDOW.observed, "observed_minus_mean": WINDOW.observed - mu,
            "conditional_observation_interval_95": [int(lo), int(hi)],
            "negative_log_probability": -float(dist.logpmf(WINDOW.observed))}
