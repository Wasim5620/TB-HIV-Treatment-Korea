"""Calibrate one ordinary differential-equation model to Korean surveillance counts."""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from model import HIGH, LOW, NAMES, Simulation, integrate


ROOT = Path(__file__).resolve().parent
STARTS = ((15.6, .035, .205, .075, 5860.), (12.8, .10, .32, .22, 9000.))
SIZE_LO, SIZE_HI = np.log(.5), np.log(50_000.)
ART_ERAS = ((2012, 369.), (2015, 354.), (2018, 172.), (2021, 76.), (2024, 24.))
NB_OPTIONS = {"ftol": 1e-10, "gtol": 1e-5, "maxiter": 450, "finite_diff_rel_step": 1e-4}


def data_and_observations():
    data = np.genfromtxt(ROOT / "observations.csv", delimiter=",", names=True, encoding="utf-8-sig")
    years = data["year"].astype(int)
    observed = np.column_stack((data["tb_all_new"] - data["tb_foreign_new"], data["hiv_korean_new"]))
    if not np.array_equal(years, np.arange(2011, 2026)) or np.any(observed <= 0):
        raise ValueError("Expected positive Korean-national TB and HIV observations for 2011–2025.")
    return data, years, observed


def art_schedule(years, training_end):
    cutoffs, delays = np.array([era for era in ART_ERAS if era[0] <= training_end]).T
    positions = np.minimum(np.searchsorted(cutoffs, years), len(delays) - 1)
    return 365.25 / delays[positions]


@dataclass(frozen=True)
class NextYearHIVWindow:
    start: date
    last_day: date
    observed: int

    def expected(self, history, last_stock, theta):
        """Continue from 1 January, scoring diagnoses inside the inclusive dates."""
        year = 2011 + len(history.births)
        jan1 = date(year, 1, 1)
        if not jan1 <= self.start <= self.last_day < date(year+1, 1, 1):
            raise ValueError("Window must be in the first year following the annual fit.")
        if not isinstance(self.observed, (int, np.integer)) or self.observed < 0:
            raise ValueError("The partial HIV count must be a nonnegative integer.")
        days_in_year = (date(year+1, 1, 1) - jan1).days
        state = last_stock
        totals = None
        for start, end in ((jan1, self.start), (self.start, self.last_day + timedelta(days=1))):
            if start == end:
                continue
            duration = (end - start).days / days_in_year
            steps = int(np.ceil(duration * history.steps))
            elapsed = len(history.births) + (start - jan1).days / days_in_year
            times = elapsed + np.linspace(0., duration, 2 * steps + 1)
            beta_h = theta[2] * np.exp(-theta[3] * times)
            totals, states, valid = integrate(
                state, theta[0], beta_h, history.births[-1:], history.background[-1:],
                history.art[-1:], history.params, np.zeros(1), steps, duration)
            if not valid:
                return np.nan
            state = states[-1]
        return float(totals[0, 1])


def fit_nb_baseline(data, years, observed, steps, *, hiv_window=None, inputs=None):
    """Use one negative binomial likelihood with a size parameter for each series."""
    model = Simulation(data["births"], data["background_mortality"],
                       art_schedule(years, int(years[-1])), steps=steps, inputs=inputs)
    count = len(NAMES)

    def unpack(scaled):
        theta = LOW + scaled[:count] * (HIGH - LOW)
        sizes = np.exp(SIZE_LO + (SIZE_HI - SIZE_LO) * scaled[count:])
        return theta, sizes

    log_factorial = gammaln(observed + 1)

    def objective(scaled):
        theta, sizes = unpack(scaled)
        totals, stocks, valid = model(theta)
        if not valid:
            return 1e25
        means = np.maximum(totals[:, :2], 1e-9)
        log_probability = (gammaln(observed + sizes) - gammaln(sizes) - log_factorial
                           - sizes * np.log1p(means / sizes) - observed * np.log1p(sizes / means))
        nll = -float(log_probability.sum())
        if hiv_window is not None:
            mu = hiv_window.expected(model, stocks[-1], theta)
            if not np.isfinite(mu) or mu <= 0:
                return 1e25
            y, size = hiv_window.observed, sizes[1]
            nll -= (gammaln(y+size) - gammaln(size) - gammaln(y+1)
                    - size*np.log1p(mu/size) - y*np.log1p(size/mu))
        return nll

    bounds = [(0., 1.)] * (count + 2)
    starts = [np.r_[(np.asarray(guess) - LOW) / (HIGH - LOW), .70, .49] for guess in STARTS]
    fits = [minimize(objective, start, method="L-BFGS-B", jac="3-point", bounds=bounds,
                     options=NB_OPTIONS) for start in starts]
    best = min(fits, key=lambda fit: fit.fun)
    if not best.success:
        retry = minimize(objective, best.x, method="L-BFGS-B", jac="3-point", bounds=bounds,
                         options={**NB_OPTIONS, "finite_diff_rel_step": 3e-5, "maxls": 50})
        fits.append(retry)
        best = min(fits, key=lambda fit: fit.fun)
        tolerance = 1e-8 * max(1., abs(best.fun))
        converged = [fit for fit in fits if fit.success and fit.fun <= best.fun + tolerance]
        best = min(converged, key=lambda fit: fit.fun, default=best)
    theta, sizes = unpack(best.x)
    totals, _, valid = model(theta)
    if not best.success or not valid:
        raise ArithmeticError(f"Baseline calibration failed. {best.message}")

    errors = totals[:, :2] - observed
    tb_rmse, hiv_rmse = np.sqrt(np.mean(errors**2, axis=0))
    result = {
        "method": "NB",
        "negative_log_likelihood": best.fun,
        "converged": bool(best.success),
        "optimizer_message": str(best.message),
        "starts": len(fits),
        "successful_starts": sum(bool(fit.success) for fit in fits),
        "boundary_parameters": [key for key, value in zip(NAMES + ("phi_tb", "phi_hiv"), best.x)
                                if min(value, 1. - value) < 1e-5],
        **dict(zip(NAMES, theta.tolist())),
        "phi_tb": sizes[0], "phi_hiv": sizes[1], "theta": theta.tolist(),
        "tb_RMSE": tb_rmse, "hiv_RMSE": hiv_rmse,
        "historical_joint_NRMSE": np.sqrt(np.mean((errors / observed.mean(axis=0))**2)),
    }
    return model, result
