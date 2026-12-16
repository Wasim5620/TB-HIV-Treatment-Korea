"""Data preparation and two-start calibration adapted from the ten-state study."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import gammaln
from model import InvalidRecentStock, HIGH, LOW, NAMES, Simulation, validate

ROOT = Path(__file__).resolve().parent
STARTS = ((15.6, .035, .205, .075, 5860.), (12.8, .10, .32, .22, 9000.))
SIZE_LO, SIZE_HI = np.log(.5), np.log(50_000.)
ART_ERAS = ((2012, 369.), (2015, 354.), (2018, 172.), (2021, 76.), (2024, 24.))


def data_and_observations():
    data = np.genfromtxt(ROOT / "data" / "observations.csv", delimiter=",", names=True, encoding="utf-8-sig")
    years = data["year"].astype(int)
    observed = np.column_stack((data["tb_all_new"] - data["tb_foreign_new"], data["hiv_korean_new"]))
    if not np.array_equal(years, np.arange(2011, 2026)) or np.any(observed <= 0):
        raise ValueError("Expected positive Korean-national TB and HIV observations for 2011–2025.")
    return data, years, observed


def art_schedule(years, training_end):
    cutoffs, delays = np.array([era for era in ART_ERAS if era[0] <= training_end]).T
    positions = np.minimum(np.searchsorted(cutoffs, years), len(delays) - 1)
    return 365.25 / delays[positions]


def negative_binomial_loss(y, mean, size):
    return (gammaln(size) + gammaln(y + 1.) - gammaln(y + size)
            + size * np.log1p(mean / size) + y * np.log1p(size / mean))


def update_sizes(y, means, weights):
    """Profile one dispersion per disease with the same bounds as the baseline fit."""
    sizes = []
    for series in range(y.shape[1]):
        def loss(log_size):
            return weights[:, series] @ negative_binomial_loss(
                y[:, series], means[:, series], np.exp(log_size))

        opt = minimize_scalar(loss, bounds=(SIZE_LO, SIZE_HI), method="bounded",
                              options={"xatol": 1e-7})
        if not opt.success:
            raise ArithmeticError("Failed to profile a negative binomial size.")
        log_size = min((opt.x, SIZE_LO, SIZE_HI), key=loss)
        sizes.append(np.exp(log_size))
    return np.asarray(sizes)


def calibrate(model, observed, method="NB", warm=None, search=None, weights=None):
    if method not in ("NB", "PLE", "WLSQ"):
        raise ValueError("Specify NB, PLE or WLSQ.")
    weights = np.ones_like(observed) if weights is None else np.asarray(weights,float)
    if weights.shape != observed.shape or not np.all(np.isfinite(weights) & (weights>0)):
        raise ValueError('One positive finite weight per observation is required.')
    # With latency, beta_T describes acquisitions. Re-scale its search interval
    # by the baseline rapid fraction and eligible pool before estimating it anew.
    cfg = model.inputs
    low, high, starts = LOW.copy(), HIGH.copy(), np.array(STARTS)
    if cfg.latency:
        scale = cfg.rapid_fraction * (1 - cfg.initial_latent_fraction)
        if scale <= 0:
            raise ValueError("Calibration requires a positive rapid branch and uninfected pool.")
        low[0], high[0] = .001, HIGH[0] / scale
        starts[:, 0] = np.array([6., 11.]) / scale
    names = NAMES
    if cfg.tb_trend:
        names = NAMES + ("tb_pressure_decay",)
        low, high = np.r_[low, 0.], np.r_[high, .25]
        starts = np.column_stack((starts, [.01, .035]))
        if not cfg.latency:
            starts[0, 0], starts[0, -1] = 11.78, .0001

    if cfg.reactivation_trend:
        names += ("reactivation_decay",)
        low, high = np.r_[low, 0.], np.r_[high, .25]
        starts = np.column_stack((np.vstack((starts, starts)), [.001, .02, .08, .15]))
        if cfg.tb_trend:
            starts[2:, -2] = [.025, .0001]

    if search is not None:
        # Optional explicit parameterization for the separate acquisition profiles.
        names, low, high, starts = search
        if not (len(names) == len(low) == len(high) == starts.shape[1]):
            raise ValueError("Inconsistent profile dimensions.")
    # For repeated refits, start at the full-sample solution, adjusted for pool size.
    if warm is not None:
        starts = np.clip(np.atleast_2d(warm),low+1.e-8,high-1.e-8)

    # A signed deviance residual gives least_squares the same minimizer as the
    # (weighted) log likelihood for Poisson and, conditional on size, for NB.
    sqrt_weights = np.sqrt(weights)
    def means_at(x):
        try:
            annual, _, valid = model(low + (high - low) * x)
        except InvalidRecentStock:
            return None
        return np.maximum(annual[:, :2], 1e-10) if valid else None

    def solve_means(start, sizes):
        def residual(x):
            means = means_at(x)
            if means is None:
                return np.full(observed.size, 1e20)
            delta = means - observed
            if method == "WLSQ":
                values = delta
            else:
                dev = observed * np.log(observed / means)
                if method == "PLE":
                    dev += delta
                else:
                    dev += (observed + sizes) * np.log1p(delta / (sizes + observed))
                values = np.sign(delta) * np.sqrt(2 * np.maximum(dev, 0.))
            return (sqrt_weights * values).ravel()

        return least_squares(residual, start, bounds=(0., 1.), ftol=3e-11,
                             xtol=3e-11, gtol=1e-8, max_nfev=300, x_scale="jac")

    fits = []
    for guess in starts:
        x = (guess - low) / (high - low)
        if means_at(x) is None:
            # Reject infeasible initialization, retry with fewer untreated cases.
            if 'initial_untreated_tb_fraction' not in names:
                continue
            x[list(names).index('initial_untreated_tb_fraction')] = 0.01
            if means_at(x) is None:
                continue
        sizes = np.array([300., 600.])
        previous = np.inf
        for iteration in range(1, 41):
            opt = solve_means(x, sizes)
            means = means_at(opt.x)
            if not opt.success or means is None:
                break
            x = opt.x
            if method == "NB":
                sizes = update_sizes(observed, means, weights)
                value = np.sum(weights * negative_binomial_loss(observed, means, sizes))
                # Both blocks must converge under the original NB objective.
                if abs(value - previous) > 3e-10 * (1 + abs(value)):
                    previous = value
                    continue
            else:
                value = 2 * opt.cost
            fits.append((float(value), x, sizes.copy(), iteration))
            break
    if not fits:
        raise ArithmeticError(f"No converged, valid solution for {method}.")
    value, x, sizes, iterations = min(fits, key=lambda fit: fit[0])
    bound_names = [name for name, v in zip(names, x) if min(v, 1-v) < 1e-5]
    theta = low + (high - low) * x
    result = {
        "objective": value, "converged": True, "starts": len(starts),
        "successful_starts": len(fits), "successful_start_objective_range": np.ptp([f[0] for f in fits]),
        "optimizer_cycles": iterations, "parameter_count": len(theta) + 2 * (method == "NB"),
        **dict(zip(names, theta)), "phi_tb": np.nan, "phi_hiv": np.nan,
    }
    if method == "NB":
        result.update(phi_tb=sizes[0], phi_hiv=sizes[1])
        bound_names += [name for name, size in zip(("phi_tb", "phi_hiv"), sizes)
                        if min(np.log(size)-SIZE_LO, SIZE_HI-np.log(size)) < 1e-5]
    result["boundary_parameters"] = ", ".join(bound_names)
    return result, theta



def history(cfg, n=15, steps=24, method="NB"):
    data, years, observed = data_and_observations()
    end = int(years[n - 1])
    arrays = data["births"][:n], data["background_mortality"][:n], art_schedule(years[:n], end)
    model = Simulation(*arrays, inputs=cfg, steps=steps)
    train = observed[:n]
    fit, theta = calibrate(model, train, method)
    events, stocks, valid = model(theta)
    if not valid:
        raise ArithmeticError("Invalid fitted trajectory")
    validate(events, stocks, model.births)
    error = events[:, :2] - train
    fit["tb_rmse"], fit["hiv_rmse"] = np.sqrt(np.mean(error ** 2, axis=0))
    fit["joint_nrmse_pct"] = 100 * np.sqrt(np.mean((error / train.mean(axis=0)) ** 2))
    return fit, theta, events, stocks, tuple(float(a[-1]) for a in arrays)


def project(cfg, theta, start, last, years=10, elapsed=15, steps=24, enrollment=0.):
    model = Simulation(*(np.full(years, value) for value in last), inputs=cfg,
                       steps=steps, enrollment=enrollment)
    events, stocks, valid = model(theta, start, elapsed)
    if not valid:
        raise ArithmeticError("Invalid projection")
    validate(events, stocks, model.births)
    midyear = .5 * (stocks[1:] + stocks[:-1]).sum(axis=(1, 2))
    return events, stocks, 1e5 * events[:, 0] / midyear
