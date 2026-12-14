"""Fit and validate the three objectives across the five weighting schemes."""
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import gammaln

from fit_model import SIZE_HI, SIZE_LO, STARTS, art_schedule, data_and_observations
from model import HIGH, LOW, NAMES, Inputs, Simulation


SCHEMES = {
    "unit": ("Unit", 0., False),
    "inverse_sqrt_global": ("Inverse square root\nglobal", .5, False),
    "inverse_count_global": ("Inverse count\nglobal", 1., False),
    "inverse_sqrt_within_disease": ("Inverse square root\nwithin disease", .5, True),
    "inverse_count_within_disease": ("Inverse count\nwithin disease", 1., True),
}
METHODS = ("WLSQ", "PLE", "NB")


def observation_weights(observed, scheme):
    """Normalize objective multipliers to mean one globally or within each disease."""
    _, power, within = SCHEMES[scheme]
    weights = np.maximum(observed, 1.) ** (-power)
    return weights / weights.mean(axis=0 if within else None, keepdims=True)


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


def calibrate(model, observed, weights, method):
    # A signed deviance residual gives least_squares the same minimizer as the
    # (weighted) log likelihood for Poisson and, conditional on size, for NB.
    sqrt_weights = np.sqrt(weights)
    def means_at(x):
        annual, _, valid = model(LOW + (HIGH - LOW) * x)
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
    for guess in STARTS:
        x = (np.asarray(guess) - LOW) / (HIGH - LOW)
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
    bound_names = [name for name, v in zip(NAMES, x) if min(v, 1-v) < 1e-5]
    theta = LOW + (HIGH - LOW) * x
    result = {
        "objective": value, "converged": True, "starts": len(STARTS),
        "successful_starts": len(fits), "successful_start_objective_range": np.ptp([f[0] for f in fits]),
        "optimizer_cycles": iterations, "parameter_count": len(theta) + 2 * (method == "NB"),
        **dict(zip(NAMES, theta)), "phi_tb": np.nan, "phi_hiv": np.nan,
    }
    if method == "NB":
        result.update(phi_tb=sizes[0], phi_hiv=sizes[1])
        bound_names += [name for name, size in zip(("phi_tb", "phi_hiv"), sizes)
                        if min(np.log(size)-SIZE_LO, SIZE_HI-np.log(size)) < 1e-5]
    result["boundary_parameters"] = ", ".join(bound_names)
    return result, theta


def fit_group(task, *, inputs=None):
    pathway, scheme, n = task
    data, years, observed = data_and_observations()
    train = observed[:n]
    end = int(years[n-1])
    holdout = n < len(data)
    # Carry demographic and treatment inputs forward from the end of training.
    idx = np.minimum(np.arange(n + int(holdout)), n-1)
    args = (data["births"][idx], data["background_mortality"][idx],
            art_schedule(years[:len(idx)], end))
    if inputs is None:
        inputs = Inputs(art_tb_delayed=pathway == "B")
    elif inputs.art_tb_delayed != (pathway == "B"):
        raise ValueError("The fixed inputs must match the requested A or B pathway.")
    train_model = Simulation(*(a[:n] for a in args), inputs=inputs)
    validation_model = Simulation(*args, inputs=inputs) if holdout else train_model
    weights = observation_weights(train, scheme)
    fit_rows, predictions = [], []
    for method in METHODS:
        key = {"pathway": pathway, "weight": scheme, "method": method, "training_end": end,
               "steps_per_year": train_model.steps}
        row, theta = calibrate(train_model, train, weights, method)
        annual, _, valid = validation_model(theta)
        if not valid:
            raise ArithmeticError(f"Invalid trajectory for {key}.")
        means = annual[:, :2]
        error = means[:n] - train
        rmse = np.sqrt(np.mean(error**2, axis=0))
        row.update(tb_RMSE=rmse[0], hiv_RMSE=rmse[1],
                   historical_joint_NRMSE=np.sqrt(np.mean((error / train.mean(axis=0))**2)),
                   holdout_joint_NRMSE=np.nan)
        if holdout:
            row["holdout_joint_NRMSE"] = np.sqrt(np.mean(((means[n] - observed[n]) / train.mean(axis=0))**2))
        fit_rows.append({**key, **row})
        for j, (year, y, mu) in enumerate(zip(years, observed, means)):
            predictions.append({**key, "year": year, "period": "fit" if j < n else "holdout",
                                "tb_observed": y[0], "tb_predicted": mu[0],
                                "hiv_observed": y[1], "hiv_predicted": mu[1]})
    print(f"Finished {pathway}, {scheme}, training through {end}", flush=True)
    return fit_rows, predictions
