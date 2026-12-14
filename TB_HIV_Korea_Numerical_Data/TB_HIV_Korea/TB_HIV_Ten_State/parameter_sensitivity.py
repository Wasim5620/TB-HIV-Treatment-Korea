"""Local and joint sensitivity of the fitted epidemiological parameters."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc, rankdata

from care_delay_uncertainty import REFERENCES, setup
from care_scenarios import _project
from model import HIGH, LOW, NAMES, S, Simulation


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Results/Parameter_sensitivity"
METRICS = {
    "tb_rate_2035_A": "TB notifications\nper 100,000 in 2035 (A)",
    "hiv_diagnoses_2035_A": "HIV diagnoses\nin 2035 (A)",
    "delay_extra_onsets": "Excess TB onsets\n2026–2035 (B − A)",
    "tb_rate_2035_B": "TB notifications\nper 100,000 in 2035 (B)",
}


def future(policy, theta, terminal, steps):
    delayed = replace(policy.inputs, art_tb_delayed=True, art_tb_start_delay_days=22.)
    baseline = _project(policy, terminal, theta, policy.inputs, 0., steps)
    delay = _project(policy, terminal, theta, delayed, 0., steps)
    values = {
        "tb_rate_2035_A": baseline.notification_proxy_per_100k.iloc[-1],
        "hiv_diagnoses_2035_A": baseline.hiv_diagnoses.iloc[-1],
        "delay_extra_onsets": (delay.tb_onsets - baseline.tb_onsets).sum(),
        "tb_rate_2035_B": delay.notification_proxy_per_100k.iloc[-1],
    }
    if not np.isfinite(list(values.values())).all():
        raise ArithmeticError("Nonfinite projection.")
    return values, baseline


def replay(policy, history, theta):
    totals, stocks, valid = history(theta)
    if not valid:
        raise ArithmeticError(f"Invalid historical trajectory for {theta.tolist()}")
    values, baseline = future(policy, theta, stocks[-1], history.steps)
    historical_population = stocks.sum(axis=(1, 2))
    historical_rates = 1e5 * totals[:, 0] / (.5 * (historical_population[:-1] + historical_population[1:]))
    all_rates = np.r_[historical_rates, baseline.notification_proxy_per_100k]
    peak = np.argmax(all_rates)
    details = {"susceptible_fraction_end_2025": stocks[-1, S].sum() / historical_population[-1],
               "historical_joint_nrmse": np.sqrt(np.mean(
                   ((totals[:, :2] - policy.observed) / policy.observed.mean(axis=0))**2)),
               "peak_year_2011_2035": policy.years[peak], "peak_rate_2011_2035": all_rates[peak],
               "tb_onsets_2011_2025": totals[:, 0].sum(),
               "tb_onsets_2026_2035": baseline.tb_onsets.sum()}
    return values, details


def lhs(n, theta, seed):
    u = qmc.LatinHypercube(d=len(theta), seed=seed).random(n)
    return theta * (.9 + .2 * u)


def partial_ranks(samples, values):
    """Correlate input and outcome rank residuals after removing the other input ranks."""
    inputs = rankdata(samples, axis=0)
    outputs = rankdata(values, axis=0)
    if np.any(np.ptp(inputs, axis=0) == 0) or np.any(np.ptp(outputs, axis=0) == 0):
        raise ValueError("PRCC requires variation in every input and outcome.")
    coefficients = []
    for j in range(inputs.shape[1]):
        others = np.column_stack((np.ones(len(inputs)), np.delete(inputs, j, axis=1)))
        targets = np.column_stack((inputs[:, j], outputs))
        coefs, _, rank, _ = np.linalg.lstsq(others, targets, rcond=None)
        if rank != others.shape[1]:
            raise ValueError("Control parameters have deficient rank.")
        residual = targets - others @ coefs
        coefficients.append(np.corrcoef(residual, rowvar=False)[0, 1:])
    return np.array(coefficients)


def beta_profile(policy, history, theta):
    _, calibrated, valid = history(theta)
    if not valid:
        raise ArithmeticError("Invalid reference stocks.")
    rows = []
    for m in np.linspace(.9, 1.1, 81):
        varied = theta.copy()
        varied[0] *= m
        result, diagnostic = replay(policy, history, varied)
        rows.append({"beta_multiplier": m, "design": "from_2011", **result, **diagnostic})
        result, annual = future(policy, varied, calibrated[-1], history.steps)
        peak = annual.notification_proxy_per_100k.idxmax()
        rows.append({"beta_multiplier": m, "design": "from_2026", **result,
                     "susceptible_fraction_end_2025": calibrated[-1, S].sum() / calibrated[-1].sum(),
                     "peak_year_2026_2035": annual.at[peak, "year"],
                     "peak_rate_2026_2035": annual.at[peak, "notification_proxy_per_100k"],
                     "tb_onsets_2026_2035": annual.tb_onsets.sum()})
    return pd.DataFrame(rows)


def mesh_check(policy, theta):
    rows = []
    for steps in (policy.steps, policy.steps * 2):
        history = Simulation(policy.births[:policy.n], policy.background[:policy.n], policy.art[:policy.n],
                             steps=steps, inputs=policy.inputs)
        _, states, valid = history(theta)
        if not valid:
            raise ArithmeticError("Invalid mesh-check history.")
        for m in (.9, 1., 1.02, 1.1):
            varied = theta.copy()
            varied[0] *= m
            full, _ = replay(policy, history, varied)
            projected, _ = future(policy, varied, states[-1], steps)
            for design, result in (("from_2011", full), ("from_2026", projected)):
                rows.append({"beta_multiplier": m, "steps_per_year": steps, "design": design, **result})
    frame = pd.DataFrame(rows)
    coarse = frame.loc[frame.steps_per_year.eq(policy.steps), list(METRICS)]
    fine = frame.loc[frame.steps_per_year.eq(2 * policy.steps), list(METRICS)]
    np.testing.assert_allclose(coarse, fine, rtol=.01, atol=1e-6)
    return frame


def monotonicity(policy, history, theta, seed):
    # Detect a material reversal if both an increase and a decrease each span
    # at least 5% of the conditional outcome range along the same input sweep.
    # Drawup/drawdown use ordered pairs of points, not just adjacent increments.
    anchors = np.vstack((theta, lhs(8, theta, seed)))
    rows = []
    for i, anchor in enumerate(anchors):
        for j, name in enumerate(NAMES):
            curves = []
            for m in np.linspace(.9, 1.1, 21):
                point = anchor.copy()
                point[j] = theta[j] * m
                curves.append(replay(policy, history, point)[0])
            for outcome in METRICS:
                y = np.array([row[outcome] for row in curves])
                span = np.ptp(y)
                if span <= max(1e-8, 1e-8 * np.max(np.abs(y))):
                    shape = "flat"
                else:
                    up = np.max(y - np.minimum.accumulate(y))
                    down = np.max(np.maximum.accumulate(y) - y)
                    if min(up, down) > .05 * span:
                        shape = "reversal"
                    else:
                        shape = "increasing" if up > down else "decreasing"
                rows.append({"anchor": i, "parameter": name, "outcome": outcome, "shape": shape,
                             "minimum": y.min(), "maximum": y.max(), **dict(zip(NAMES, anchor))})
    return pd.DataFrame(rows)


def local_analysis(policy, history, theta, central):
    rows = []
    for j, name in enumerate(NAMES):
        for change in (-10, 10):
            point = theta.copy()
            point[j] *= 1 + change/100
            outputs, _ = replay(policy, history, point)
            for metric, value in outputs.items():
                rows.append({"parameter": name, "perturbation_pct": change, "estimate": theta[j],
                             "perturbed_value": point[j], "outcome": metric, "baseline": central[metric],
                             "projection": value, "change_pct": 100*(value/central[metric]-1)})
    return pd.DataFrame(rows)


def run(n, seed, *, fitted_context=None, output=OUTPUT):
    if n < 64:
        raise ValueError("Use at least 64 draws per independent Latin hypercube.")
    policy, history, theta, *_ = setup(REFERENCES[0]) if fitted_context is None else fitted_context
    if np.any(.9 * theta < LOW) or np.any(1.1 * theta > HIGH):
        raise ValueError("The requested perturbations exceed the calibration bounds.")
    central, _ = replay(policy, history, theta)
    oat = local_analysis(policy, history, theta, central)
    profile = beta_profile(policy, history, theta)
    mesh = mesh_check(policy, theta)
    batches, components = [], []
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(5)]
    for batch, batch_seed in enumerate(seeds[:4], start=1):
        samples = lhs(n, theta, batch_seed)
        outputs = pd.DataFrame([replay(policy, history, vector)[0] for vector in samples])
        x = pd.DataFrame(samples, columns=NAMES)
        batches.append(pd.concat([x, outputs], axis=1).assign(batch=batch, draw=np.arange(1, n+1)))
        components.append(partial_ranks(samples, outputs[list(METRICS)].to_numpy()))
    draws = pd.concat(batches, ignore_index=True)
    coefficients = partial_ranks(draws[list(NAMES)].to_numpy(), draws[list(METRICS)].to_numpy())
    # An independent calculation via the inverse rank correlation matrix checks
    # the residualization algorithm for each marginal outcome.
    for k, metric in enumerate(METRICS):
        rank_corr = draws[[*NAMES, metric]].corr(method="spearman").to_numpy()
        precision = np.linalg.inv(rank_corr)
        direct = -precision[:-1, -1] / np.sqrt(np.diag(precision)[:-1] * precision[-1, -1])
        np.testing.assert_allclose(direct, coefficients[:, k], atol=1e-8)
    diagnostic = monotonicity(policy, history, theta, seeds[-1])
    components = np.array(components)
    rows = []
    for j, name in enumerate(NAMES):
        for k, metric in enumerate(METRICS):
            shape = diagnostic.loc[diagnostic.parameter.eq(name) & diagnostic.outcome.eq(metric), "shape"]
            counts = shape.value_counts()
            flag = "reversal" in counts or ("increasing" in counts and "decreasing" in counts)
            rows.append({"parameter": name, "outcome": metric, "prcc": coefficients[j,k],
                         "min_batch_prcc": components[:,j,k].min(), "max_batch_prcc": components[:,j,k].max(),
                         "monotonicity_warning": bool(flag), **{f"anchors_{direction}": counts.get(direction, 0)
                            for direction in ("reversal", "increasing", "decreasing", "flat")}})
    prcc = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    for frame, name in ((oat, "oat"), (profile, "beta_profile"), (mesh, "mesh_check"), (draws, "lhs_draws"),
                        (diagnostic, "monotonicity"), (prcc, "prcc")):
        frame.to_csv(output / f"{name}.csv", index=False)
    input_corr = draws[list(NAMES)].corr(method="spearman").to_numpy()
    design = {"calibration": "2011–2025 unit-weight NB, immediate-care history",
              "fixed_inputs": vars(policy.inputs),
              "pathways": "A: prompt TB treatment on ART. B: prospective 22-day mean delay. Zero added preventive enrollment.",
              "range": "Independent uniforms from 90% to 110% of each fitted mean parameter, all inside calibration bounds. No refits or data filtering.",
              "history": "Propagate changed coefficients and initial stocks from 2011, then pair all pathways on the resulting 2025 state. The from_2026 beta profile alone holds the fitted end-2025 state fixed.",
              "estimates": dict(zip(NAMES, theta)), "central": central, "seed": seed, "draws_per_batch": n,
              "independent_lhs_batches": 4, "derived_seeds": seeds, "steps_per_year": policy.steps,
              "max_abs_input_rank_correlation": float(np.max(np.abs(input_corr-np.eye(len(NAMES))))),
              "prcc": "Spearman partial correlations, controlling for ranks of the other four inputs. Per-batch extrema are simulation repeatability diagnostics.",
              "monotonicity": "21-point input sweeps with the other inputs fixed at the fitted point and eight independent Latin-hypercube anchors. Reversal if drawup and drawdown both exceed 5% of the within-sweep range; flat below an absolute or relative tolerance of 1e-8. A warning marks a reversal or a direction change across anchors.",
              "interpretation": "Independent input ranges are sensitivity assumptions, not the sampling distribution or joint confidence region of the fitted parameters. Dispersion parameters affect observation variability only."}
    (output / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws-per-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=271127)
    options = parser.parse_args()
    run(options.draws_per_batch, options.seed)
