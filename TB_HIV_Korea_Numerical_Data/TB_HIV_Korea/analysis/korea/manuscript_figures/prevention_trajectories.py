"""Reconstruct the annual TB fit and the six prevention scenarios in main Figure 4."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REVIEW = OUT.parent
sys.path.insert(0, str(REVIEW.parents[1] / "TB_HIV_Ten_State"))
sys.path.insert(0, str(REVIEW))

from art_tb_reference import enrollment_for_both
from care_scenarios import _project
from model import NAMES
from policy_projection import PolicyProjection
from study_inputs import STUDY_INPUTS, study_inputs_for_scenario

HIGHER_RATE = .004  # The same 0.40% annual effective enrollment for both care pathways.


def solve_deadline_minima(projected, targets):
    """Solve each deadline against its unrounded benchmark and verify feasibility locally."""
    minima = {}
    for year, benchmark in targets.items():
        def gap(rate):
            return float(projected(rate).at[year, "notification_proxy_per_100k"] - benchmark)

        minimum = enrollment_for_both(gap, gap(0.))
        if not np.isfinite(minimum) or gap(minimum) > 1.e-9:
            raise ArithmeticError(f"No feasible enrollment found for {year}.")
        # Test 0.0001 percentage points below and above the inferred threshold.
        step = 1.e-6
        gap_below = gap(max(0., minimum - step))
        gap_above = gap(minimum + step)
        if (minimum > 0. and gap_below <= 0.) or gap_above > 0.:
            raise ArithmeticError(f"Enrollment threshold failed its boundary check in {year}.")
        minima[year] = {"minimum_for_deadline_per_year": minimum,
                        "boundary_check_step_per_year": step,
                        "gap_below_minimum_per_100k": gap_below,
                        "gap_at_minimum_per_100k": gap(minimum),
                        "gap_above_minimum_per_100k": gap_above}
    return minima


def build_series():
    """Return annual and deadline tables of notification rates per 100,000.

    The within-HIV, unit-weight NB fit specifies one immediate-care
    history. Every projection starts at its January 2026 stock and retains
    the same time origin for the HIV transmission coefficient. Rates use
    registered population in history and modeled population in projections.
    """
    selection = ("reference == 'within-HIV' and method == 'NB' "
                 "and weight == 'unit' and historical_pathway == 'A'")
    estimates = pd.read_csv(REVIEW / "parameter_estimates.csv")
    fit_row = estimates.query(selection)
    if len(fit_row) != 1:
        raise ValueError("Expected one immediate-care fit for Figure 4.")
    estimate = fit_row.iloc[0]
    theta = estimate.loc[list(NAMES)].to_numpy(dtype=float)
    fit = {"method": "NB", "theta": theta, "tb_RMSE": estimate.tb_RMSE,
           "hiv_RMSE": estimate.hiv_RMSE}
    relative_risk = STUDY_INPUTS.relative_tb_risk
    inputs = study_inputs_for_scenario(relative_risk)
    policy = PolicyProjection({"historical_fit": fit, "fixed_inputs": asdict(inputs),
                               "steps_per_year": 24})
    baseline, enrollment_schedule = policy.evaluate(0.)
    _, stocks, valid = policy.simulator(enrollment_schedule)(theta)
    if not valid:
        raise ArithmeticError("Could not reconstruct the end-of-2025 stock.")
    shared_stock = stocks[policy.n]

    baseline = baseline.loc[~policy.future]
    history = pd.DataFrame({
        "year": baseline.year, "period": "history", "pathway": "A",
        "enrollment": "history", "enrollment_per_year": 0.,
        "tb_modeled_rate": baseline.tb_notification_proxy_per_100k,
        "tb_observed_rate": baseline.tb_observed_rate,
        "tb_modeled_count": baseline.tb_model, "tb_observed_count": baseline.tb_observed,
    })
    series = [history]
    deadline_rows = []
    endpoints = pd.read_csv(REVIEW / "scenario_endpoints.csv")
    endpoints = endpoints.query(selection).set_index("future_pathway")
    if not endpoints.index.is_unique:
        raise ValueError("Duplicate deadline rows for the same care pathway.")
    for pathway in ("A", "B"):
        settings = study_inputs_for_scenario(relative_risk, delayed=pathway == "B")
        row = endpoints.loc[pathway]
        @lru_cache(maxsize=None)
        def project(rate):
            return _project(policy, shared_stock, theta, settings, rate).set_index("year", drop=False)

        minima = solve_deadline_minima(project, policy.targets)
        joint_minimum = max(item["minimum_for_deadline_per_year"] for item in minima.values())
        np.testing.assert_allclose(joint_minimum, row.minimum_effective_enrollment_per_year_for_both,
                                   rtol=0., atol=2.e-12)
        if HIGHER_RATE <= joint_minimum:
            raise ValueError("Higher enrollment must exceed the joint threshold for both pathways.")
        scenarios = (("none", 0., "baseline"), ("minimum", joint_minimum, "at_minimum"),
                     ("higher", HIGHER_RATE, None))
        for name, rate, column in scenarios:
            projected = project(rate)
            series.append(pd.DataFrame({
                "year": projected.year, "period": "forecast", "pathway": pathway,
                "enrollment": name, "enrollment_per_year": rate,
                "tb_modeled_rate": projected.notification_proxy_per_100k, "tb_observed_rate": np.nan,
                "tb_modeled_count": projected.tb_onsets, "tb_observed_count": np.nan,
            }))
            rates = projected.notification_proxy_per_100k
            for year, benchmark in policy.targets.items():
                actual = rates.at[year]
                np.testing.assert_allclose(benchmark, row[f"benchmark_{year}"], rtol=0., atol=1e-10)
                if column is not None:
                    np.testing.assert_allclose(actual, row[f"{column}_{year}"], rtol=0., atol=1e-8)
                passes = rates.index[rates <= benchmark + 1.e-9]
                deadline_rows.append({
                    "year": year, "pathway": pathway, "enrollment": name,
                    "enrollment_per_year": rate, "tb_modeled_rate": actual,
                    "benchmark_per_100k": benchmark,
                    "met_by_deadline": actual <= benchmark + 1.e-9,
                    "first_forecast_year_at_or_below": passes.min() if len(passes) else pd.NA,
                    "minimum_for_both_per_year": joint_minimum, **minima[year],
                })
    deadline_table = pd.DataFrame(deadline_rows)
    deadline_table["first_forecast_year_at_or_below"] = deadline_table[
        "first_forecast_year_at_or_below"].astype("Int64")
    return pd.concat(series, ignore_index=True), deadline_table


def save_series(annual, deadlines):
    annual.to_csv(OUT / "figure_4_trajectories.csv", index=False)
    deadlines.to_csv(OUT / "figure_4_deadlines.csv", index=False)


if __name__ == "__main__":
    save_series(*build_series())
