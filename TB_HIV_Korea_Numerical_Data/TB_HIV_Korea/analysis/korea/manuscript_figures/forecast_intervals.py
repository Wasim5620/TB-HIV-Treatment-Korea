"""Forecast uncertainty under fixed prevention policies using 500 paired NB refits.

Run with the project's Python environment. The central fit and each bootstrap fit
use their own immediate-care history, shared across their six future policies.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path.insert(0, str(REVIEW.parents[1] / "TB_HIV_Ten_State"))
sys.path.insert(0, str(REVIEW))

from care_delay_uncertainty import fitted_context
from care_scenarios import _project
from model import Inputs, NAMES
from study_inputs import STUDY_INPUTS, study_inputs_for_scenario
from prevention_trajectories import HIGHER_RATE

BOOTSTRAP = REVIEW / "uncertainty/within-HIV_1600000/bootstrap"
STEM = "figure_s3_forecast_uncertainty"
YEARS = (2030, 2035)
ENROLLMENTS = ("none", "minimum", "higher")


def calculate_intervals():
    design = json.loads((BOOTSTRAP / "design.json").read_text(encoding="utf-8"))
    inputs = Inputs(**design["fixed_inputs"])
    if inputs != study_inputs_for_scenario(STUDY_INPUTS.relative_tb_risk):
        raise ValueError("Bootstrap inputs and within-HIV scenario inputs differ.")
    if (design["replicates"], design["block_years"], design["risk_reference"]) != (500, 3, "within-HIV"):
        raise ValueError("Expected 500 paired, three-year block refits.")
    fit = design["historical_fit"]
    policy, history, theta, *_ = fitted_context(inputs, fit, [fit["phi_tb"], fit["phi_hiv"]],
                                                design["steps_per_year"])
    endpoints = pd.read_csv(REVIEW / "scenario_endpoints.csv")
    endpoints = endpoints.query("reference == 'within-HIV' and historical_pathway == 'A' "
                                "and method == 'NB' and weight == 'unit'").set_index("future_pathway")
    fixed = [(pathway, enrollment, rate, settings)
             for pathway, settings in (("A", inputs), ("B", replace(inputs, art_tb_delayed=True,
                                                                    art_tb_start_delay_days=22.)))
             for enrollment, rate in zip(ENROLLMENTS, (0.,
                 endpoints.at[pathway, "minimum_effective_enrollment_per_year_for_both"], HIGHER_RATE))]
    samples = pd.read_csv(BOOTSTRAP / "replicates.csv")
    paired = {pathway: samples.loc[samples.delay_days.eq(days)].set_index("replicate").sort_index()
              for pathway, days in (("A", 0), ("B", 22))}
    for saved in paired.values():
        np.testing.assert_array_equal(saved.index, np.arange(1, design["replicates"] + 1))
    parameters = list(NAMES)
    np.testing.assert_array_equal(paired["A"][parameters], paired["B"][parameters])
    sampled_thetas = paired["A"][parameters].to_numpy()

    def project_scenarios(coefficients):
        _, stocks, valid = history(coefficients)
        if not valid:
            raise ArithmeticError("Invalid fit while reconstructing the common end-2025 population.")
        rates = []
        for _, _, enrollment, future_inputs in fixed:
            annual = _project(policy, stocks[-1], coefficients, future_inputs, enrollment).set_index("year")
            rates.append(annual.loc[list(YEARS), "notification_proxy_per_100k"].to_numpy())
        return np.asarray(rates)

    central = project_scenarios(theta)
    draws = np.stack([project_scenarios(coefficients) for coefficients in sampled_thetas])
    if not np.isfinite(draws).all():
        raise ArithmeticError("Missing or nonfinite policy projections.")
    quantiles = np.quantile(draws, [.025, .5, .975], axis=0)
    previous = pd.read_csv(BOOTSTRAP / "intervals.csv").set_index(["delay_days", "outcome"])
    records = []
    for index, (pathway, enrollment, rate, settings) in enumerate(fixed):
        if enrollment == "none":
            var = "notification_rate_2035"
            np.testing.assert_allclose(draws[:, index, 1], paired[pathway][var], rtol=1e-9)
            old = previous.loc[(settings.art_tb_start_delay_days or 0., var)]
            np.testing.assert_allclose(quantiles[:, index, 1], old[["lower95", "median", "upper95"]],
                                       rtol=1e-9)
        for k, year in enumerate(YEARS):
            if enrollment != "higher":
                prefix = {"none": "baseline", "minimum": "at_minimum"}
                expected = endpoints.at[pathway, f"{prefix[enrollment]}_{year}"]
                np.testing.assert_allclose(central[index, k], expected, atol=1e-8, rtol=0.)
            lower, median, upper = quantiles[:, index, k]
            records.append(dict(pathway=pathway, year=year, enrollment=enrollment,
                                fixed_enrollment_per_year=rate, benchmark_per_100k=policy.targets[year],
                                estimate=central[index, k], lower95=lower, median=median, upper95=upper,
                                bootstrap_refits=len(draws)))
    return pd.DataFrame(records)


def run():
    intervals = calculate_intervals()
    intervals.to_csv(HERE / f"{STEM}.csv", index=False)


if __name__ == "__main__":
    run()
