"""Recompute stocks, indices, linked-cohort checks and endpoints for the Korean TB–HIV model."""

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "TB_HIV_Ten_State"))

from art_tb_reference import enrollment_for_both, fit_weighted_ple
from care_scenarios import _project
from cohort_check import PERIODS
from fit_model import data_and_observations, fit_nb_baseline
from interim_2026 import WINDOW, window_result
from model import NAMES, REPORT_NAMES, STATE_NAMES, reported_states
from policy_projection import PolicyProjection
from study_inputs import STUDY_INPUTS, study_inputs_for_scenario


def endpoints(policy, stock, theta, inputs):
    targets = pd.Series(policy.targets, dtype=float)

    def deadline_rates(enrollment):
        forecast = _project(policy, stock, theta, inputs, enrollment).set_index("year")
        return forecast.loc[targets.index, "notification_proxy_per_100k"]

    baseline = deadline_rates(0.)

    def gap(enrollment):
        return float((deadline_rates(enrollment) - targets).max())

    minimum = enrollment_for_both(gap, float((baseline - targets).max()))
    achieved = (deadline_rates(minimum) if np.isfinite(minimum)
                else pd.Series(np.nan, index=targets.index))
    if np.isfinite(minimum) and (achieved > targets + 1.e-7).any():
        raise ArithmeticError("Calculated effective enrollment fails a benchmark")
    result = {"minimum_effective_enrollment_per_year_for_both": minimum}
    for year in targets.index:
        result.update({f"benchmark_{year}": targets.at[year],
                       f"baseline_{year}": baseline.at[year],
                       f"at_minimum_{year}": achieved.at[year]})
    return result


def main():
    data, years, observed = data_and_observations()
    estimates, forecasts, cohorts, interim = [], [], [], []
    for reference, multiplier in (("HIV-negative", 1.), ("within-HIV", STUDY_INPUTS.relative_tb_risk)):
        for method, weight in (("NB", "unit"), ("PLE", "inverse_sqrt_global")):
            for historical in ("A", "B"):
                inputs = study_inputs_for_scenario(multiplier, delayed=historical == "B")
                if method == "NB":
                    sim, fit = fit_nb_baseline(data, years, observed, 24, inputs=inputs)
                else:
                    sim, fit = fit_weighted_ple(data, years, observed, inputs)
                theta = np.asarray(fit["theta"], dtype=float)
                totals, states, valid = sim(theta)
                if not (valid and fit["converged"]):
                    raise ArithmeticError(f"Invalid fit for {reference} {method} {historical}")
                key = {"reference": reference, "method": method, "weight": weight,
                       "historical_pathway": historical}
                policy = PolicyProjection({"historical_fit": fit, "fixed_inputs": asdict(inputs),
                                           "steps_per_year": sim.steps})
                initial = reported_states(states[0])
                np.testing.assert_allclose(initial.sum(), inputs.population, rtol=0., atol=1.e-6)
                indices = policy.references(np.zeros(len(policy.years))).set_index("year")
                estimates.append({**key, **dict(zip(NAMES, theta)),
                                  "phi_tb": fit.get("phi_tb"), "phi_hiv": fit.get("phi_hiv"),
                                  "tb_RMSE": fit["tb_RMSE"], "hiv_RMSE": fit["hiv_RMSE"],
                                  "joint_NRMSE_pct": 100*fit["historical_joint_NRMSE"],
                                  **dict(zip(STATE_NAMES, initial)),
                                  **{f"{name}_{year}": indices.at[year, name]
                                     for year in (2011, 2025) for name in ("R_T_frozen", "R_H_frozen")}})
                for future in (("A", "B") if historical == "A" else ("B",)):
                    settings = study_inputs_for_scenario(multiplier, delayed=future == "B")
                    forecasts.append({**key, "future_pathway": future,
                                      **endpoints(policy, states[-1], theta, settings)})
                if historical == "A":
                    series = pd.DataFrame(totals, index=years, columns=REPORT_NAMES)
                    for first, last, registered, _ in PERIODS:
                        counts = series.loc[first:last].sum()
                        cohorts.append({**key, "first_year": first, "last_year": last,
                                        "registered_people_with_TB_HIV": registered,
                                        "modeled_tb_onsets_among_PLHIV": counts.joint_tb_onsets,
                                        "modeled_combined_treatment_starts_including_restarts":
                                            counts.joint_tb_treatment_starts})
                    if method == "NB":
                        window = window_result(fit, sim)
                        low, high = window["conditional_observation_interval_95"]
                        updated_sim, updated_fit = fit_nb_baseline(data, years, observed, 24,
                                                                   inputs=inputs, hiv_window=WINDOW)
                        if updated_fit["negative_log_likelihood"] > (
                                fit["negative_log_likelihood"] + window["negative_log_probability"] + 1.e-5):
                            raise ArithmeticError("Additional interval refit failed to improve the joint likelihood")
                        updated = window_result(updated_fit, updated_sim)
                        updated_policy = PolicyProjection({"historical_fit": updated_fit,
                                                           "fixed_inputs": asdict(inputs), "steps_per_year": 24})
                        original_projection = policy.evaluate(0.)[0].set_index("year")
                        updated_projection = updated_policy.evaluate(0.)[0].set_index("year")
                        interim.append({**key, "first_date": WINDOW.start, "last_date": WINDOW.last_day,
                                        "observed": WINDOW.observed, "projected": window["mean"],
                                        "conditional_count_interval_lower95": low,
                                        "conditional_count_interval_upper95": high,
                                        "fitted_after_including_interval": updated["mean"],
                                        **{f"annual_only_HIV_{year}": original_projection.at[year, "hiv_model"]
                                           for year in (2030, 2035)},
                                        **{f"with_interim_HIV_{year}": updated_projection.at[year, "hiv_model"]
                                           for year in (2030, 2035)}})
                print(f"Reconstructed {method} {reference} historical {historical}", flush=True)
    for name, rows in (("parameter_estimates", estimates), ("scenario_endpoints", forecasts),
                       ("cohort_comparison", cohorts), ("interim_hiv_counts", interim)):
        pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
