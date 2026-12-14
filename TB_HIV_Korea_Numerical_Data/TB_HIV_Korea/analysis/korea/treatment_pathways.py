"""Refit the timing and recovered-stock alternatives under the two ART-associated TB risk references.

Run this file directly with the TB_HIV_Ten_State Python environment. Its CSV
is written beside this script. All fits use unit-weight negative binomial
likelihood, 24 RK4 steps per year, immediate treatment during the fitted history,
and Korean-national TB and HIV outcomes from 2011 through 2025. The prospective
delay, effective preventive enrollment and risk reference are scenario inputs.
"""

from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1] / "TB_HIV_Ten_State"
sys.path.insert(0, str(MODEL_DIR))

from care_scenarios import _project
from fit_model import data_and_observations, fit_nb_baseline
from model import Inputs, NAMES
from policy_projection import PolicyProjection
from study_inputs import RECOVERED_TB, START_RATE


STEPS = 24


def project_fit(inputs, data, years, observed):
    """Compare subsequent care pathways from the same end-of-2025 stock."""
    history, fit = fit_nb_baseline(data, years, observed, STEPS, inputs=inputs)
    policy = PolicyProjection({"historical_fit": fit, "fixed_inputs": asdict(inputs),
                               "steps_per_year": STEPS})
    theta = np.array(fit["theta"])
    _, stocks, valid = history(theta)
    if not valid:
        raise ArithmeticError("Invalid fitted history")
    delayed = replace(inputs, art_tb_delayed=True, art_tb_start_delay_days=22.)
    # Match the existing untreated-ART treatment hazard in A. This second
    # prospective contrast changes only the route at new TB onset during ART.
    route_only = replace(inputs, art_tb_delayed=True)
    records = []
    enrollment = 0.
    a, b = [_project(policy, stocks[-1], theta, settings, enrollment).set_index("year")
            for settings in (inputs, delayed)]
    matched = _project(policy, stocks[-1], theta, route_only, enrollment).set_index("year")
    row = {
        "initial_recovered_tb": inputs.recovered_tb_0,
        "general_and_joint_start_mean_days": 365.25 / inputs.tb_start,
        "ART_risk_reference": ("HIV-negative" if inputs.art_tb_reference_multiplier == 1
                               else "HIV-positive off ART"),
        "ART_hazard_over_lambda_T": (1-inputs.art_tb_risk_reduction)*inputs.art_tb_reference_multiplier,
        "B_ART_mean_delay_days": delayed.art_tb_start_delay_days,
        "matched_B_ART_mean_delay_days": 365.25 / route_only.joint_tb_start,
        "effective_annual_prevention_enrollment": enrollment,
        "joint_NRMSE_percent": 100*fit["historical_joint_NRMSE"],
        "negative_log_likelihood": fit["negative_log_likelihood"],
        "tb_RMSE": fit["tb_RMSE"], "hiv_RMSE": fit["hiv_RMSE"],
        **{key: fit[key] for key in (*NAMES, "phi_tb", "phi_hiv")},
        "converged": fit["converged"],
        "boundary_parameters": ";".join(fit["boundary_parameters"]),
        "A_tb_onsets_2026_2035": a.tb_onsets.sum(),
        "B_tb_onsets_2026_2035": b.tb_onsets.sum(),
        "extra_tb_onsets_B_minus_A": (b.tb_onsets-a.tb_onsets).sum(),
        "extra_tb_onsets_matched_B_minus_A": (matched.tb_onsets-a.tb_onsets).sum(),
        "extra_untreated_ART_TB_person_years_B_minus_A": (
            b.untreated_tb_person_years_on_art-a.untreated_tb_person_years_on_art).sum(),
    }
    for deadline, target in policy.targets.items():
        rate_a = a.at[deadline, "notification_proxy_per_100k"]
        np.testing.assert_allclose(rate_a, policy.rate_at(enrollment, deadline), rtol=1e-10)
        row.update({f"benchmark_{deadline}": target, f"A_rate_{deadline}": rate_a,
                    f"B_rate_{deadline}": b.at[deadline, "notification_proxy_per_100k"],
                    f"matched_B_rate_{deadline}": matched.at[deadline, "notification_proxy_per_100k"]})
    records.append(row)
    return records


def main():
    data, years, observed = data_and_observations()
    defaults = Inputs(tb_start=365.25/22., joint_tb_start=365.25/22., recovered_tb_0=0.)
    settings = [(defaults.tb_start, stock) for stock in (0., RECOVERED_TB)]
    settings.extend((START_RATE, stock) for stock in (0., 1e6, RECOVERED_TB, 2.5e6, 5e6))
    records = []
    for rate, stock in settings:
        for ref in (1., defaults.relative_tb_risk):
            inputs = replace(defaults, tb_start=rate, joint_tb_start=rate, recovered_tb_0=stock,
                             art_tb_reference_multiplier=ref)
            records.extend(project_fit(inputs, data, years, observed))
            row = records[-1]  # Print the zero added prevention endpoints for this refit.
            print(f"Mean {365.25/rate:.2f} days, R_T(0) {stock:g}, reference {ref:g}, "
                  f"2035 A {row['A_rate_2035']:.3f}, B {row['B_rate_2035']:.3f}, "
                  f"added onsets {row['extra_tb_onsets_B_minus_A']:.1f}", flush=True)
    pd.DataFrame(records).to_csv(HERE / "treatment_pathways.csv", index=False)


if __name__ == "__main__":
    main()
