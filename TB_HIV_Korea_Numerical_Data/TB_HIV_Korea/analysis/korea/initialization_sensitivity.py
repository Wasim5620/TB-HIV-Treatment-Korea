"""Sensitivity of historical fit and 2035 TB notifications to initial stocks and clinical rates."""
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "TB_HIV_Ten_State"))
from fit_model import data_and_observations, fit_nb_baseline
from model import HIGH, LOW, Inputs
from policy_projection import PolicyProjection
from study_inputs import STUDY_INPUTS, START_RATE

STEPS = 24
ALTERNATIVE_INPUTS = Inputs(tb_start=365.25 / 22., joint_tb_start=365.25 / 22., recovered_tb_0=0.)


@lru_cache(maxsize=1)
def observations():
    return data_and_observations()


def refit(label, inputs, fixed_untreated=None):
    """Profile the epidemiological parameters and estimate a zero-enrollment forecast."""
    data, years, observed = observations()
    saved_bounds = LOW[1], HIGH[1]
    try:
        if fixed_untreated is not None:
            fraction = fixed_untreated / (inputs.tb_active_0 - inputs.joint_active_0)
            LOW[1], HIGH[1] = fraction - 1e-7, fraction + 1e-7
        history, fit = fit_nb_baseline(data, years, observed, STEPS, inputs=inputs)
        totals, _, valid = history(fit["theta"])
        if not valid:
            raise ArithmeticError(f"Invalid fitted trajectory for {label}")
        rate = np.nan
        if fit["historical_joint_NRMSE"] < .5:
            policy = PolicyProjection({"historical_fit": fit, "steps_per_year": STEPS,
                                       "fixed_inputs": asdict(inputs)})
            rate = policy.rate_at(0., 2035)
    finally:
        LOW[1], HIGH[1] = saved_bounds
    return dict(scenario=label, beta_T=fit["beta_T"],
                initial_untreated_tb_fraction=fit["initial_untreated_tb_fraction"],
                I_T_0=fit["initial_untreated_tb_fraction"] * (inputs.tb_active_0 - inputs.joint_active_0),
                joint_NRMSE_percent=100 * fit["historical_joint_NRMSE"],
                negative_log_likelihood=fit["negative_log_likelihood"], tb_onsets_2011=totals[0, 0],
                baseline_rate_2035=rate, boundary_parameters=";".join(fit["boundary_parameters"]))


def main():
    ref = ALTERNATIVE_INPUTS
    cases = [
        ("Primary initialization and timing", STUDY_INPUTS),
        ("Comparison reference: zero recovered stock and 22-day mean treatment start", ref),
        ("Initial active TB stock of 40,000", replace(ref, tb_active_0=40_000.)),
        ("Initial active TB stock of 21,700", replace(ref, tb_active_0=21_700.)),
        ("TB treatment death fraction of 0.027", replace(ref, tb_death_fraction=.027)),
        ("Initially advanced HIV among 30% of those off ART", replace(ref, advanced_initial_fraction=.30)),
        ("General treatment start from a 22-day median", replace(ref, tb_start=START_RATE)),
        ("General and joint treatment starts from a 22-day median",
         replace(ref, tb_start=START_RATE, joint_tb_start=START_RATE)),
        ("TB treatment end from a 184-day median", replace(ref, tb_end=365.25 * np.log(2.) / 184.)),
    ]
    for recovered in (1_000_000, 2_500_000, 5_000_000):
        cases.append((f"Initial recovered TB stock of {recovered:,}", replace(ref, recovered_tb_0=recovered)))
    rows = [refit(label, inputs) for label, inputs in cases]
    rows.append(refit("Initial untreated TB stock fixed at 7,790", ref, fixed_untreated=7789.7))
    pd.DataFrame(rows).to_csv(HERE / "initialization_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
