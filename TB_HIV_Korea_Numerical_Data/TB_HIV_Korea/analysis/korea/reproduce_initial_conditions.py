"""Check the WHO stock range and advanced-HIV invariance using the ten-state project.

Run this script with the ten-state Python environment. Inputs are resolved
relative to this file. The output is reproduce_initial_conditions.csv.
"""

import csv
from dataclasses import replace
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent / "TB_HIV_Ten_State"


def run():
    import numpy as np
    from fit_model import art_schedule, data_and_observations, fit_nb_baseline
    from model import Inputs, REPORT_NAMES, Simulation
    from initialization_sensitivity import ALTERNATIVE_INPUTS, STEPS, refit

    data, years, observed = data_and_observations()
    fixed = ALTERNATIVE_INPUTS
    _, fit = fit_nb_baseline(data, years, observed, STEPS, inputs=fixed)
    theta = np.array(fit["theta"])
    all_years = np.arange(years[0], 2036)
    index = np.minimum(np.arange(len(all_years)), len(years) - 1)
    art = art_schedule(all_years, int(years[-1]))
    advanced = REPORT_NAMES.index("advanced_hiv_diagnoses")
    rows = []

    def report(scenario, metric, value):
        rows.append({"scenario": scenario, "measure": metric, "value": value})

    for pathway, delayed in (("A", False), ("B", True)):
        def simulate(fraction):
            inputs = replace(fixed, advanced_initial_fraction=fraction, art_tb_delayed=delayed)
            simulator = Simulation(data["births"][index], data["background_mortality"][index],
                                   art, steps=STEPS, inputs=inputs)
            totals, _, valid = simulator(theta)
            if not valid:
                raise ArithmeticError("Invalid HIV-stage sensitivity simulation.")
            return totals

        reference = simulate(0.)
        for fraction in (.20, .30, .50):
            label = f"{pathway}, initial advanced fraction {fraction:.0%}, fixed coefficients"
            changes = simulate(fraction) - reference
            main_changes = np.delete(changes, advanced, axis=1)
            np.testing.assert_allclose(main_changes, 0., rtol=0., atol=1e-7)
            extra = changes[:len(years), advanced]
            maximum_year = int(np.argmax(np.abs(extra)))
            report(label, "maximum absolute change in the other 9 annual outputs, 2011-2035",
                   np.max(np.abs(main_changes)))
            report(label, "maximum change in annual advanced HIV diagnoses, 2011-2025",
                   extra[maximum_year])
            report(label, "year of maximum absolute advanced diagnosis change", years[maximum_year])
            report(label, "advanced diagnoses in that year at 0% initial advanced fraction",
                   reference[maximum_year, advanced])
            report(label, "advanced diagnoses in that year under the scenario",
                   reference[maximum_year, advanced] + extra[maximum_year])

    for stock in (58_000, 88_000):
        label = f"A, estimated 2010 total TB prevalence {stock:,}, NB refit"
        result = refit(label, replace(fixed, tb_active_0=stock))
        for metric in ("I_T_0", "joint_NRMSE_percent", "baseline_rate_2035",
                       "tb_onsets_2011", "beta_T", "negative_log_likelihood"):
            report(label, metric, result[metric])

    with (HERE / "reproduce_initial_conditions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["scenario", "measure", "value"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="ten_state_initial_") as scratch:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(scratch) / "numba")
        os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "mpl")
        os.environ["MPLBACKEND"] = "Agg"
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(PROJECT))
        run()
