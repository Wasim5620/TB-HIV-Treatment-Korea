"""Recompute the six prevention forecasts, historical indices and forecast intervals.

Run fit_endpoints.py and the within-HIV bootstrap first. Outputs are CSV files
in this directory. Use --figure-4-only to regenerate the prevention tables alone.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parent
sys.path.insert(0, str(DATA.parents[1] / "TB_HIV_Ten_State"))
sys.path.insert(0, str(DATA))
from prevention_trajectories import build_series, save_series
from forecast_intervals import run as export_forecast_intervals
from model import NAMES
from policy_projection import PolicyProjection
from study_inputs import study_inputs_for_scenario


def export_invasion_indices(estimates):
    selection = estimates.query("reference == 'HIV-negative' and method == 'NB' and "
                                "weight == 'unit' and historical_pathway == 'A'")
    if len(selection) != 1:
        raise ValueError("Expected the national immediate-care NB fit for Figure S2.")
    row = selection.iloc[0]
    fit = {"method": "NB", "theta": row[list(NAMES)].to_numpy(dtype=float),
           "tb_RMSE": row.tb_RMSE, "hiv_RMSE": row.hiv_RMSE}
    policy = PolicyProjection({"historical_fit": fit, "fixed_inputs": asdict(study_inputs_for_scenario()),
                               "steps_per_year": 24})
    indices = policy.references(np.zeros(len(policy.years))).loc[~policy.future].set_index("year")
    for year in [2011, 2025]:
        np.testing.assert_allclose(indices.loc[year, ["R_T_frozen", "R_H_frozen"]],
                                   [row[f"R_T_frozen_{year}"], row[f"R_H_frozen_{year}"]], atol=1e-10)
    indices.to_csv(OUT / "figure_s2_indices.csv")


def method_thresholds(endpoints):
    """Return the enrollment percentages by reference, treatment history and method."""
    methods = [("NB", "unit"), ("PLE", "inverse_sqrt_global")]
    histories = [("A", "A"), ("A", "B"), ("B", "B")]
    order = pd.MultiIndex.from_tuples(histories, names=["historical_pathway", "future_pathway"])
    values = endpoints.set_index(["reference", "historical_pathway", "future_pathway",
                                  "method", "weight"]).minimum_effective_enrollment_per_year_for_both
    if len(values) != 12 or values.index.has_duplicates:
        raise ValueError("Expected 12 distinct pathway, reference and method combinations.")
    return {ref: 100 * values.loc[ref].unstack(["method", "weight"]).loc[order, methods]
            for ref in ("HIV-negative", "within-HIV")}


def run(only_forecast=False):
    save_series(*build_series())
    if only_forecast:
        return
    endpoints = pd.read_csv(DATA / "scenario_endpoints.csv")
    estimates = pd.read_csv(DATA / "parameter_estimates.csv")
    export_invasion_indices(estimates)
    export_forecast_intervals()
    for reference, table in method_thresholds(endpoints).items():
        print(f"Minimum annual enrollment (%) for {reference}")
        print(table.to_string())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure-4-only", action="store_true",
                        help="Recalculate only the prevention trajectories and deadline tables.")
    run(only_forecast=parser.parse_args().figure_4_only)
