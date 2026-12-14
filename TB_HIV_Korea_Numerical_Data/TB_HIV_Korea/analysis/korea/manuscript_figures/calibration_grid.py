"""Validate all fits and export annual, cumulative, delay and rolling forecast tables.

Use --refit to fit the full calibration grid. By default, load the two saved
tables. Both modes use the previously computed rolling and bootstrap results.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
MODEL = REVIEW.parents[1] / "TB_HIV_Ten_State"
sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(REVIEW))

from compare_calibrations import METHODS, SCHEMES, fit_group
from compare_method_scenarios import choose_weights
from study_inputs import study_inputs_for_scenario


def group(task):
    return fit_group(task, inputs=study_inputs_for_scenario(delayed=(task[0] == "B")))


def fit_grid(workers):
    # The closed data series begins in 2011. The initial selection uses 2011–2019;
    # each subsequent fit includes one successive validation year, through 2025.
    tasks = product(("A", "B"), SCHEMES, range(9, 16))
    with ProcessPoolExecutor(workers) as pool:
        blocks = list(pool.map(group, tasks))
    fits = pd.DataFrame([row for stats, _ in blocks for row in stats])
    predictions = pd.DataFrame([row for _, series in blocks for row in series])
    keys = ["pathway", "weight", "method", "training_end"]
    if len(fits) != 210 or fits.duplicated(keys).any() or not fits.converged.all():
        raise ValueError("Incomplete or unconverged calibration grid.")
    if predictions.duplicated(keys + ["year"]).any():
        raise ValueError("Duplicate annual predictions.")
    first = fits.query("pathway == 'A' and training_end == 2019").set_index(["method", "weight"])
    weights = choose_weights(first)
    fits["initial_selection_A"] = fits["method"].map(weights) == fits.weight
    fits.to_csv(HERE / "calibration_grid.csv", index=False)
    predictions.to_csv(HERE / "annual_fits.csv", index=False)


def export_history(fits, annual):
    query = "pathway == 'A' and weight == 'unit' and method == 'NB' and training_end == 2025"
    stats = fits.query(query).iloc[0]
    rows = annual.query(query).sort_values("year").copy()
    if rows.year.tolist() != list(range(2011, 2026)):
        raise ValueError("The observed and fitted series must span 2011 through 2025.")
    for key in ("tb", "hiv"):
        observed = rows[f"{key}_observed"].to_numpy()
        fitted = rows[f"{key}_predicted"].to_numpy()
        np.testing.assert_allclose(np.sqrt(np.mean((fitted - observed) ** 2)), stats[f"{key}_RMSE"])
        rows[f"{key}_observed_cumulative"] = np.cumsum(observed)
        rows[f"{key}_fitted_cumulative"] = np.cumsum(fitted)
    rows.to_csv(HERE / "figure_2_data.csv", index=False)


def export_delays():
    blocks = []
    for reference in ("within-HIV", "HIV-negative"):
        intervals = pd.read_csv(REVIEW / "uncertainty" / f"{reference}_1600000" /
                                "bootstrap" / "intervals.csv")
        for key in ("extra_untreated_art_tb_person_years", "extra_tb_onsets"):
            frame = intervals.loc[(intervals.outcome == key) &
                                  ~np.isclose(intervals.delay_days, 32.)].sort_values("delay_days").copy()
            np.testing.assert_allclose(frame.delay_days, [0., 10., 22., 22. / np.log(2.), 54.])
            if not frame.replicates.eq(500).all() or (frame.lower95 > frame.upper95).any():
                raise ValueError("Unexpected paired bootstrap results.")
            frame["reference"] = reference
            blocks.append(frame)
    pd.concat(blocks).to_csv(HERE / "figure_3_data.csv", index=False)


def export_rolling_scores(fits, annual):
    selected = fits.query("training_end == 2019 and pathway == 'A' and initial_selection_A")
    rows = annual.query("pathway == 'A'").merge(selected[["method", "weight"]], on=["method", "weight"],
                                                validate="many_to_one")
    train = rows.query("training_end == 2019 and period == 'fit'").assign(period="Initial fit")
    rolling = rows.query("period == 'holdout'").assign(period="One-year forecast")
    previous = pd.read_csv(REVIEW / "rolling_predictions.csv").query("model == 'Previous-year count'")
    previous = previous.assign(method="Persistence", period="One-year forecast")
    if len(train) != 27 or len(rolling) != 18 or len(previous) != 6:
        raise ValueError("The validation requires nine fitted years and six held-out years for each method.")
    forecasts = pd.concat([rolling, previous], ignore_index=True)
    scores = []
    group_means = annual.query("period == 'fit' and pathway == 'A' and method == 'NB' and weight == 'unit'")
    norm = group_means.groupby("training_end")[["tb_observed", "hiv_observed"]].mean().add_suffix("_mean")
    scored = forecasts.join(norm, on="training_end")
    for method, frame in scored.groupby("method"):
        residuals = frame[["tb_predicted", "hiv_predicted"]].to_numpy() - frame[["tb_observed", "hiv_observed"]].to_numpy()
        denom = frame[["tb_observed_mean", "hiv_observed_mean"]].to_numpy()
        tb_rmse, hiv_rmse = np.sqrt(np.mean(residuals ** 2, axis=0))
        scores.append(dict(method=method, tb_RMSE=tb_rmse, hiv_RMSE=hiv_rmse,
                           pooled_joint_NRMSE_percent=100 * np.sqrt(np.mean((residuals / denom) ** 2))))
    pd.DataFrame(scores).to_csv(HERE / "figure_s1_rolling_scores.csv", index=False)


def validate_full_fits(fits, annual):
    """Check completeness, observed counts and RMSE for each full-period fit."""
    years = list(range(2011, 2026))
    keys = ["pathway", "weight", "method"]
    points = annual.query("training_end == 2025 and period == 'fit'").copy()
    index = pd.MultiIndex.from_product([["A", "B"], SCHEMES, METHODS, years],
                                       names=[*keys, "year"])
    if points.duplicated([*keys, "year"]).any() or not index.sort_values().equals(
            points.set_index([*keys, "year"]).index.sort_values()):
        raise ValueError("Expected one annual series per pathway, weight and method.")
    if points.groupby("year")[["tb_observed", "hiv_observed"]].nunique().ne(1).any().any():
        raise ValueError("Observed annual counts must agree across all calibrations.")
    stats = fits.query("training_end == 2025").set_index(keys)
    for outcome in ("tb", "hiv"):
        errors = points[f"{outcome}_predicted"] - points[f"{outcome}_observed"]
        rmse = points.assign(sq=errors**2).groupby(keys).sq.mean().pow(.5)
        np.testing.assert_allclose(rmse, stats.loc[rmse.index, f"{outcome}_RMSE"])


def export_tables():
    fits = pd.read_csv(HERE / "calibration_grid.csv")
    annual = pd.read_csv(HERE / "annual_fits.csv")
    validate_full_fits(fits, annual)
    export_history(fits, annual)
    export_delays()
    export_rolling_scores(fits, annual)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.refit:
        fit_grid(args.workers)
    export_tables()
