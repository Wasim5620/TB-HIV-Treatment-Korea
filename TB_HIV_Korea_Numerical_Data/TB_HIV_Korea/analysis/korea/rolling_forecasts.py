"""Compute and score six expanding-window, one-year forecasts against persistence."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "TB_HIV_Ten_State"
sys.path.insert(0, str(PROJECT))

from compare_calibrations import calibrate
from fit_model import art_schedule, data_and_observations
from model import Simulation
from study_inputs import study_inputs_for_scenario


def main():
    data, years, observed = data_and_observations()
    targets = range(2020, 2026)
    rows = []
    for target in targets:
        n = int(np.flatnonzero(years == target).item())
        train = observed[:n]
        train_end = int(years[n - 1])
        if train_end != target - 1:
            raise ValueError("The training window must end immediately before the target year.")
        # Reuse the manuscript's demographic carry-forward and ART information cutoff.
        idx = np.minimum(np.arange(n + 1), n - 1)
        series = (data["births"][idx], data["background_mortality"][idx],
                  art_schedule(years[:n + 1], train_end))
        predictions = [("Previous-year count", "Both", train[-1])]
        for pathway in ("A", "B"):
            inputs = study_inputs_for_scenario(delayed=pathway == "B")
            history = Simulation(*(s[:n] for s in series), inputs=inputs)
            fit, theta = calibrate(history, train, np.ones_like(train), "NB")
            future, _, valid = Simulation(*series, inputs=inputs)(theta)
            if not valid or not fit["converged"]:
                raise ArithmeticError(f"Invalid forecast for pathway {pathway} in {target}")
            predictions.append(("Fitted model", pathway, future[n, :2]))

        train_mean = train.mean(axis=0)
        for model_name, pathway, prediction in predictions:
            error = prediction - observed[n]
            rows.append(dict(model=model_name, pathway=pathway, training_end=train_end, year=target,
                             tb_observed=observed[n, 0], tb_predicted=prediction[0],
                             hiv_observed=observed[n, 1], hiv_predicted=prediction[1],
                             tb_training_mean=train_mean[0], hiv_training_mean=train_mean[1],
                             tb_error=error[0], hiv_error=error[1],
                             joint_squared_scaled_error=np.mean((error / train_mean) ** 2)))
    predictions = pd.DataFrame(rows)
    summaries = []
    for (model_name, pathway), group in predictions.groupby(["model", "pathway"]):
        if group.year.to_list() != list(targets):
            raise ValueError("All configurations must use the same six forecast years.")
        summaries.append(dict(model=model_name, pathway=pathway, years=len(group),
                              tb_RMSE=np.sqrt(np.mean(group.tb_error**2)),
                              hiv_RMSE=np.sqrt(np.mean(group.hiv_error**2)),
                              joint_NRMSE_percent=100 * np.sqrt(group.joint_squared_scaled_error.mean())))
    scores = pd.DataFrame(summaries)
    predictions.to_csv(HERE / "rolling_predictions.csv", index=False)
    scores.to_csv(HERE / "rolling_scores.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
