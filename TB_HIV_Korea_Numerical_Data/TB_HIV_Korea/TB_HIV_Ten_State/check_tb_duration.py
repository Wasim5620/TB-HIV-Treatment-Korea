"""Table S6 compares two treatment-start conventions with zero initial recovered stock."""
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from compare_calibrations import calibrate, observation_weights
from fit_model import ROOT, art_schedule, data_and_observations
from model import Inputs, Simulation
from policy_projection import PolicyProjection


def main():
    data, years, observed = data_and_observations()
    default = Inputs(tb_start=365.25 / 22., joint_tb_start=365.25 / 22., recovered_tb_0=0.)
    rows = []
    for convention, days in (("22-day mean", 22.), ("22-day exponential median", 22. / np.log(2))):
        # Only the general untreated TB exit is changed. Joint-treatment and ART
        # schedules keep their baseline values to isolate this particular assumption.
        model = Simulation(data["births"], data["background_mortality"], art_schedule(years, years[-1]),
                           inputs=replace(default, tb_start=365.25 / days))
        for method, scheme in (("WLSQ", "inverse_count_global"), ("PLE", "inverse_sqrt_global"),
                               ("NB", "unit")):
            fit, theta = calibrate(model, observed, observation_weights(observed, scheme), method)
            totals, _, valid = model(theta)
            if not valid or not fit["converged"]:
                raise ArithmeticError(f"Failed {method} with {convention}")
            residual = (totals[:, :2] - observed) / observed.mean(axis=0)
            tb_rmse, hiv_rmse = np.sqrt(np.mean((totals[:, :2] - observed)**2, axis=0))
            projection = PolicyProjection({
                "historical_fit": {"theta": theta, "method": method, "tb_RMSE": tb_rmse,
                                   "hiv_RMSE": hiv_rmse}, "steps_per_year": model.steps,
                "fixed_inputs": asdict(model.inputs)})
            target_rates = [projection.required_rate(y)["required_effective_rate"] for y in (2030, 2035)]
            rows.append(dict(convention=convention, mean_days=days, method=method, weight=scheme,
                             beta_T=theta[0], initial_untreated_tb_fraction=theta[1],
                             R_T_2011=model.frozen_reproduction(theta)["R_T_frozen"],
                             joint_NRMSE_percent=100 * np.sqrt(np.mean(residual**2)),
                             baseline_rate_2035=projection.rate_at(0., 2035),
                             required_enrollment_percent_per_year=100 * np.max(target_rates),
                             boundary_parameters=fit["boundary_parameters"]))
    results = pd.DataFrame(rows)
    calibration = ROOT / "Results" / "Calibration"
    calibration.mkdir(parents=True, exist_ok=True)
    results.to_csv(calibration / "tb_duration_refits.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
