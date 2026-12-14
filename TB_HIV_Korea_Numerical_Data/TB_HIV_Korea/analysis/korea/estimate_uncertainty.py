"""Paired bootstrap and parameter sensitivity for the Korean treatment-delay scenarios."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "TB_HIV_Ten_State"))
import care_delay_uncertainty as paired
from fit_model import data_and_observations, fit_nb_baseline
import parameter_sensitivity
from study_inputs import RECOVERED_TB, STUDY_INPUTS, study_inputs_for_scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=["bootstrap", "prcc"], required=True)
    parser.add_argument("--recovered", type=int, default=RECOVERED_TB)
    parser.add_argument("--reference", choices=["within-HIV", "HIV-negative"], default="within-HIV")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--draws-per-batch", type=int, default=512)
    args = parser.parse_args()
    if args.workers < 1 or args.replicates < 2 or args.recovered < 0:
        parser.error("Specify a positive worker count, at least two replicates and a nonnegative stock.")
    destination = HERE / "uncertainty" / f"{args.reference}_{args.recovered}" / args.analysis
    destination.mkdir(parents=True, exist_ok=True)
    multiplier = STUDY_INPUTS.relative_tb_risk if args.reference == "within-HIV" else 1.
    inputs = study_inputs_for_scenario(multiplier, recovered_tb=args.recovered)
    data, years, observed = data_and_observations()
    steps = 24
    _, fit = fit_nb_baseline(data, years, observed, steps, inputs=inputs)
    config = (inputs, fit, [fit["phi_tb"], fit["phi_hiv"]], steps)
    context = paired.fitted_context(*config)
    if args.analysis == "prcc":
        parameter_sensitivity.run(args.draws_per_batch, 271127, fitted_context=context,
                                  output=destination)
        return
    seed = 271126
    tasks = [(i, child, None) for i, child in enumerate(
        np.random.SeedSequence(seed).spawn(args.replicates), start=1)]
    delays = sorted({*paired.DELAYS, 365.25 / inputs.joint_tb_start})
    central = pd.DataFrame(paired.projections(*context[:3], delays=delays)).set_index("delay_days")
    with ProcessPoolExecutor(args.workers, initializer=paired.init_worker_from_fit, initargs=config) as pool:
        sample = partial(paired.one_sample, delays=delays)
        rows = [row for group in pool.map(sample, tasks, chunksize=2) for row in group]
    draws = pd.DataFrame(rows)
    if draws.duplicated(["replicate", "delay_days"]).any():
        raise ArithmeticError("Duplicate bootstrap replicate and delay.")
    intervals = []
    for days, point in central.iterrows():
        group = draws.loc[draws.delay_days.eq(days)]
        for metric, value in point.dropna().items():
            estimates = group[metric].to_numpy()
            if estimates.size != args.replicates or not np.isfinite(estimates).all():
                raise ArithmeticError(f"Missing results for delay {days}, outcome {metric}.")
            lower, median, upper = np.quantile(estimates, [.025, .5, .975])
            intervals.append(dict(delay_days=days, outcome=metric, estimate=value,
                                  lower95=lower, median=median, upper95=upper, replicates=args.replicates))
    draws.to_csv(destination / "replicates.csv", index=False)
    pd.DataFrame(intervals).to_csv(destination / "intervals.csv", index=False)
    design = dict(seed=seed, block_years=paired.BLOCK, replicates=args.replicates, steps_per_year=steps,
                  risk_reference=args.reference, fixed_inputs=asdict(inputs), historical_fit=fit, delay_days=delays)
    (destination / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
