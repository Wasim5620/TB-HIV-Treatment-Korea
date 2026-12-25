"""Profile the initial annual reactivation rate and project each refitted model.

Run python -B reactivation.py --workers 2 after study.py. Each positive rate
requires a new fit of six means and two negative-binomial sizes. At exactly
zero the decay coefficient drops out and is omitted. The mortality inputs
remain those of the primary fit throughout. The likelihood ratio is relative
to the best joint fit found, allowing the initial rate to vary. The cutoff is
a nominal one-coordinate reference. Boundary and inactive parameters can
invalidate the usual chi-square approximation.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

from calibration import negative_binomial_loss
from study import KEYS, OBS, OUT, Problem, comparison, paired, reference, seeds

CUTOFF = float(chi2.ppf(.95, 1))


def fit_rate(job):
    """Return the best converged multistart solution at a single fixed rate."""
    rate, base, zref, warm, full = job
    c = replace(base, r0=float(rate))
    zero = rate == 0.
    # Setting k_R to zero at r0=0 merely supplies the simulator with a number.
    fixed = {"reactivation_decay": 0.} if zero else {}
    problem = Problem(c, fix=fixed)
    trial = zref.copy()
    trial[0] = max(1., zref[0] - 1.e5 * (rate-base.r0))
    trial[1] = .14
    trial[-1] = .085
    starts = np.vstack([zref, trial, seeds()[[3, 5]]])
    if warm is not None:
        starts = np.vstack([warm, starts])
    if full:
        starts = np.vstack([starts, seeds()])
    starts = np.unique(starts, axis=0)
    f, z, events, stocks = problem.fit(initial=starts)
    sizes = np.array([f["phi_tb"], f["phi_hiv"]])
    score = negative_binomial_loss(
        OBS, np.maximum(events[:, :2], 1.e-10), sizes).sum()
    if not (f["converged"] and np.isfinite(score)
            and abs(f["objective"] - score) < 1.e-5):
        raise ArithmeticError(f"Invalid refit at r0={rate:.10g}.")
    f.update(comparison(*paired(c, z, stocks[-1])))
    f.update(dict(zip(["mu1", "mu2", "mu3"], c.mortality_d)))
    f.update(r0=rate, r0_per1000=1000*rate, decay_active=not zero,
             at_bound=bool(f["boundary_parameters"]))
    if zero:
        f["reactivation_decay"] = np.nan
    return rate, f, z


def main(workers):
    if workers < 1:
        raise ValueError("Use at least one worker.")
    base, zref = reference()
    primary = pd.read_csv(OUT / "fit.csv").iloc[0]
    if KEYS[-1] != "reactivation_decay" or len(KEYS) != 6:
        raise ValueError("This analysis requires a reactivation model.")
    # Finer grid near zero guards against a narrow low-rate optimum.
    grid = np.unique(np.r_[np.arange(0, 3501, 50)/1.e6,
                           np.arange(5, 150, 10)/1.e6,
                           .0014, base.r0, .0021])
    rows, solutions = {}, {}

    def save(result):
        rate, f, z = result
        if rate not in rows or f["objective"] <= rows[rate]["objective"] + 1.e-10:
            rows[rate], solutions[rate] = f, z
        return rows[rate]["objective"]

    jobs = [(x, base, zref, None, x in (0., base.r0, .0014, .0021)) for x in grid]
    if workers == 1:
        for result in map(fit_rate, jobs):
            save(result)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(fit_rate, jobs):
                save(result)

    def objective(x, full=False):
        x = float(x)
        if x not in rows or full:
            nearest = sorted(solutions, key=lambda k: abs(k-x))[:2]
            warm = np.array([solutions[k] for k in nearest])
            return save(fit_rate((x, base, zref, warm, full)))
        return rows[x]["objective"]

    if (abs(objective(base.r0)-primary.objective) > 5.e-5 or
            abs(rows[base.r0]["extra"]-primary.extra) > .01):
        raise ArithmeticError("Reference fit or treatment difference changed.")
    # Extend the upper grid if the last values could still have support.
    while True:
        last = float(grid[-1])
        best = min(map(objective, grid))
        if (2*(objective(last)-best) > CUTOFF+1. and
                objective(last) > objective(grid[-2])):
            break
        if last >= .01:
            raise ArithmeticError("Increase the rate search interval.")
        extension = last + np.arange(1, 11)*.00005
        for x in extension:
            objective(x)
        grid = np.r_[grid, extension]

    # Refit the neighborhood of each grid minimum from additional starting
    # points. Optimize all local minima, including minima near the zero endpoint.
    print(f"{len(grid)} grid fits complete, refining minima.", flush=True)
    candidates = set(grid)
    for i, x in enumerate(grid):
        before = grid[max(0, i-1)]
        after = grid[min(len(grid)-1, i+1)]
        if objective(x) <= min(objective(before), objective(after)):
            objective(x, full=True)
            optimum = minimize_scalar(objective, bounds=(before, after),
                                      method="bounded", options={"xatol": 1.e-10})
            if not optimum.success:
                raise ArithmeticError("Scalar optimization failed.")
            objective(optimum.x, full=True)
            candidates.add(optimum.x)
    best_x = min(rows, key=objective)
    best = objective(best_x)
    candidates.add(best_x)
    print(f"Joint optimum r0={best_x:.10g}, NLL={best:.9f}", flush=True)

    def residual(x):
        return 2*(objective(x)-best)-CUTOFF

    # Retain each crossing separately in case support is disconnected.
    roots = set()
    xs = sorted(candidates)
    for a, b in zip(xs, xs[1:]):
        if residual(a)*residual(b) <= 0.:
            root = brentq(residual, a, b, xtol=1.e-12)
            objective(root, full=True)
            if abs(residual(root)) > 1.e-4:
                raise ArithmeticError("Unstable likelihood threshold.")
            roots.add(root)
    if not roots or min(map(objective, rows)) < best - 1.e-6:
        raise ArithmeticError("Recheck search range and likelihood minimum.")

    records = []
    for x in sorted(candidates | roots):
        lr = max(0., 2*(objective(x)-best))
        records.append(dict(r0=x, LR=lr, cutoff=CUTOFF, is_best=x==best_x,
                            is_reference=x==base.r0, is_crossing=x in roots,
                            in_support=(lr <= CUTOFF or x in roots), **{
                                k:v for k,v in rows[x].items() if k != "r0"}))
    df = pd.DataFrame(records)
    assert df.is_best.sum() == df.is_reference.sum() == 1
    assert df.r0.is_unique and df.converged.all()
    df.to_csv(OUT / "reactivation.csv", index=False)
    show = df.is_best | df.is_crossing | df.r0.isin([0., .0014, base.r0, .0021, .0035])
    print(df.loc[show, ["r0","LR","beta_T","fit_pct","extra","boundary_parameters"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args().workers)
