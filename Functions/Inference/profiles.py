"""Conditional one-coordinate profile likelihoods for the revised 11-state model.

Run after the reference calibration with python -B profiles.py --workers 4.
For each coordinate all seven other estimates are reoptimized. The data-derived
input rates stored with the fit, including the mortality schedule, stay fixed.
Reported limits describe the connected region around the fitted maximum.
The search is local and stops after reaching a likelihood ratio of eight
on each side or an optimization bound, whichever comes first.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

import calibration as cal
from study import Problem, KEYS, OUT, OBS, reference, seeds

SIZE = ("phi_tb", "phi_hiv")
NAMES = tuple(KEYS) + SIZE
CUTOFF = float(chi2.ppf(.95, 1))
# Initial grid steps are in original units except for the two NB sizes (log).
STEP = dict(beta_T=1.25, initial_untreated_tb_fraction=.004,
            hiv_beta_0=.0038, hiv_pressure_decay=.0028,
            undiagnosed_hiv_0=65., reactivation_decay=.0008,
            phi_tb=.095, phi_hiv=.13)


def score(means, sizes):
    """Unweighted joint negative log likelihood, identical to calibration."""
    means = np.maximum(means[:, :2], 1.e-10)
    if not np.isfinite(means).all() or not np.all(np.asarray(sizes) > 0.):
        raise ArithmeticError("Nonfinite profile expectations or invalid sizes.")
    score_value = float(cal.negative_binomial_loss(OBS, means, sizes).sum())
    if not np.isfinite(score_value):
        raise ArithmeticError("Nonfinite negative log likelihood.")
    return score_value


def anchor():
    """Score the archived solution and guard against a superior multi-start fit."""
    cfg, z = reference()
    z = np.asarray(z, dtype=float)
    if z.shape != (6,) or set(NAMES) != set(STEP):
        raise ValueError("Profiles require six mean parameters and two NB sizes.")
    problem = Problem(cfg)
    ev, _, ok = problem.simulate(z)
    if not ok:
        raise ArithmeticError("The archived reference could not be integrated.")
    sizes = cal.update_sizes(OBS, np.maximum(ev[:, :2], 1.e-10), np.ones_like(OBS))
    obj = score(ev, sizes)
    fit, _, *_ = problem.fit(initial=np.vstack([z, seeds()]))
    if not fit["converged"] or abs(fit["objective"] - obj) > 5.e-5:
        raise ArithmeticError("Recheck reference calibration before profiling.")
    return cfg, z, np.asarray(sizes, float), obj


def profile(job):
    name, cfg, mle, phi, base = job
    z0 = np.r_[mle, phi]
    center = float(z0[NAMES.index(name)])
    size_profile = name in SIZE
    if size_profile:
        lo, hi = np.exp(cal.SIZE_LO), np.exp(cal.SIZE_HI)
    else:
        idx = NAMES.index(name)
        problem = Problem(cfg)
        lo, hi = problem.lo[idx], problem.hi[idx]
    if not lo <= center <= hi:
        raise ArithmeticError(f"{name} estimate outside optimization bounds")
    rows, solutions = {}, {}

    def store(target, z, sizes, objective, fit):
        lr = 2. * (objective - base)
        if lr < -1.e-4:
            raise ArithmeticError(
                f"Better fit found at {name}={target:g}, LR={lr:g}. Refit first.")
        coords = dict(zip(NAMES, np.r_[z, sizes]))
        if not np.isclose(coords[name], target, rtol=1.e-10, atol=1.e-12):
            raise ArithmeticError(f"The fit did not keep {name} fixed at {target:g}.")
        rows[target] = dict(
            parameter=name, target=target, LR=max(0., lr), estimate=center,
            objective=objective, converged=True, starts=fit.get("starts", 0),
            successful_starts=fit.get("successful_starts", 0),
            boundary_parameters=fit.get("boundary_parameters", ""), **coords)
        solutions[target] = z.copy()

    store(center, mle, phi, base, {})

    def evaluate(target, thorough=False):
        target = float(np.clip(target, lo, hi))
        if target not in rows:
            previous = min(solutions, key=lambda v: abs(v - target))
            starts = [solutions[previous]]
            if previous != center:
                starts.append(mle)
            if previous == center or thorough:
                starts.append(seeds()[1])
            # For a size profile both mean series are fitted with one size
            # fixed. For a mean profile both sizes remain nuisance estimates.
            fixed_mean = {} if size_profile else {name: target}
            p = Problem(cfg, fix=fixed_mean)
            opts = {"fixed_size": (name, target)} if size_profile else {}
            try:
                fit, z, ev, _ = p.fit(initial=np.asarray(starts), **opts)
            except ArithmeticError:
                fit, z, ev, _ = p.fit(initial=seeds(), **opts)
            sizes = np.array([fit[k] for k in SIZE])
            obj = score(ev, sizes)
            if not fit["converged"] or abs(obj - fit["objective"]) > 1.e-5:
                raise ArithmeticError(f"Inconsistent likelihood at {name}={target:g}.")
            store(target, z, sizes, obj, fit)
        return rows[target]["LR"]

    def flank(direction, bound):
        if center == bound:
            return center, True
        delta = STEP[name]
        previous = center
        for i in range(64):
            val = (previous * np.exp(direction * delta) if size_profile else
                   previous + direction * delta)
            val = float(np.clip(val, lo, hi))
            lr = evaluate(val, thorough=(i % 4 == 3))
            if lr >= 8. or val == bound:
                break
            # Adapt slowly to the accumulated profile distance. Avoid large
            # multiplicative extrapolations for weakly identified NB sizes.
            delta *= 1.08 if i < 12 else 1.30
            if size_profile:
                delta = min(delta, .35)
            previous = val
        else:
            raise ArithmeticError(f"{name} profile search did not terminate.")

        def side():
            return sorted((v for v in rows if (v - center) * direction >= 0.),
                          reverse=(direction < 0))

        # Fill steep sections before refining the threshold crossings.
        for _ in range(3):
            vals = side()
            for a, b in zip(vals, vals[1:]):
                if min(evaluate(b), 8.) - evaluate(a) > 1.7:
                    evaluate(np.sqrt(a*b) if size_profile else (a+b)/2.)
        vals = side()
        outer = next((i for i,v in enumerate(vals) if evaluate(v) >= CUTOFF), None)
        if outer is None:
            if vals[-1] != bound:
                raise ArithmeticError(f"Unresolved limit for {name}.")
            return float(bound), True
        if any(evaluate(v) < CUTOFF - 1.e-5 for v in vals[outer+1:]):
            raise ArithmeticError(f"Disconnected support for {name}. Review grid.")
        inside, outside = vals[outer-1], vals[outer]
        # Safeguarded secant iterations. These are additional nuisance refits.
        for _ in range(12):
            low, high = evaluate(inside), evaluate(outside)
            if min(CUTOFF - low, high - CUTOFF) < 1.e-5:
                break
            a = np.clip((CUTOFF-low)/(high-low), .06, .94)
            candidate = inside + a * (outside-inside)
            lr = evaluate(candidate, thorough=True)
            if lr >= CUTOFF:
                outside = candidate
            else:
                inside = candidate
        low, high = evaluate(inside), evaluate(outside)
        if min(CUTOFF - low, high - CUTOFF) > 1.e-3:
            raise ArithmeticError(f"Failed to resolve the LR threshold for {name}.")
        limit = inside + (outside-inside)*(CUTOFF-low)/(high-low)
        return float(limit), False

    lower, left_bound = flank(-1, lo)
    upper, right_bound = flank(1, hi)
    if not lower <= center <= upper:
        raise ArithmeticError(f"Profile bounds exclude the solution for {name}.")
    limits = dict(parameter=name, estimate=center, lower=lower, upper=upper,
                  lower_bound=left_bound, upper_bound=right_bound,
                  evaluations=len(rows), cutoff=CUTOFF,
                  search_lower=lo, search_upper=hi)
    print(f"{name}: {center:.8g} [{lower:.8g}, {upper:.8g}], "
          f"{len(rows)} points", flush=True)
    return [rows[k] for k in sorted(rows)], limits


def main(workers=4):
    if workers < 1:
        raise ValueError("Use at least one worker.")
    anchor_values = anchor()
    jobs = [(key, *anchor_values) for key in NAMES if key != "initial_untreated_tb_fraction"]
    if workers == 1:
        pairs = list(map(profile, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            pairs = list(pool.map(profile, jobs))
    points = pd.DataFrame([r for curve, _ in pairs for r in curve])
    limits = pd.DataFrame([r for _, r in pairs])
    if points.duplicated(["parameter", "target"]).any() or len(limits) != 7:
        raise ArithmeticError("Duplicate or missing profile results.")
    dest = Path(OUT)
    dest.mkdir(parents=True, exist_ok=True)
    points.to_csv(dest/"profiles.csv", index=False)
    limits.to_csv(dest/"profile_ranges.csv", index=False)
    print("Saved", len(points), "points in seven conditional profiles.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
