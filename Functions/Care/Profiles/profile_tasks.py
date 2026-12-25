"""Profile conditional one-coordinate likelihoods in the corrected treatment and care model.

This file runs as a staged child of run_profiles.py. At each fixed coordinate,
reoptimize the other six free parameters, retaining the steady untreated share,
the three fit-specific diagnosed mortality rates and the care assumptions.
Search the connected support around the optimum until a likelihood ratio of
eight or a parameter bound is reached on either side.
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


def steady(cfg):
    days = cfg.pre_days + 365.25/cfg.start
    return days/(days+cfg.tb_days)

def constrained(cfg, fix=None):
    extra=dict(fix or {})
    assert 'initial_untreated_tb_fraction' not in extra
    extra['initial_untreated_tb_fraction']=steady(cfg)
    return Problem(cfg,fix=extra)

def anchor(label,book):
    """Reconstruct the saved mortality-calibrated fit and cross-check the likelihood."""
    import model as m,study as s
    from dataclasses import replace
    fit=pd.read_csv(book, float_precision='round_trip').set_index('case').loc[label]
    assert fit.init_policy=='steady' and fit.calendar_mortality and fit.parameter_count==7
    args=dict(r0=fit.r0,calendar_mortality=True,interruption=fit.interrupt,
              return_years=fit.return_years,pre_days=fit.pre_days,pre_relative=fit.weight,
              rapid_rr=fit.multiplier_early,risk=fit.multiplier_late,
              floor_fraction=fit.reactivation_floor_fraction,
              mortality_d=tuple(float(fit[k]) for k in ('mu1','mu2','mu3')))
    cfg=replace(m.Inputs(),**args)
    np.testing.assert_allclose(cfg.r0, {'care_175':.00175,'care_240':.00240}[label],atol=1.e-14,rtol=0)
    np.testing.assert_allclose([steady(cfg)]*2,[fit.initial_untreated_tb_fraction,fit.derived_share],atol=1.e-14,rtol=0)
    z=fit[KEYS].to_numpy(float)
    z[1]=steady(cfg)
    problem=constrained(cfg)
    ev,x,ok=problem.simulate(z)
    if not ok:raise ArithmeticError("The reference could not be integrated.")
    m.validate(ev,x,s.series(15)[0])
    np.testing.assert_allclose(s.rates(15,ev),cfg.mortality_d,atol=2.e-7,rtol=0.)
    extra=s.comparison(*s.paired(cfg,z,x[-1]))['extra']
    np.testing.assert_allclose(extra,fit.extra,atol=1.e-6,rtol=0)
    sizes = np.array([fit.phi_tb,fit.phi_hiv])
    obj = score(ev,sizes)
    np.testing.assert_allclose(obj,fit.objective,atol=5.e-6,rtol=0)
    alt, *_ = problem.fit(initial=np.vstack([z, seeds()]))
    if not alt["converged"] or abs(alt["objective"] - obj) > 5.e-5:
        raise ArithmeticError("Recheck the calibration before profiling.")
    print(label,'share',z[1],'NLL',obj,'extra',extra,flush=True)
    return cfg,z,sizes,obj

def profile(job):
    name, cfg, mle, phi, base = job
    z0 = np.r_[mle, phi]
    center = float(z0[NAMES.index(name)])
    size_profile = name in SIZE
    if size_profile:
        lo, hi = np.exp(cal.SIZE_LO), np.exp(cal.SIZE_HI)
    else:
        idx = NAMES.index(name)
        problem = constrained(cfg)
        lo, hi = problem.lo[idx], problem.hi[idx]
    if not lo <= center <= hi:
        raise ArithmeticError(f"{name} estimate outside optimization bounds")
    rows, solutions = {}, {}

    def store(target, z, sizes, objective, fit):
        lr = 2. * (objective - base)
        if lr < -1.e-4:
            raise ArithmeticError(
                f"Better fit found at {name}={target:g}, LR={lr:g}. Refit first.")
        assert z[1] == steady(cfg)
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
            p = constrained(cfg, fix=fixed_mean)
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


def main(book,dest,cases,workers):
    if workers<1:raise ValueError('Use at least one worker.')
    with ProcessPoolExecutor(max_workers=min(workers,7)) as pool:
        for label in cases:
            vals=anchor(label,book)
            jobs=[(key,*vals) for key in NAMES if key!='initial_untreated_tb_fraction']
            profiles=list(pool.map(profile,jobs))
            points=pd.DataFrame([r for rows,_ in profiles for r in rows])
            limits=pd.DataFrame([lim for _,lim in profiles])
            if points.duplicated(['parameter','target']).any() or len(limits)!=7:
                raise ArithmeticError('Duplicate or missing profile results.')
            for frame in [points,limits]:
                frame.insert(0,'case',label)
                frame['r0']=vals[0].r0
                for idx,value in enumerate(vals[0].mortality_d,1):frame[f'mu{idx}']=value
                frame['fixed_share']=steady(vals[0])
            assert points.converged.all()
            assert (points.fixed_share==points.initial_untreated_tb_fraction).all()
            assert points.groupby('parameter').LR.min().eq(0.).all()
            for row in limits.itertuples():
                series=points[points.parameter==row.parameter]
                for side in ['lower','upper']:
                    limit=getattr(row,side)
                    if not getattr(row,side+'_bound'):
                        near=series.iloc[np.argmin(abs(series.target.to_numpy()-limit))]
                        assert abs(near.LR-CUTOFF)<.0011,(row,side)
            folder=dest/label
            folder.mkdir(parents=True,exist_ok=True)
            points.to_csv(folder/'profiles.csv',index=False)
            limits.to_csv(folder/'profile_ranges.csv',index=False)
            print(label,'saved',len(points),'profile points',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--book',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('cases',nargs='+',choices=['care_240','care_175'])
    args=p.parse_args()
    main(args.book,args.out,args.cases,args.workers)
