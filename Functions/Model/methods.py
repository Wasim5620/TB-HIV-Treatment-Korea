"""Reference 12-state model, varying training history, objective and observation weights.

Run python methods.py --workers 4. All methods and weighting rules are applied
inside each training window. Scores are unweighted. Rate projections compare
two future options from each fitted history, with no preventive expansion.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import argparse

from experiment import Problem, OUT, OBS, Y, RATE, last, seeds, series, rt, np, pd
from calibration import calibrate, project, negative_binomial_loss
from model import Simulation, validate

SCHEMES = {
    "unit": (0., False),
    "inverse_sqrt_global": (.5, False),
    "inverse_count_global": (1., False),
    "inverse_sqrt_within_disease": (.5, True),
    "inverse_count_within_disease": (1., True),
}
METHODS = ("WLSQ", "PLE", "NB")
IDS = ["pathway", "weight", "method"]


def observation_weights(train, name):
    """Normalize objective multipliers to mean one globally or per disease."""
    power, within = SCHEMES[name]
    w = np.maximum(train, 1.)**(-power)
    w /= w.mean(axis=0 if within else None, keepdims=True)
    np.testing.assert_allclose(w.mean(axis=0 if within else None), 1.)
    return w


def forecast_row(key, n, pred):
    err = pred - OBS[n]
    return dict(**key, origin=Y[n-1], target=Y[n],
                obs_tb=OBS[n, 0], obs_hiv=OBS[n, 1], pred_tb=pred[0], pred_hiv=pred[1],
                err_tb=err[0], err_hiv=err[1], norm2=np.mean((err/OBS[:n].mean(axis=0))**2))


def objective_check(method, y, mu, wt, fit):
    if method == "WLSQ":
        val = (mu-y)**2
    elif method == "PLE":
        val = 2 * (y * np.log(y/mu) + (mu-y))
    else:
        val = negative_binomial_loss(y, mu, np.array([fit["phi_tb"], fit["phi_hiv"]]))
    np.testing.assert_allclose((val*wt).sum(), fit["objective"], rtol=1.e-7, atol=1.e-6)


def worker(job):
    pathway, name, method, n = job
    key = dict(pathway=pathway, weight=name, method=method)
    p = Problem(12, "korea", n)
    p.inputs = replace(p.inputs, art_tb_delayed=(pathway == "B"), reactivation=RATE)
    p.sim = Simulation(*series(n), inputs=p.inputs, steps=24)
    idx = p.ids
    guesses = np.clip(seeds(12)[:, idx], p.lo[idx]+1.e-10, p.hi[idx]-1.e-10)
    train = OBS[:n]
    wt = observation_weights(train, name)
    box = p.names, p.lo[idx], p.hi[idx], guesses
    f, w = calibrate(p, train, method=method, weights=wt, search=box)
    z = p.decode(w)
    e, x, ok = p.simulate(z)
    if not ok or np.any(z < p.lo-1.e-8) or np.any(z > p.hi+1.e-8):
        raise ArithmeticError(f"Invalid fit at {job}")
    validate(e, x, p.sim.births)
    np.testing.assert_allclose(p.sim.params, p.sim.inputs.rates())
    assert z[-1] == RATE and p.sim.inputs.art_tb_delayed == (pathway == "B")
    mu = e[:, :2]
    objective_check(method, train, mu, wt, f)
    err = mu-train
    cfg, theta = p.sim.inputs, z[:-1]
    f = dict(**key, train_end=Y[n-1], free_mean=len(idx), r0=z[-1],
             fit_pct=100*np.sqrt(np.mean((err/train.mean(axis=0))**2)),
             tb_fit_rmse=np.sqrt(np.mean(err[:, 0]**2)), hiv_fit_rmse=np.sqrt(np.mean(err[:, 1]**2)), **f)
    if n < len(Y):
        pred = project(cfg, theta, x[-1], last(n), years=1, elapsed=n)[0][0, :2]
        return f, [forecast_row(key, n, pred)], [], []
    history = [dict(**key, year=year, pred_tb=m[0], pred_hiv=m[1], obs_tb=y[0], obs_hiv=y[1])
               for year, m, y in zip(Y, mu, train)]
    # This same fitted population starts the two future paths, even after B history.
    a, _, ra = project(replace(cfg, art_tb_delayed=False), theta, x[-1], last(n), elapsed=n)
    b, _, rb = project(replace(cfg, art_tb_delayed=True), theta, x[-1], last(n), elapsed=n)
    f.update(R_T35=rt(12, z), extra=(b[:, 0]-a[:, 0]).sum(), cum_A=a[:, 0].sum(),
             cum_B=b[:, 0].sum(), A30=ra[4], B30=rb[4], A35=ra[-1], B35=rb[-1])
    scenarios = [dict(**key, year=int(Y[-1]+i+1), rate_A=ra[i], rate_B=rb[i],
                      tb_A=a[i, 0], tb_B=b[i, 0], hiv_A=a[i, 1], hiv_B=b[i, 1],
                      extra=b[i, 0]-a[i, 0]) for i in range(len(ra))]
    return f, [], history, scenarios


def run(workers=4):
    jobs = list(product(["A", "B"], SCHEMES, METHODS, range(15, 8, -1)))
    print(f"Starting {len(jobs)} method and weight refits", flush=True)
    data = []
    with ProcessPoolExecutor(max_workers=min(4, workers)) as pool:
        for i, value in enumerate(pool.map(worker, jobs), 1):
            data.append(value)
            if i % 35 == 0:
                print(f"Completed {i}/{len(jobs)}", flush=True)
    fits = pd.DataFrame([r[0] for r in data])
    baseline = dict(pathway="both", weight="unit", method="carry_forward")
    preds = pd.DataFrame([row for r in data for row in r[1]] +
                         [forecast_row(baseline, n, OBS[n-1]) for n in range(9, 15)])
    history = pd.DataFrame([row for r in data for row in r[2]])
    scenarios = pd.DataFrame([row for r in data for row in r[3]])
    scores = []
    for ids, g in preds.groupby(IDS, sort=False):
        assert set(g.target) == set(Y[9:]) and (g.target == g.origin+1).all()
        scores.append(dict(zip(IDS, ids), rolling_pct=100*np.sqrt(g.norm2.mean()),
                           tb_roll_rmse=np.sqrt(np.mean(g.err_tb**2)),
                           hiv_roll_rmse=np.sqrt(np.mean(g.err_hiv**2)),
                           tb_bias=g.err_tb.mean(), hiv_bias=g.err_hiv.mean(),
                           tb_over=int((g.err_tb > 0).sum()), hiv_over=int((g.err_hiv > 0).sum())))
    summary = pd.DataFrame(scores).merge(fits[fits.train_end == Y[-1]], on=IDS, how="left",
                                         validate="one_to_one", sort=False)
    assert [len(d) for d in (fits, preds, history, scenarios, summary)] == [210, 186, 450, 300, 31]
    assert fits.converged.all() and fits.successful_starts.min() >= 1
    np.testing.assert_allclose(scenarios.groupby(IDS).extra.sum().values,
                               summary.dropna(subset=["extra"]).set_index(IDS).sort_index().extra.values)
    if (OUT/"summary.csv").exists():
        ref = pd.read_csv(OUT/"summary.csv").query("states == 12 and trial == 'korea'").iloc[0]
        row = summary.set_index(IDS).loc[("A", "unit", "NB")]
        for col in ["fit_pct", "rolling_pct", "beta_T", "extra", "A35", "B35"]:
            np.testing.assert_allclose(row[col], ref[col], rtol=1.e-5)
    for name, frame in [("summary", summary), ("fits", fits), ("predictions", preds),
                        ("history", history), ("scenarios", scenarios)]:
        frame.to_csv(OUT/f"methods_{name}.csv", index=False)
    print(summary[IDS+["fit_pct", "rolling_pct", "beta_T", "extra", "A35", "B35",
                       "boundary_parameters"]].round(4).to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args().workers)
