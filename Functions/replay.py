"""Reintegrate conditional fits for Figures 2–4 and S1–S3 in an isolated study tree.

The public entry point is Functions.Study.reconstruct. No optimizer runs in this
worker. The fitted coefficients, dispersion sizes and bootstrap resampling
indices come from the saved analyses.
"""
from pathlib import Path
from functools import lru_cache
import json
import os
import runpy
import sys
import warnings

ROOT = Path(__file__).resolve().parent
for name in ('OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'OMP_NUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.path.insert(0, str(ROOT / 'Model'))

import numpy as np
import pandas as pd
import experiment as ex
import article
from profiles import CUT, bounds
from calibration import negative_binomial_loss
from bootstrap import summary as bootstrap_summary

MODEL = ex.OUT
STUDY = ROOT / 'Study'
PAIR = STUDY / 'Pairwise'
PROFILES = STUDY / 'Profiles' / 'Deliverables'


def read(path):
    # Use exact round-trip parsing for archived fit vectors on pandas 2/3.
    # pandas 4 uses the new default and removes the precision option.
    if int(pd.__version__.split('.')[0]) >= 4:
        return pd.read_csv(path)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message="The 'float_precision' argument is deprecated.*")
        return pd.read_csv(path, float_precision='round_trip')


def save(df, path):
    df.to_csv(path, index=False)


@lru_cache(None)
def problem(states, trial, n):
    return ex.Problem(states, trial, n)


def simulate(row, n=15):
    if hasattr(row, 'states'):
        s, t = int(row.states), row.trial
    else:
        state, t = row.model.split('-', 1)
        s = int(state)
    p = problem(s, t, n)
    z = np.array([getattr(row, key) for key in p.keys], dtype=float)
    e, x, ok = p.simulate(z)
    if not ok:
        raise ArithmeticError(f'Invalid solution in {s}-{t}')
    ex.validate(e, x, p.sim.births)
    return s, t, z, p.sim.inputs, z if s == 10 else z[:-1], e[:, :2], x[-1]


def objective(row, y):
    sizes = np.array([row.phi_tb, row.phi_hiv])
    return negative_binomial_loss(ex.OBS[:len(y)], y, sizes).sum()


def error(y):
    obs = ex.OBS[:len(y)]
    return 100 * np.sqrt(np.mean(((y - obs) / obs.mean(axis=0))**2))


def checked_update(df, columns, *, atol=2.e-6, rtol=1.e-7):
    for col, values in columns.items():
        np.testing.assert_allclose(df[col].to_numpy(float), values, rtol=rtol, atol=atol,
                                   err_msg=f'Archived values differ for {col}')
        df[col] = values


def fit_series():
    """Recompute annual fitted counts, origin-specific predictions and scores."""
    data = read(MODEL / 'fits.csv')
    fitted, heldout = [], []
    for row in data.itertuples():
        n = int(row.train_end) - 2010
        s, t, z, cfg, v, y, last = simulate(row, n)
        np.testing.assert_allclose(objective(row, y), row.objective, rtol=1.e-8, atol=1.e-6)
        if n == 15:
            base = ex.compare(cfg, v, last)
            vals = dict(states=s, trial=t, **base, fit_pct=error(y), R_T35=ex.rt(s, z))
            for factor, key in [(.99, 'minus1_pct'), (1.01, 'plus1_pct')]:
                vals[key] = 100 * (ex.compare(cfg, v, last, factor)['extra'] / base['extra'] - 1)
            fitted.append(vals)
        else:
            pred = ex.project(cfg, v, last, ex.last(n), years=1, elapsed=n)[0][0, :2]
            err = pred - ex.OBS[n]
            heldout.append(dict(states=s, trial=t, origin=row.train_end, target=row.train_end+1,
                                 pred_tb=pred[0], pred_hiv=pred[1], obs_tb=ex.OBS[n,0],
                                 obs_hiv=ex.OBS[n,1], err_tb=err[0], err_hiv=err[1],
                                 norm2=np.mean((err / ex.OBS[:n].mean(axis=0))**2)))
    pred = pd.DataFrame(heldout)
    saved = read(MODEL / 'predictions.csv')
    pd.testing.assert_frame_equal(saved, pred, check_exact=False, atol=2.e-6, rtol=1.e-7)
    save(pred, MODEL / 'predictions.csv')
    keys = ['states','trial']
    table = read(MODEL / 'summary.csv').set_index(keys)
    vals = pd.DataFrame(fitted).set_index(keys).loc[table.index]
    vals['rolling_pct'] = 100 * np.sqrt(pred.groupby(keys).norm2.mean())
    checked_update(table, {c:vals[c].to_numpy() for c in vals})
    save(table.reset_index()[read(MODEL/'summary.csv').columns], MODEL / 'summary.csv')
    print(f'Integrated {len(fitted)} fitted specifications and {len(pred)} held-out years.', flush=True)
    return table


def replay_profiles(table):
    """Evaluate the NB loss and treatment contrast at saved nuisance estimates."""
    d = read(MODEL / 'profiles.csv')
    values = []
    for row in d.itertuples():
        s, t, z, cfg, v, y, last = simulate(row)
        score = objective(row, y)
        values.append(dict(objective=score, LR=2*(score-table.at[(s,t),'objective']),
                           fit_pct=error(y), R_T35=ex.rt(s,z), **ex.compare(cfg,v,last)))
    checked_update(d, pd.DataFrame(values).to_dict('list'))
    save(d, MODEL / 'profiles.csv')
    support = bounds(d)
    pd.testing.assert_frame_equal(read(MODEL/'support.csv'), support,
                                  check_exact=False, atol=1.e-5, rtol=1.e-7)
    save(support, MODEL / 'support.csv')

    points = read(PROFILES / 'Profile_points.csv')
    scores, ratios = [], []
    for row in points.itertuples():
        s,t,_,_,_,y,_ = simulate(row)
        val = objective(row,y)
        scores.append(val)
        lr = 2*(val - table.at[(s,t),'objective'])
        ratios.append(0. if lr < 1.e-8 else lr)
    checked_update(points, dict(objective=scores,LR=ratios))
    save(points, PROFILES/'Profile_points.csv')
    intervals = read(PROFILES / 'Profile_ranges.csv')
    for i, row in enumerate(intervals.itertuples()):
        if row.status != 'estimated':
            continue
        df = points[(points.model==row.model) & (points.parameter==row.parameter)].sort_values('target')
        x,y = df.target.to_numpy(),df.LR.to_numpy()
        inside = np.flatnonzero(y<=CUT)
        if not len(inside) or np.any(np.diff(inside)!=1):
            raise ValueError('Non-contiguous or empty profile support')
        for key,j,direction in [('lower',inside[0],-1),('upper',inside[-1],1)]:
            k = j + direction
            if k<0 or k>=len(x):
                limit = x[j]
            else:
                limit = x[j] + (x[k]-x[j])*(CUT-y[j])/(y[k]-y[j])
            np.testing.assert_allclose(limit, intervals.at[i,key], atol=1.e-6,rtol=1.e-6)
            intervals.at[i,key] = limit
    save(intervals, PROFILES/'Profile_ranges.csv')
    print(f'Recomputed {len(d)} conditional scores and projections plus {len(points)} profile points.',flush=True)

    # The two free-stock trajectories constitute Figure S3. Their fitted
    # nuisance estimates are available in full. The ancillary 12-stock
    # series stores only a subset of coordinates and is copied unchanged.
    file = PAIR / 'Forecast' / 'reactivation_full_grid.csv'
    rates = read(file)
    for s in (11,12):
        ref = d[(d.states==s) & (d.trial=='free') & (d.parameter=='r0')].sort_values('r0').copy()
        ref['LR'] = ref.LR.clip(lower=0.)
        where = rates[rates.model==f'{s}-free'].sort_values('r0').index
        vals = ref[rates.columns[1:]].to_numpy()
        np.testing.assert_allclose(vals,rates.loc[where,rates.columns[1:]].to_numpy(),atol=2.e-6,rtol=1.e-7)
        rates.loc[where,rates.columns[1:]] = vals
    save(rates,file)
    supported = {m:g.loc[g.LR<=CUT].sort_values('r0').drop(columns='model').to_dict('records')
                 for m,g in rates.groupby('model',sort=False)}
    (file.parent/'reactivation.json').write_text(json.dumps(supported,allow_nan=False,indent=2),encoding='utf8')
    print('Recomputed both unrestricted reactivation curves. Retained the supplementary 12-stock curve.',flush=True)


def resamples():
    """Use refitted bootstrap coefficients to regenerate counts and indices."""
    folder = PAIR / 'Bootstrap'
    samples = read(folder / 'bootstrap_all.csv')
    assert len(samples)==2100 and samples.groupby('replicate')['indices'].nunique().eq(1).all()
    data = []
    for row in samples.itertuples():
        s,t,z,cfg,v,_,last = simulate(row)
        data.append(dict(R_T35=ex.rt(s,z), **ex.compare(cfg,v,last)))
    vals = pd.DataFrame(data)
    checked_update(samples,vals.to_dict('list'))
    save(samples,folder/'bootstrap_all.csv')
    idx = ['states','trial','replicate']
    smaller = read(MODEL / 'bootstrap.csv')
    smaller[vals.columns] = samples.set_index(idx).loc[smaller.set_index(idx).index,vals.columns].to_numpy()
    save(smaller,MODEL/'bootstrap.csv')
    save(bootstrap_summary(smaller), MODEL / 'bootstrap_summary.csv')
    print('Reintegrated 2,100 bootstrap coefficient sets across the seven matched fits.',flush=True)


def main():
    table = fit_series()
    replay_profiles(table)
    resamples()
    reference = table.loc[12,'korea'].to_dict() | dict(states=12,trial='korea')
    article.interim(reference)
    policy = article.years_and_policy(table)
    article.boot_policies(policy[(policy.states==12) & (policy.trial=='korea')])
    # The rank-pair table is a diagnostic of the original optimizer output.
    # Reloaded near-bound estimates can acquire numerical ties. Leave these
    # archival Spearman values untouched unless doing a full re-estimation.
    for script in [STUDY/'Condensed/Forecast/forecast.py',
                   PAIR/'Forecast/series.py', MODEL.parent/'verify.py']:
        runpy.run_path(str(script),run_name='__main__')
    print('Conditional reconstruction complete.',flush=True)


if __name__ == '__main__':
    main()
