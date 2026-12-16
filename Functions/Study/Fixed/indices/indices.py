"""Annual disease-free reproduction indices under fixed January rates.

From the project root run python -B Study/Fixed/indices/indices.py
Outputs are written alongside this file. Source fits and the earlier analyses stay intact.
"""
from dataclasses import replace
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(NUMBA_DISABLE_JIT="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "Model"
R0 = ROOT / "IndexChecks"
sys.path[:0] = [str(STUDY), str(R0)]  # The imported flow and care schedule use the new study.
import numpy as np
import pandas as pd
import check_r0 as ref
import model
from calibration import data_and_observations, art_schedule

YEARS = np.arange(2011, 2036)
T = YEARS - 2011
DATA, OBS_YEARS, _ = data_and_observations()
MU = DATA["background_mortality"][np.minimum(T, len(OBS_YEARS)-1)]
ART = art_schedule(YEARS, 2025)


def indices(row, verify=False):
    cfg = model.Inputs(latency=row.states > 10, recent_years=float(row.states == 12),
                       hazard_mapping=row.states > 10, reactivation_trend=row.states > 10)
    bh = row.hiv_beta_0 * np.exp(-row.hiv_pressure_decay * T)
    rt = row.r0 * np.exp(-row.reactivation_decay * T) if cfg.latency else np.zeros(len(T))
    tb, hiv, *_ = ref.theory(cfg, row.beta_T, bh, rt, MU, ART)
    np.testing.assert_allclose(tb[-1], row.R_T35, rtol=1e-10, atol=1e-12)
    if verify:
        for j in range(len(T)):
            values = ref.ngm(replace(cfg, reactivation=rt[j]), row.beta_T, bh[j], MU[j], ART[j])
            np.testing.assert_allclose(values, [tb[j], hiv[j], max(tb[j], hiv[j])], atol=1e-10, rtol=1e-10)
    return pd.DataFrame(dict(states=row.states, trial=row.trial, year=YEARS, R0_H=hiv, R0_T=tb))


def main():
    assert Path(model.__file__).resolve() == STUDY / "model.py"
    source = STUDY / "Results"
    fits = pd.read_csv(source / "summary.csv", float_precision="round_trip")
    annual = pd.concat([indices(row, True) for row in fits.itertuples()], ignore_index=True)
    assert len(annual) == 975 and not annual.duplicated(["states", "trial", "year"]).any()
    annual.to_csv(HERE / "annual.csv", index=False)
    print(annual[annual.trial.isin(["free", "stock", "korea", "stock_korea"]) &
                 annual.year.isin([2011, 2025, 2035])].round(6).to_string(index=False), flush=True)
    samples = pd.read_csv(source / "bootstrap.csv", float_precision="round_trip")
    boot = pd.concat([indices(row) for row in samples.itertuples()], ignore_index=True)
    groups = boot.groupby(["states", "trial", "year"])[["R0_H", "R0_T"]]
    assert len(samples) == 1800 and (groups.size() == 300).all()
    q = groups.quantile([.025, .5, .975]).rename_axis(index=["states", "trial", "year", "quantile"])
    q.to_csv(HERE / "conditional_bootstrap.csv")
    print("Verified all 975 paired indices against the next-generation matrix and 1,839 saved TB indices for 2035.")


if __name__ == "__main__":
    main()
