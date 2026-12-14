"""Refit onset-delay alternatives and pair projections from each fit's January 2026 state.

Recent effective contacts that will progress first enter a noninfectious stage with
exponential residence time. Its members remain in the parent HIV and prevention
strata until disease onset. This is a timing sensitivity among eventual progressors;
the model has no independent estimate of population LTBI prevalence or remote
reactivation. The longer mean gives the 1.3-year median among linked secondary
cases in Borgdorff et al. (https://doi.org/10.1093/ije/dyr058).
"""

from dataclasses import replace

import numpy as np
import pandas as pd
from numba import njit

from compare_calibrations import calibrate, observation_weights
from fit_model import ROOT, art_schedule, data_and_observations
from model import (
    AH, ART, D, HIV_POSITIVE, IH, IT, ITH, PT, REPORT_NAMES, S, STATE_NAMES, TH, TTH, U,
    Inputs, Simulation, flows, hiv_force, initial_stock, integrate, move, tb_force,
)


PARENTS = (S, PT, IH, AH, TH)
E_S, E_PT, E_IH, E_AH, E_TH = range(5)
CORE_SIZE = len(STATE_NAMES)
MEANS_IN_YEARS = (0., .25, 1., 1.3 / np.log(2.))
DELAY_DAYS = (0, 10, 22, 32, 54)


@njit(cache=True)
def hazards(tb, rates):
    """Effective contact hazard in each pre-disease parent stratum."""
    return (tb, (1. - rates[13]) * tb, rates[4] * tb, rates[4] * tb,
            rates[18] * (1. - rates[15]) * tb)


def initial_with_pending(theta, inputs, mean_years):
    core = initial_stock(theta[4], theta[1], inputs)
    h = np.array(hazards(tb_force(core, theta[0]), inputs.rates()))
    # Initial pipeline is in exposure/progression balance within each frozen
    # stratum: h (X - E) = E / mean_years. It is a subset of living stock X.
    pending = core[list(PARENTS)] * (h / (h + 1. / mean_years))[:, None]
    return np.vstack((core, pending))


@njit(cache=True)
def delayed_flows(state, beta_t, beta_h, births, background, art_rate, rates, progression):
    core = state[:CORE_SIZE]
    pending = state[CORE_SIZE:]
    # Core counts already include the pre-disease subsets, so demography, HIV
    # acquisition, and treatment transitions on the core use the published RHS.
    dx, events = flows(core, beta_t, beta_h, births, background, art_rate, rates)
    dp = np.zeros_like(pending)
    contacts = hazards(tb_force(core, beta_t), rates)
    art_destination = ITH if rates[16] else TTH
    destinations = (IT, IT, ITH, ITH, art_destination)
    for row, origin in enumerate(PARENTS):
        for tag in (U, D, ART):
            original = contacts[row] * core[origin, tag]
            onsets = progression * pending[row, tag]
            correction = onsets - original
            move(dx, origin, tag, destinations[row], tag, correction)
            dp[row, tag] += contacts[row] * (core[origin, tag] - pending[row, tag]) - onsets
            events[0] += correction
            if row >= E_IH:
                events[2] += correction
            if row == E_TH:
                events[8] += correction
                if not rates[16]:
                    events[6] += correction

    # Carry each pending subset through its parent's ordinary transitions.
    # Both prospective arms use zero added prevention enrollment.
    hiv = hiv_force(core, beta_h, rates[3])
    for row in (E_S, E_PT):
        move(dp, row, U, E_IH, U, hiv * pending[row, U])
        dp[row, U] -= background * pending[row, U]
    move(dp, E_PT, U, E_S, U, rates[14] * pending[E_PT, U])
    for tag in (U, D):
        move(dp, E_IH, tag, E_AH, tag, rates[1] * pending[E_IH, tag])
    for row in (E_IH, E_AH, E_TH):
        move(dp, row, U, row, D, rates[0] * pending[row, U])
        move(dp, row, D, E_TH, ART, art_rate * pending[row, D])
        for tag in (U, D, ART):
            dp[row, tag] -= rates[2] * pending[row, tag]
    return np.vstack((dx, dp)), events


@njit(cache=True)
def integrate_pending(state, beta_t, hiv, births, background, art, rates, steps, progression):
    years = len(births)
    totals = np.zeros((years, len(REPORT_NAMES)))
    states = np.empty((years + 1, state.shape[0], state.shape[1]))
    states[0] = state
    h = 1. / steps
    for index in range(years * steps):
        year, j = index // steps, 2 * index
        b, mu, a = births[year], background[year], art[year]
        k1, q1 = delayed_flows(state, beta_t, hiv[j], b, mu, a, rates, progression)
        k2, q2 = delayed_flows(state + h/2*k1, beta_t, hiv[j+1], b, mu, a, rates, progression)
        k3, q3 = delayed_flows(state + h/2*k2, beta_t, hiv[j+1], b, mu, a, rates, progression)
        k4, q4 = delayed_flows(state + h*k3, beta_t, hiv[j+2], b, mu, a, rates, progression)
        state = state + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        totals[year] += h/6 * (q1 + 2*q2 + 2*q3 + q4)
        if not np.isfinite(state).all() or state.min() < -1e-7:
            return totals, states, False
        for row, parent in enumerate(PARENTS):
            if (state[parent] - state[CORE_SIZE + row]).min() < -1.e-7:
                return totals, states, False
        if (index + 1) % steps == 0:
            states[year+1] = state
    return totals, states, True


class TimingModel(Simulation):
    def __init__(self, births, background, art, *, inputs, mean_years, steps=24):
        super().__init__(births, background, art, inputs=inputs, steps=steps)
        if not np.isfinite(mean_years) or mean_years < 0:
            raise ValueError("Mean time to disease must be finite and nonnegative.")
        self.mean_years = mean_years

    def advance(self, theta, state, elapsed_years=0):
        times = elapsed_years + self._rk_stage_times
        hiv = theta[2] * np.exp(-theta[3] * times)
        args = (state, theta[0], hiv, self.births, self.background, self.art, self.params)
        if self.mean_years:
            return integrate_pending(*args, self.steps, 1. / self.mean_years)
        return integrate(*args, self.enrollment, self.steps)

    def __call__(self, theta):
        if self.mean_years:
            state = initial_with_pending(theta, self.inputs, self.mean_years)
        else:
            state = initial_stock(theta[4], theta[1], self.inputs)
        return self.advance(theta, state)


def validate(annual, states, births):
    living = states[:, :CORE_SIZE].sum(axis=(1, 2))
    np.testing.assert_allclose(np.diff(living), births - annual[:, 4], rtol=0, atol=2e-5)
    positive = states[:, HIV_POSITIVE, D:].sum(axis=(1, 2))
    np.testing.assert_allclose(np.diff(positive), annual[:, 1] - annual[:, 5], rtol=0, atol=2e-7)
    if annual.min() < -1e-7:
        raise ArithmeticError("Negative event flow.")


def run(means=MEANS_IN_YEARS, methods=("NB", "PLE"), steps=24, *, inputs=None, care_delays=DELAY_DAYS):
    data, years, observed = data_and_observations()
    years_future = np.arange(2026, 2036)
    annual_inputs = (data["births"], data["background_mortality"], art_schedule(years, 2025))
    future_inputs = tuple(np.repeat(values[-1], len(years_future)) for values in annual_inputs)
    if inputs is None:
        inputs = Inputs(art_tb_reference_multiplier=Inputs().relative_tb_risk)
    if inputs.art_tb_delayed or not len(care_delays) or care_delays[0] != 0:
        raise ValueError("Paired forecasts require immediate care in the fit and a zero-delay reference first.")
    summaries, predictions = [], []
    for mean in means:
        historical = TimingModel(*annual_inputs, inputs=inputs, mean_years=mean, steps=steps)
        for method in methods:
            scheme = "unit" if method == "NB" else "inverse_sqrt_global"
            fit, theta = calibrate(historical, observed, observation_weights(observed, scheme), method)
            hist, stock, ok = historical(theta)
            if not ok:
                raise ArithmeticError("Invalid historical fit.")
            validate(hist, stock, historical.births)
            errors = hist[:, :2] - observed
            common = {"method": method, "weight": scheme, "mean_progression_years": mean,
                      "ART_hazard_over_lambda": inputs.art_tb_reference_multiplier * (1 - inputs.art_tb_risk_reduction),
                      "steps_per_year": steps}
            for year, counts, (tb, hiv) in zip(years, hist, observed):
                predictions.append({**common, "period": "fit", "year": year, "care_delay_days": 0,
                                    "tb_observed": tb, "hiv_observed": hiv,
                                    **dict(zip(REPORT_NAMES, counts))})
            pending0 = stock[0, CORE_SIZE:].sum()
            stats = {"joint_NRMSE_percent": 100 * np.sqrt(np.mean((errors / observed.mean(axis=0))**2)),
                     "tb_RMSE": np.sqrt(np.mean(errors[:, 0]**2)), "hiv_RMSE": np.sqrt(np.mean(errors[:, 1]**2)),
                     "initial_pending": pending0, **fit}
            for days in care_delays:
                timing = replace(inputs, art_tb_delayed=bool(days), art_tb_start_delay_days=days or None)
                forecast = TimingModel(*future_inputs, inputs=timing, mean_years=mean, steps=steps)
                projected, states, ok = forecast.advance(theta, stock[-1], elapsed_years=len(years))
                if not ok:
                    raise ArithmeticError("Invalid forecast.")
                validate(projected, states, forecast.births)
                if not days:
                    immediate = projected.copy()
                living = states[:, :CORE_SIZE].sum(axis=(1, 2))
                denominators = (living[1:] + living[:-1]) / 2
                rates = projected[:, 0] * 1e5 / denominators
                for year, counts, people, rate in zip(years_future, projected, denominators, rates):
                    predictions.append({**common, "period": "projection", "year": year, "care_delay_days": days,
                                        "projected_midyear_population": people, "tb_proxy_per_100k": rate,
                                        **dict(zip(REPORT_NAMES, counts))})
                excess = (projected - immediate).sum(axis=0)
                totals = projected.sum(axis=0)
                summaries.append({**common, "care_delay_days": days, **stats,
                                  "all_TB_onsets_2026_2035": totals[0], "ART_TB_onsets_2026_2035": totals[8],
                                  **{f"tb_proxy_per_100k_{y}": rates[years_future == y].item() for y in (2030, 2035)},
                                  "extra_ART_untreated_TB_person_years": excess[9], "extra_TB_onsets": excess[0]})
            print(f"Finished {method}, mean progression {mean:.3g} years", flush=True)
    return pd.DataFrame(summaries), pd.DataFrame(predictions)


if __name__ == "__main__":
    results, annual = run()
    out = ROOT / "Results" / "Progression_delay"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "refits.csv", index=False)
    annual.to_csv(out / "annual.csv", index=False)
    print(results.query("care_delay_days == 22")[["method", "mean_progression_years",
          "joint_NRMSE_percent", "extra_ART_untreated_TB_person_years", "extra_TB_onsets"]].to_string(index=False))
