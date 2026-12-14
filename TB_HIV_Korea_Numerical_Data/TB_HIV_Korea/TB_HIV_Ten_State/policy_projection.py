"""Korean notification-rate benchmarks and annual disease-free invasion indices."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import brentq

from fit_model import art_schedule, data_and_observations
from model import HIV_POSITIVE, S, U, Inputs, Simulation


ROOT = Path(__file__).resolve().parent
END_YEAR = 2035
END_TB = {2030: 0.80, 2035: 0.90}
SEARCH_CAP = 1.0


def disease_free_coverage(population, births, mortality, enrollment, waning):
    """Track the protected fraction at each year start with TB and HIV absent."""
    stock = np.array([population, 0.0, 1.0])
    protected = np.empty(len(births))
    for i, (recruitment, loss, rate) in enumerate(zip(births, mortality, enrollment)):
        protected[i] = stock[1] / stock[:2].sum()
        matrix = np.array([[-loss-rate, waning, recruitment],
                           [rate, -loss-waning, 0.0],
                           [0.0, 0.0, 0.0]])
        stock = expm(matrix) @ stock
    return protected


class PolicyProjection:
    """Evaluate enrollment scenarios with the selected fit and full history."""

    def __init__(self, summary):
        fit = summary["historical_fit"]
        self.theta = np.asarray(fit["theta"], dtype=float)
        self.method = str(fit["method"])
        self.steps = int(summary["steps_per_year"])
        self.inputs = Inputs(**summary.get("fixed_inputs", {}))
        self.label = f"Baseline {self.method} calibration"
        data, years, self.observed = data_and_observations()
        self.history_end = int(years[-1])
        self.start = self.history_end + 1
        self.years = np.arange(years[0], END_YEAR + 1)
        self.future = self.years >= self.start
        self.n = len(years)
        index = np.minimum(np.arange(len(self.years)), self.n - 1)
        self.births = data["births"][index]
        self.background = data["background_mortality"][index]
        self.art = art_schedule(self.years, self.history_end)
        residents = pd.read_csv(ROOT / "resident_population.csv").set_index("year")
        stock = residents["year_end_registered_population"]
        self.history_population = (stock.loc[years - 1].to_numpy() + stock.loc[years].to_numpy()) / 2
        self.observed_rate = 1e5 * self.observed[:, 0] / self.history_population
        self.observed_rate_2015 = self.observed_rate[np.where(years == 2015)[0][0]]
        self.targets = {year: (1 - reduction) * self.observed_rate_2015 for year, reduction in END_TB.items()}
        model = self.simulator(np.zeros(len(self.years)))
        self.beta_h = model.hiv_pressure(self.theta[2], self.theta[3])[::2 * self.steps][:-1]
        p = self.inputs
        # Only untreated TB spreads at this HIV-free reference. A fraction of
        # treatment completions return to the untreated, infectious state.
        self.r_tb = self.theta[0] / (self.background + p.tb_start * (1 - p.tb_failure_fraction))
        self.r_hiv = self.beta_h / (p.diagnosis + p.hiv_death) * (
            1 + p.diagnosis / (self.art + p.hiv_death) *
            (1 + p.art_relative_pressure * self.art / p.hiv_death)
        )
        reference = model.frozen_reproduction(self.theta)
        np.testing.assert_allclose([self.r_tb[0], self.r_hiv[0]],
                                   [reference["R_T_frozen"], reference["R_H_frozen"]])
        self.cache = {}
        baseline, _ = self.evaluate(0.)
        historical = baseline.loc[~self.future, ["tb_model", "hiv_model"]].to_numpy()
        rmse = np.sqrt(np.mean((historical - self.observed)**2, axis=0))
        np.testing.assert_allclose(rmse, [fit["tb_RMSE"], fit["hiv_RMSE"]], rtol=1e-8, atol=1e-6)

    def simulator(self, enrollment):
        return Simulation(self.births, self.background, self.art,
                          steps=self.steps, inputs=self.inputs, enrollment=enrollment)

    def evaluate(self, rate):
        if rate in self.cache:
            return self.cache[rate]
        enrollment = np.where(self.future, rate, 0.)
        totals, states, valid = self.simulator(enrollment)(self.theta)
        if not valid:
            raise ArithmeticError(f"Projection is invalid at enrollment {rate:.3%} per year.")
        population = states.sum(axis=(1, 2))
        diagnosed = states[:, HIV_POSITIVE, 1:].sum(axis=(1, 2))
        np.testing.assert_allclose(np.diff(population), self.births - totals[:, 4], rtol=0, atol=1e-5)
        np.testing.assert_allclose(np.diff(diagnosed), totals[:, 1] - totals[:, 5], rtol=0, atol=1e-5)
        denominator = (population[:-1] + population[1:]) / 2
        denominator[:self.n] = self.history_population
        annual = pd.DataFrame({
            "year": self.years, "period": np.where(self.future, "Projection", "History"),
            "tb_model": totals[:, 0], "hiv_model": totals[:, 1],
            "joint_tb_treatment_starts": totals[:, 6], "joint_tb_resolutions": totals[:, 7],
            "population_denominator": denominator,
            "tb_notification_proxy_per_100k": 1e5 * totals[:, 0] / denominator,
            "effective_enrollment_rate": enrollment,
            # Trapezoid approximation to enrollment × S, since the core reports
            # use start- and end-of-year stocks rather than an enrollment integral.
            "approximate_annual_protection_entries": enrollment * (states[:-1, S, U] + states[1:, S, U]) / 2,
        })
        annual["tb_observed"] = pd.Series(self.observed[:, 0])
        annual["hiv_observed"] = pd.Series(self.observed[:, 1])
        annual["tb_observed_rate"] = pd.Series(self.observed_rate)
        if 0. in self.cache:
            baseline = self.cache[0.][0]
            np.testing.assert_array_equal(annual.loc[~self.future, ["tb_model", "hiv_model"]],
                                          baseline.loc[~self.future, ["tb_model", "hiv_model"]])
        self.cache[rate] = annual, enrollment
        return annual, enrollment

    def rate_at(self, rate, year):
        annual, _ = self.evaluate(rate)
        return float(annual.loc[annual["year"].eq(year), "tb_notification_proxy_per_100k"].iloc[0])

    def required_rate(self, year):
        target = self.targets[year]
        baseline = self.rate_at(0., year)
        at_cap = self.rate_at(SEARCH_CAP, year)
        if baseline <= target:
            required = 0.
        elif at_cap <= target:
            required = brentq(lambda u: self.rate_at(u, year) - target, 0., SEARCH_CAP, xtol=1e-14)
        else:
            required = np.nan
        return {"year": year, "reduction_fraction": END_TB[year], "target_rate": target,
                "observed_notification_rate_2015": self.observed_rate_2015,
                "baseline_rate": baseline, "required_effective_rate": required,
                "baseline_meets_benchmark": baseline <= target,
                "benchmark_reachable_within_cap": bool(np.isfinite(required)),
                "search_cap": SEARCH_CAP, "rate_at_search_cap": at_cap}

    def references(self, enrollment):
        p = self.inputs
        protected = disease_free_coverage(p.population, self.births, self.background, enrollment,
                                           p.protection_waning)
        return pd.DataFrame({
            "year": self.years, "R_T_frozen": self.r_tb * (1 - p.protection_efficacy * protected),
            "R_T_unprotected": self.r_tb, "R_H_frozen": self.r_hiv,
            "protected_fraction_disease_free": protected, "effective_enrollment_rate": enrollment,
        })
