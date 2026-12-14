"""Ten clinical states for TB and HIV, with prompt or delayed TB care during ART."""

from dataclasses import dataclass

import numpy as np
from numba import njit


U, D, ART = range(3)
S, PT, IH, IT, ITH, AH, TTH, TH, TT, RT = range(10)
STATE_NAMES = ("S", "P_T", "I_H", "I_T", "I_TH", "A_H", "T_TH", "T_H",
               "T_T", "R_T")
HIV_NEGATIVE = (S, PT, IT, TT, RT)
HIV_POSITIVE = (IH, ITH, AH, TTH, TH)
JOINT_TB = (ITH, TTH)
ACTIVE_TB = (IT, TT) + JOINT_TB
REPORT_NAMES = ("tb_onsets", "hiv_diagnoses", "joint_tb_onsets", "advanced_hiv_diagnoses",
                "deaths", "diagnosed_hiv_deaths", "joint_tb_treatment_starts",
                "joint_tb_successful_completions", "tb_onsets_from_T_H",
                "untreated_tb_person_years_on_art")
NAMES = ("beta_T", "initial_untreated_tb_fraction", "hiv_beta_0",
         "hiv_pressure_decay", "undiagnosed_hiv_0")
LOW = np.array([1., .005, .015, 0., 2500.])
HIGH = np.array([32., .35, .7, 1.2, 12000.])


@dataclass(frozen=True)
class Inputs:
    population: float = 50_515_666
    diagnosed_0: float = 6235.
    tb_active_0: float = 73_000.
    joint_active_0: float = 60.
    art_initial_fraction: float = .722
    advanced_initial_fraction: float = 0.
    joint_initial_treated_fraction: float | None = None
    diagnosis: float = 1 / 6.96
    advance: float = 1 / 9.
    hiv_death: float = 1669 / 97438.8
    art_relative_pressure: float = 0.
    relative_tb_risk: float = 12.
    tb_start: float = 365.25 * np.log(2.) / 22.
    tb_end: float = 365.25 / 184.
    joint_tb_start: float = 365.25 * np.log(2.) / 22.
    joint_tb_end: float = 365.25 / 184.
    tb_death_fraction: float = .058
    joint_death_fraction: float = .15
    tb_failure_fraction: float = 4 / 971.
    joint_failure_fraction: float = .04
    protection_efficacy: float = .81
    protection_waning: float = 1 / 5.
    art_tb_risk_reduction: float = .65
    art_tb_delayed: bool = False
    art_tb_start_delay_days: float | None = None
    art_tb_reference_multiplier: float = 1.  # Reference TB hazard before applying the ART reduction.
    recovered_tb_0: float = 1_600_000.  # HIV-negative people in R_T on 1 January 2011.

    def __post_init__(self):
        if not isinstance(self.art_tb_delayed, (bool, np.bool_)):
            raise ValueError("art_tb_delayed must be True (delayed care) or False (immediate care).")
        if self.art_tb_start_delay_days is not None:
            if not self.art_tb_delayed or self.art_tb_start_delay_days <= 0:
                raise ValueError("A positive ART-specific treatment delay requires the delayed care pathway.")
        for name, value in vars(self).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative.")
        fractions = (self.art_initial_fraction, self.advanced_initial_fraction,
                     self.art_relative_pressure, self.protection_efficacy, self.art_tb_risk_reduction,
                     self.tb_death_fraction + self.tb_failure_fraction,
                     self.joint_death_fraction + self.joint_failure_fraction)
        if max(fractions) > 1 or (self.joint_initial_treated_fraction is not None
                                  and self.joint_initial_treated_fraction > 1):
            raise ValueError("Fractions, including paired death and failure shares, must be in [0, 1].")
        if min(self.population, self.tb_start, self.tb_end, self.joint_tb_start,
               self.joint_tb_end, self.hiv_death) <= 0 or self.joint_active_0 > self.tb_active_0:
            raise ValueError("Population and primary rates must be positive, with joint TB included in total TB.")

    def rates(self):
        art_tb_start = (self.joint_tb_start if self.art_tb_start_delay_days is None
                        else 365.25 / self.art_tb_start_delay_days)
        return np.array([self.diagnosis, self.advance, self.hiv_death, self.art_relative_pressure,
                         self.relative_tb_risk, self.tb_start, self.tb_end, self.joint_tb_start,
                         self.joint_tb_end, self.tb_death_fraction,
                         self.joint_death_fraction, self.tb_failure_fraction, self.joint_failure_fraction,
                         self.protection_efficacy, self.protection_waning, self.art_tb_risk_reduction,
                         self.art_tb_delayed, art_tb_start, self.art_tb_reference_multiplier])


def initial_stock(undiagnosed, untreated_fraction, inputs):
    """Partition the inherited population, active-TB stock and HIV care totals."""
    positive = np.array([undiagnosed, inputs.diagnosed_0 * (1 - inputs.art_initial_fraction),
                         inputs.diagnosed_0 * inputs.art_initial_fraction])
    if positive.sum() < inputs.joint_active_0 or not 0 <= untreated_fraction <= 1:
        raise ValueError("Initial HIV and TB values cannot partition the population.")
    on_treatment = inputs.joint_initial_treated_fraction
    if on_treatment is None:
        on_treatment = inputs.joint_tb_start / (inputs.joint_tb_start + inputs.joint_tb_end)
    stock = np.zeros((len(STATE_NAMES), 3))
    stock[TTH, ART] = inputs.joint_active_0 * on_treatment
    available = positive.copy()
    available[ART] -= stock[TTH, ART]
    if available[ART] < 0:
        raise ValueError("The initial joint treatment count exceeds the initial ART population.")
    if available.sum() > 0:
        stock[ITH] = inputs.joint_active_0 * (1 - on_treatment) * available / available.sum()
    for tag in (U, D, ART):
        advanced = inputs.advanced_initial_fraction if tag != ART else 0.
        without_tb = available[tag] - stock[ITH, tag]
        stock[AH, tag] = without_tb * advanced
        stock[TH if tag == ART else IH, tag] = without_tb * (1 - advanced)
    negative_tb = inputs.tb_active_0 - inputs.joint_active_0
    stock[IT, U] = untreated_fraction * negative_tb
    stock[TT, U] = (1 - untreated_fraction) * negative_tb
    stock[RT, U] = inputs.recovered_tb_0
    stock[S, U] = inputs.population - stock.sum()
    if not np.isfinite(stock).all() or stock.min() < 0:
        raise ValueError("Initial stocks must be finite and nonnegative.")
    return stock


def reported_states(stocks):
    """Aggregate the care tags within each of the ten clinical states."""
    return stocks[..., :len(STATE_NAMES), :].sum(axis=-1)


@njit(cache=True)
def move(dx, origin, source_tag, destination, destination_tag, amount):
    dx[origin, source_tag] -= amount
    dx[destination, destination_tag] += amount


@njit(cache=True)
def tb_force(x, beta_t):
    """Keep the parent contact convention for the two remaining infectious states."""
    return beta_t * (x[IT, U] + x[ITH].sum()) / x.sum()


@njit(cache=True)
def hiv_force(x, beta_h, art_relative):
    """HIV acquisition pressure with the same ART weight in every HIV-positive state."""
    untreated_hiv, treated_hiv = 0., 0.
    for state in HIV_POSITIVE:
        untreated_hiv += x[state, U] + x[state, D]
        treated_hiv += x[state, ART]
    return beta_h * (untreated_hiv + art_relative * treated_hiv) / x.sum()


@njit(cache=True)
def flows(x, beta_t, beta_h, births, background, art_rate, rates, enrollment=0.):
    """Living-state derivatives and event flows for annual observation integrals."""
    (diagnosis, advance, hiv_death, art_relative, tb_risk, tb_start, tb_end,
     joint_start, joint_end, tb_death, joint_death, tb_failure,
     joint_failure, protection, waning, art_tb_risk_reduction, art_tb_delayed, art_tb_start,
     art_tb_reference_multiplier) = rates
    dx = np.zeros_like(x)
    dx[S, U] = births
    hiv = hiv_force(x, beta_h, art_relative)
    tb = tb_force(x, beta_t)

    tb_onset = tb * x[S, U]
    protected_onset = (1 - protection) * tb * x[PT, U]
    move(dx, S, U, IT, U, tb_onset)
    move(dx, PT, U, IT, U, protected_onset)
    move(dx, S, U, PT, U, enrollment * x[S, U])
    move(dx, PT, U, S, U, waning * x[PT, U])
    move(dx, IT, U, TT, U, tb_start * x[IT, U])
    move(dx, TT, U, IT, U, tb_failure * tb_end * x[TT, U])
    move(dx, TT, U, RT, U, (1 - tb_death - tb_failure) * tb_end * x[TT, U])
    for source, destination in ((S, IH), (PT, IH), (RT, IH), (IT, ITH)):
        move(dx, source, U, destination, U, hiv * x[source, U])

    # Option B retains ART during infectious, untreated TB. In A, treatment starts at onset.
    art_onset = art_tb_reference_multiplier * (1 - art_tb_risk_reduction) * tb * x[TH, ART]
    move(dx, TH, ART, ITH if art_tb_delayed else TTH, ART, art_onset)
    joint_onsets, starts = art_onset, 0. if art_tb_delayed else art_onset
    diagnoses = joint_start * x[ITH, U]
    for tag in (U, D, ART):
        for source in (IH, AH):
            onset = tb_risk * tb * x[source, tag]
            joint_onsets += onset
            move(dx, source, tag, ITH, tag, onset)

        start = (art_tb_start if tag == ART else joint_start) * x[ITH, tag]
        starts += start
        move(dx, ITH, tag, TTH, ART, start)

    successes = (1 - joint_death - joint_failure) * joint_end * x[TTH, ART]
    move(dx, TTH, ART, TH, ART, successes)
    move(dx, TTH, ART, ITH, ART, joint_failure * joint_end * x[TTH, ART])

    for tag in (U, D):
        move(dx, IH, tag, AH, tag, advance * x[IH, tag])

    advanced_diagnoses = diagnosis * x[AH, U]
    for state in (IH, AH, ITH):
        detected = diagnosis * x[state, U]
        diagnoses += detected
        move(dx, state, U, state, D, detected)
        move(dx, state, D, ITH if state == ITH else TH, ART, art_rate * x[state, D])

    deaths, diagnosed_deaths = 0., 0.
    for state in HIV_NEGATIVE:
        mortality = tb_death * tb_end if state == TT else background
        loss = mortality * x[state, U]
        dx[state, U] -= loss
        deaths += loss
    for state in HIV_POSITIVE:
        mortality = joint_death * joint_end if state == TTH else hiv_death
        for tag in (U, D, ART):
            loss = mortality * x[state, tag]
            dx[state, tag] -= loss
            deaths += loss
            if tag != U:
                diagnosed_deaths += loss
    return dx, np.array([tb_onset + protected_onset + joint_onsets, diagnoses, joint_onsets,
                         advanced_diagnoses, deaths, diagnosed_deaths, starts, successes,
                         art_onset, x[ITH, ART]])


@njit(cache=True)
def integrate(x, beta_t, hiv, births, background, art, rates, enrollment, steps, period_years=1.):
    years = len(births)
    h = period_years / steps
    totals = np.zeros((years, len(REPORT_NAMES)))
    states = np.empty((years + 1, x.shape[0], x.shape[1]))
    states[0] = x
    for i in range(years * steps):
        year, j = i // steps, 2 * i
        b, mu, a, e = births[year], background[year], art[year], enrollment[year]
        k1, f1 = flows(x, beta_t, hiv[j], b, mu, a, rates, e)
        k2, f2 = flows(x + h / 2 * k1, beta_t, hiv[j+1], b, mu, a, rates, e)
        k3, f3 = flows(x + h / 2 * k2, beta_t, hiv[j+1], b, mu, a, rates, e)
        k4, f4 = flows(x + h * k3, beta_t, hiv[j+2], b, mu, a, rates, e)
        x = x + h / 6 * (k1 + 2*k2 + 2*k3 + k4)
        totals[year] += h / 6 * (f1 + 2*f2 + 2*f3 + f4)
        if not np.isfinite(x).all() or x.min() < -1e-7:
            states[year+1:] = np.nan
            return totals, states, False
        if (i + 1) % steps == 0:
            states[year + 1] = x
    return totals, states, True


class Simulation:
    """Advance the ordinary differential equations with a fourth-order Runge–Kutta method."""

    def __init__(self, births, background, art, steps=24, inputs=None, enrollment=None):
        if not isinstance(steps, (int, np.integer)) or steps < 12:
            raise ValueError("Use an integer of at least 12 steps per year.")
        self.steps = steps
        self.births, self.background, self.art = (np.asarray(seq, dtype=float)
                                                  for seq in (births, background, art))
        self.enrollment = (np.zeros_like(self.births) if enrollment is None
                           else np.asarray(enrollment, dtype=float))
        if (self.births.ndim != 1 or not len(self.births)
                or any(a.shape != self.births.shape or np.any(~np.isfinite(a) | (a < 0))
                       for a in (self.births, self.background, self.art, self.enrollment))):
            raise ValueError("Supply equal-length, nonnegative annual inputs starting in 2011.")
        self.inputs = Inputs() if inputs is None else inputs
        self.params = self.inputs.rates()
        self._rk_stage_times = np.arange(2 * steps * len(self.births) + 1) * (1 / (2 * steps))

    def hiv_pressure(self, beta_h, decay):
        """Evaluate the exponentially declining HIV acquisition coefficient at RK4 stage times."""
        return beta_h * np.exp(-decay * self._rk_stage_times)

    def __call__(self, theta):
        beta_t, untreated_fraction, beta_h, decay_h, undiagnosed = theta
        if not np.isfinite(theta).all() or min(beta_t, beta_h, decay_h, undiagnosed) < 0:
            raise ValueError("Transmission, HIV relaxation and initial stock parameters must be finite and nonnegative.")
        x = initial_stock(undiagnosed, untreated_fraction, self.inputs)
        hiv = self.hiv_pressure(beta_h, decay_h)
        return integrate(x, beta_t, hiv, self.births, self.background, self.art,
                         self.params, self.enrollment, self.steps)

    def frozen_reproduction(self, theta):
        """Return fixed-rate 2011 invasion indices in an unprotected susceptible population."""
        beta_t, _, beta_h, _, _ = theta
        p = self.inputs
        # Failed TB-only treatment can return to I_T and generate further infectious time.
        effective_exit = self.background[0] + p.tb_start * (1 - p.tb_failure_fraction)
        r_tb = beta_t / effective_exit
        r_hiv = beta_h / (p.diagnosis + p.hiv_death) * (
            1 + p.diagnosis / (self.art[0] + p.hiv_death)
            * (1 + p.art_relative_pressure * self.art[0] / p.hiv_death))
        return {"reference_year": 2011, "R_T_frozen": float(r_tb), "R_H_frozen": float(r_hiv)}
