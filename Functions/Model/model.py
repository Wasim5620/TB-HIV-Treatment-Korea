"""Paper 1. Twelve clinical groups with recent and established TB infection.
E_T and L_T retain six HIV care labels. Switch recent_years to zero for
the 11-state limit and disable latency as well for the 10-state comparator.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit


U, D, ART = range(3)
S, PT, IH, IT, ITH, AH, TTH, TH, TT, RT, LT, ET = range(12)
NEG, ADV_U, ADV_D = 3, 4, 5  # extra columns used by L_T and E_T
LATENT_LABELS = ('HIV_U', 'HIV_D', 'ART', 'no_HIV', 'advanced_U', 'advanced_D')
STATE_NAMES = ("S", "P_T", "I_H", "I_T", "I_TH", "A_H", "T_TH", "T_H",
               "T_T", "R_T", "L_T", "E_T")
HIV_NEGATIVE = (S, PT, IT, TT, RT)
HIV_POSITIVE = (IH, ITH, AH, TTH, TH)
JOINT_TB = (ITH, TTH)
ACTIVE_TB = (IT, TT) + JOINT_TB
REPORT_NAMES = ("tb_onsets", "hiv_diagnoses", "joint_tb_onsets", "advanced_hiv_diagnoses",
                "deaths", "diagnosed_hiv_deaths", "joint_tb_treatment_starts",
                "joint_tb_successful_completions", "tb_onsets_on_art",
                "untreated_tb_person_years_on_art", "rapid_onsets", "reactivations",
                "latent_entries", "latent_deaths", "hiv_acquisitions",
                "recent_entries", "recent_deaths", "hiv_deaths")
NAMES = ("beta_T", "initial_untreated_tb_fraction", "hiv_beta_0",
         "hiv_pressure_decay", "undiagnosed_hiv_0")
LOW = np.array([1., .005, .015, 0., 2500.])
HIGH = np.array([32., .35, .7, 1.2, 12000.])


@dataclass(frozen=True)
class Inputs:
    # Fixed scenarios. These are not independent estimates from Korean notifications.
    latency: bool = True
    recent_years: float = 1.0  # exponential mean conditional on no competing losses
    recent_initial_scale: float = 1.0  # multiplier on entry/exit approximation
    recent_initial_share: float | None = None  # alternative fraction of the initial E+L stock
    tb_trend: bool = False  # optional sixth mean parameter for both structures
    reactivation_trend: bool = False  # diagnostic only, aggregate calendar effect
    hazard_mapping: bool = False
    rapid_off_ratio: float | None = None
    rapid_art_ratio: float | None = None
    existing_wait_days: float | None = None  # override rate on the immediate arm for matched contrasts
    initial_latent_fraction: float = .30
    rapid_fraction: float = .05
    reactivation: float = .0004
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
    art_tb_reference_multiplier: float = 12.  # Reference TB hazard before applying the ART reduction.
    recovered_tb_0: float = 1_600_000.  # HIV-negative people in R_T on 1 January 2011.

    def __post_init__(self):
        if not all(isinstance(v, (bool, np.bool_)) for v in (self.latency, self.tb_trend, self.reactivation_trend, self.hazard_mapping)):
            raise ValueError("Scenario switches must be booleans.")
        if self.recent_years and not self.latency:
            raise ValueError("The recent stage requires latent TB.")
        if self.recent_initial_share is not None and self.recent_initial_share>1.:
            raise ValueError("The recent fraction of infected residents cannot exceed 1.")
        if self.reactivation_trend and not self.latency:
            raise ValueError("The reactivation trend diagnostic requires an active latent compartment.")
        if self.existing_wait_days is not None and (self.existing_wait_days <= 0 or self.art_tb_delayed):
            raise ValueError("An override for ongoing episodes is valid only for immediate care.")
        if self.latency and (max(self.rapid_probabilities()) > 1 or min(self.rapid_probabilities()) < 0):
            raise ValueError("Rapid progression probability exceeds valid bounds.")
        if not isinstance(self.art_tb_delayed, (bool, np.bool_)):
            raise ValueError("art_tb_delayed must be True (delayed care) or False (immediate care).")
        if self.art_tb_start_delay_days is not None:
            if not self.art_tb_delayed or self.art_tb_start_delay_days <= 0:
                raise ValueError("A positive ART-specific treatment delay requires the delayed care pathway.")
        for name, value in vars(self).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative.")
        fractions = (self.initial_latent_fraction, self.rapid_fraction, self.art_initial_fraction, self.advanced_initial_fraction,
                     self.art_relative_pressure, self.protection_efficacy, self.art_tb_risk_reduction,
                     self.tb_death_fraction + self.tb_failure_fraction,
                     self.joint_death_fraction + self.joint_failure_fraction)
        if max(fractions) > 1 or (self.joint_initial_treated_fraction is not None
                                  and self.joint_initial_treated_fraction > 1):
            raise ValueError("Fractions, including paired death and failure shares, must be in [0, 1].")
        if min(self.population, self.tb_start, self.tb_end, self.joint_tb_start,
               self.joint_tb_end, self.hiv_death) <= 0 or self.joint_active_0 > self.tb_active_0:
            raise ValueError("Population and primary rates must be positive, with joint TB included in total TB.")

    def rapid_probabilities(self):
        """Alternative probability mappings. Neither identifies clinical effects."""
        off = self.relative_tb_risk if self.rapid_off_ratio is None else self.rapid_off_ratio
        on = (self.art_tb_reference_multiplier * (1 - self.art_tb_risk_reduction)
              if self.rapid_art_ratio is None else self.rapid_art_ratio)
        p = self.rapid_fraction
        if not 0. <= p <= 1.:
            raise ValueError("Invalid rapid fraction")
        if self.hazard_mapping:
            return (p, 1. - (1. - p)**off, 1. - (1. - p)**on)
        return p, p*off, p*on

    def rates(self):
        art_tb_start = (self.joint_tb_start if self.art_tb_start_delay_days is None
                        else 365.25 / self.art_tb_start_delay_days)
        if self.existing_wait_days is not None:
            art_tb_start = 365.25 / self.existing_wait_days
        return np.array([self.diagnosis, self.advance, self.hiv_death, self.art_relative_pressure,
                         self.relative_tb_risk, self.tb_start, self.tb_end, self.joint_tb_start,
                         self.joint_tb_end, self.tb_death_fraction,
                         self.joint_death_fraction, self.tb_failure_fraction, self.joint_failure_fraction,
                         self.protection_efficacy, self.protection_waning, self.art_tb_risk_reduction,
                         self.art_tb_delayed, art_tb_start, self.art_tb_reference_multiplier,
                         self.latency, *self.rapid_probabilities(),
                         (1./self.recent_years if self.recent_years else 0.), self.reactivation])


class InvalidRecentStock(ValueError):
    """An infeasible trial point during fitting."""


def initial_stock(undiagnosed, untreated_fraction, inputs, beta_T=None, background=None):
    """Partition the inherited population, active-TB stock and HIV care totals."""
    positive = np.array([undiagnosed, inputs.diagnosed_0 * (1 - inputs.art_initial_fraction),
                         inputs.diagnosed_0 * inputs.art_initial_fraction])
    if positive.sum() < inputs.joint_active_0 or not 0 <= untreated_fraction <= 1:
        raise ValueError("Initial HIV and TB values cannot partition the population.")
    on_treatment = inputs.joint_initial_treated_fraction
    if on_treatment is None:
        on_treatment = inputs.joint_tb_start / (inputs.joint_tb_start + inputs.joint_tb_end)
    stock = np.zeros((len(STATE_NAMES), 6))
    stock[TTH, ART] = inputs.joint_active_0 * on_treatment
    available = positive.copy()
    available[ART] -= stock[TTH, ART]
    if available[ART] < 0:
        raise ValueError("The initial joint treatment count exceeds the initial ART population.")
    if available.sum() > 0:
        stock[ITH, :3] = inputs.joint_active_0 * (1 - on_treatment) * available / available.sum()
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
    if inputs.latency:
        # Split eligible stocks, never add LTBI on top of the existing census.
        for row, tag, label in ((S, U, NEG), (IH, U, U), (IH, D, D),
                                (AH, U, ADV_U), (AH, D, ADV_D), (TH, ART, ART)):
            amount = inputs.initial_latent_fraction * stock[row, tag]
            stock[row, tag] -= amount
            stock[LT, label] += amount
    if inputs.recent_years:
        # Split the original infected stock within HIV strata. Approximate prior
        # incidence from the initial force, with no new persons added. This is
        # a starting assumption, not the endemic equilibrium of the full system.
        if inputs.recent_initial_share is not None:
            recent=stock[LT]*inputs.recent_initial_share
        else:
            if beta_T is None or background is None:
                raise ValueError("Initial contact coefficient and mortality required.")
            force=beta_T*(stock[IT,U]+stock[ITH].sum())/inputs.population
            risk_pool=np.array([stock[IH,U],stock[IH,D],stock[TH,ART],stock[S,U],stock[AH,U],stock[AH,D]])
            mu=np.full(6,inputs.hiv_death)
            mu[NEG]=background
            recent=inputs.recent_initial_scale*force*risk_pool/(1./inputs.recent_years+mu)
        if np.any(recent>stock[LT]):
            raise InvalidRecentStock("Requested recent stock exceeds E+L in at least one stratum.")
        stock[LT]-=recent
        stock[ET]=recent
    if not np.isfinite(stock).all() or stock.min() < 0:
        raise ValueError("Initial stocks must be finite and nonnegative.")
    return stock


def reported_states(stocks):
    """Aggregate the care tags within each of the twelve clinical states."""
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
    for phase in (LT,ET):
        untreated_hiv += x[phase, U] + x[phase, D] + x[phase, ADV_U] + x[phase, ADV_D]
        treated_hiv += x[phase, ART]
    return beta_h * (untreated_hiv + art_relative * treated_hiv) / x.sum()


@njit(cache=True)
def flows(x, beta_t, beta_h, births, background, art_rate, rates, enrollment=0.):
    """Living-state derivatives and event flows for annual observation integrals."""
    (diagnosis, advance, hiv_death, art_relative, tb_risk, tb_start, tb_end,
     joint_start, joint_end, tb_death, joint_death, tb_failure,
     joint_failure, protection, waning, art_tb_risk_reduction, art_tb_delayed, art_tb_start,
     art_tb_reference_multiplier, use_latent, rapid, rapid_off, rapid_art, omega, react) = rates
    dx = np.zeros_like(x)
    dx[S, U] = births
    hiv = hiv_force(x, beta_h, art_relative)
    tb = tb_force(x, beta_t)

    # Rapid disease and delayed reactivation are mutually exclusive onset routes.
    # HIV/ART multipliers affect disease risk, not acquisition of infection.
    on_art_risk = art_tb_reference_multiplier * (1 - art_tb_risk_reduction)
    total_onsets, joint_onsets, art_onset = 0., 0., 0.
    latent_entries, reactivated, recent_entries = 0., 0., 0.
    for source, tag, label in ((S, U, NEG), (PT, U, NEG), (IH, U, U), (IH, D, D),
                                (AH, U, ADV_U), (AH, D, ADV_D), (TH, ART, ART)):
        risk = 1. if label == NEG else (on_art_risk if label == ART else tb_risk)
        exposure = tb * x[source, tag] * ((1 - protection) if source == PT else 1.)
        if use_latent:
            probability = rapid if label == NEG else (rapid_art if label == ART else rapid_off)
            if omega > 0.:
                move(dx, source, tag, ET, label, exposure)
                recent_entries += exposure
                # S and P_T both feed the negative stratum. Process exits once.
                if source == PT:
                    continue
                exit_recent = omega * x[ET, label]
                fast = probability * exit_recent
                pending = exit_recent - fast
            else:
                fast = probability * exposure
                pending = exposure - fast
            # Each L_T label reactivates only once.
            slow = 0. if source == PT else react * risk * x[LT, label]
        else:
            # Exact regression control for the original ten-state model.
            fast, pending, slow = risk * exposure, 0., 0.
        dest = IT if label == NEG else (TTH if label == ART and not art_tb_delayed else ITH)
        if omega > 0.:
            move(dx, ET, label, LT, label, pending)
            move(dx, ET, label, dest, tag, fast)
        else:
            move(dx, source, tag, LT, label, pending)
            move(dx, source, tag, dest, tag, fast)
        move(dx, LT, label, dest, tag, slow)
        latent_entries += pending
        reactivated += slow
        total_onsets += fast + slow
        if label != NEG:
            joint_onsets += fast + slow
        if label == ART:
            art_onset += fast + slow

    move(dx, S, U, PT, U, enrollment * x[S, U])
    move(dx, PT, U, S, U, waning * x[PT, U])
    move(dx, IT, U, TT, U, tb_start * x[IT, U])
    move(dx, TT, U, IT, U, tb_failure * tb_end * x[TT, U])
    move(dx, TT, U, RT, U, (1 - tb_death - tb_failure) * tb_end * x[TT, U])
    for source, destination in ((S, IH), (PT, IH), (RT, IH), (IT, ITH)):
        move(dx, source, U, destination, U, hiv * x[source, U])

    # Acquisition of HIV, progression, diagnosis and ART preserve infection stage.
    diagnoses = joint_start * x[ITH, U]
    for phase in (LT,ET):
        move(dx, phase, NEG, phase, U, hiv * x[phase, NEG])
        for early, late in ((U, ADV_U), (D, ADV_D)):
            move(dx, phase, early, phase, late, advance * x[phase, early])
        for unknown, known in ((U, D), (ADV_U, ADV_D)):
            detected = diagnosis * x[phase, unknown]
            diagnoses += detected
            move(dx, phase, unknown, phase, known, detected)
            move(dx, phase, known, phase, ART, art_rate * x[phase, known])

    starts = 0. if art_tb_delayed else art_onset
    for tag in (U, D, ART):
        start = (art_tb_start if tag == ART else joint_start) * x[ITH, tag]
        starts += start
        move(dx, ITH, tag, TTH, ART, start)

    successes = (1 - joint_death - joint_failure) * joint_end * x[TTH, ART]
    move(dx, TTH, ART, TH, ART, successes)
    move(dx, TTH, ART, ITH, ART, joint_failure * joint_end * x[TTH, ART])

    for tag in (U, D):
        move(dx, IH, tag, AH, tag, advance * x[IH, tag])

    advanced_diagnoses = diagnosis * (x[AH, U] + x[LT, ADV_U] + x[ET, ADV_U])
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
    hiv_deaths = 0.
    for state in HIV_POSITIVE:
        mortality = joint_death * joint_end if state == TTH else hiv_death
        for tag in (U,D,ART):
            hiv_deaths += mortality*x[state,tag]
    latent_deaths, recent_deaths = 0., 0.
    for label in (NEG, U, D, ART, ADV_U, ADV_D):
        loss = (background if label == NEG else hiv_death) * x[LT, label]
        dx[LT, label] -= loss
        deaths += loss
        latent_deaths += loss
        if label == D or label == ART or label == ADV_D:
            diagnosed_deaths += loss
        if label != NEG:
            hiv_deaths += loss
        loss = (background if label == NEG else hiv_death) * x[ET, label]
        dx[ET, label] -= loss
        deaths += loss
        recent_deaths += loss
        if label != NEG:
            hiv_deaths += loss
        if label == D or label == ART or label == ADV_D:
            diagnosed_deaths += loss
    acquired = hiv * (x[S, U] + x[PT, U] + x[RT, U] + x[IT, U] + x[LT, NEG] + x[ET, NEG])
    return dx, np.array([total_onsets, diagnoses, joint_onsets,
                         advanced_diagnoses, deaths, diagnosed_deaths, starts, successes,
                         art_onset, x[ITH, ART], total_onsets - reactivated, reactivated,
                         latent_entries, latent_deaths, acquired, recent_entries, recent_deaths, hiv_deaths])


@njit(cache=True)
def integrate(x, tb, hiv, births, background, art, rates, enrollment, steps, reactivation, period_years=1.):
    # Work with a private copy so restarts and other arms preserve their inputs.
    stage_rates = rates.copy()
    years = len(births)
    h = period_years / steps
    totals = np.zeros((years, len(REPORT_NAMES)))
    states = np.empty((years + 1, x.shape[0], x.shape[1]))
    states[0] = x
    for i in range(years * steps):
        year, j = i // steps, 2 * i
        b, mu, a, e = births[year], background[year], art[year], enrollment[year]
        stage_rates[-1] = reactivation[j]
        k1, f1 = flows(x, tb[j], hiv[j], b, mu, a, stage_rates, e)
        stage_rates[-1] = reactivation[j+1]
        k2, f2 = flows(x + h / 2 * k1, tb[j+1], hiv[j+1], b, mu, a, stage_rates, e)
        stage_rates[-1] = reactivation[j+1]
        k3, f3 = flows(x + h / 2 * k2, tb[j+1], hiv[j+1], b, mu, a, stage_rates, e)
        stage_rates[-1] = reactivation[j+2]
        k4, f4 = flows(x + h * k3, tb[j+2], hiv[j+2], b, mu, a, stage_rates, e)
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
                           else np.broadcast_to(np.asarray(enrollment, dtype=float), self.births.shape).copy())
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

    def __call__(self, theta, start=None, elapsed=0):
        if np.shape(theta) != (5 + int(self.inputs.tb_trend) + int(self.inputs.reactivation_trend),):
            raise ValueError("Incorrect number of coefficients for the selected trends.")
        beta_t, untreated_fraction, beta_h, decay_h, undiagnosed = theta[:5]
        times = elapsed + self._rk_stage_times
        tb = beta_t * np.exp(-theta[5] * times) if self.inputs.tb_trend else np.full_like(times, beta_t)
        if not np.isfinite(theta).all() or min(theta) < 0:
            raise ValueError("Transmission, HIV relaxation and initial stock parameters must be finite and nonnegative.")
        x = initial_stock(undiagnosed, untreated_fraction, self.inputs, beta_t, self.background[0]) if start is None else start
        if x.shape != (12, 6) or not np.isfinite(x).all() or x.min() < -1e-7 or x.sum() <= 0:
            raise ValueError("Invalid initial population.")
        if not self.inputs.recent_years and x[ET].sum() != 0:
            raise ValueError("Cannot disable a populated recent stage.")
        if not self.inputs.latency and x[LT].sum() != 0:
            raise ValueError("Cannot disable latency with a nonempty L_T.")
        hiv = beta_h * np.exp(-decay_h * (elapsed + self._rk_stage_times))
        r = self.inputs.reactivation
        time_r = (r * np.exp(-theta[-1] * times) if self.inputs.reactivation_trend
                  else np.full_like(times, r))
        return integrate(x, tb, hiv, self.births, self.background, self.art,
                         self.params, self.enrollment, self.steps, time_r)


def validate(events, x, births):
    """Annual balances for all residents, diagnosed HIV and latent TB."""
    if not np.isfinite(x).all() or not np.isfinite(events).all() or min(x.min(), events.min()) < -1e-7:
        raise ArithmeticError("Invalid stock or event count.")
    diagnosed = x[:, HIV_POSITIVE, D:ART+1].sum(axis=(1, 2)) + x[:, LT, (D, ART, ADV_D)].sum(axis=1)
    diagnosed += x[:, ET, (D, ART, ADV_D)].sum(axis=1)
    recent = x[:, ET].sum(axis=1)
    latent = x[:, LT].sum(axis=1)
    hiv = x[:, HIV_POSITIVE].sum(axis=(1, 2)) + latent - x[:, LT, NEG] + recent - x[:, ET, NEG]
    for stock, net in ((x.sum(axis=(1, 2)), births - events[:, 4]),
                       (diagnosed, events[:, 1] - events[:, 5]),
                       (hiv, events[:,14] - events[:,17]),
                       (recent, events[:,15]-events[:,16]-(events[:,10]+events[:,12] if recent.any() or events[:,15].any() else 0.)),
                       (latent, events[:, 12] - events[:, 11] - events[:, 13])):
        np.testing.assert_allclose(np.diff(stock), net, atol=3e-5, rtol=1e-11)
    np.testing.assert_allclose(events[:, 0], events[:, 10] + events[:, 11], atol=1.e-7)
    if np.any(hiv + 1e-7 < diagnosed):
        raise ArithmeticError("Diagnosed HIV exceeds all HIV.")
