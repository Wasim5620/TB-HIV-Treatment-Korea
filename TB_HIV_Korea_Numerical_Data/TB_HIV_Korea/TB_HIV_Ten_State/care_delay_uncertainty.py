"""Paired three-year residual block bootstrap for treatment delays during ART."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np

from care_scenarios import _project
from model import Inputs, NAMES, Simulation
from policy_projection import PolicyProjection
from policy_uncertainty import refit


ROOT = Path(__file__).resolve().parent
REFERENCES = ("HIV-positive off ART", "HIV-negative")
DELAYS = (0, 10, 22, 32, 54)
BLOCK = 3
OUTCOMES = ("extra_tb_onsets", "extra_untreated_art_tb_person_years")


def setup(reference):
    """Load the historical fit and fixed inputs from the matching bootstrap design."""
    ref = "within-HIV" if reference == REFERENCES[0] else "HIV-negative"
    design_file = ROOT.parent / "analysis" / "korea" / "uncertainty" / f"{ref}_1600000" / "bootstrap" / "design.json"
    design = json.loads(design_file.read_text(encoding="utf-8"))
    fit = design["historical_fit"]
    return fitted_context(Inputs(**design["fixed_inputs"]), fit,
                          [fit["phi_tb"], fit["phi_hiv"]], design["steps_per_year"])


def fitted_context(inputs, fit, sizes, steps):
    """Build the paired residual sampler from the same inputs used to fit the data."""
    theta = np.asarray(fit["theta"], dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    policy = PolicyProjection({"historical_fit": fit, "fixed_inputs": asdict(inputs),
                               "steps_per_year": steps})
    n = policy.n
    history = Simulation(policy.births[:n], policy.background[:n], policy.art[:n],
                         steps=policy.steps, inputs=inputs)
    means = history(theta)[0][:, :2]
    sd = np.sqrt(means + means**2/sizes)
    residual = (policy.observed-means)/sd
    residual -= residual.mean(axis=0)
    return policy, history, theta, sizes, means, sd, residual


def projections(policy, history, theta, delays=DELAYS):
    _, stocks, valid = history(theta)
    if not valid:
        raise ArithmeticError("Invalid immediate-care historical fit.")
    start = stocks[-1]
    immediate = _project(policy, start, theta, policy.inputs, 0.)
    rows = []
    for delay in delays:
        inputs = (replace(policy.inputs, art_tb_delayed=True, art_tb_start_delay_days=delay)
                  if delay else policy.inputs)
        scenario = _project(policy, start, theta, inputs, 0.) if delay else immediate
        row = {
            "delay_days": delay,
            "extra_tb_onsets": (scenario.tb_onsets - immediate.tb_onsets).sum(),
            "extra_untreated_art_tb_person_years": (
                scenario.untreated_tb_person_years_on_art - immediate.untreated_tb_person_years_on_art).sum(),
            "tb_onsets_2026_2035": scenario.tb_onsets.sum(),
            "notification_rate_2035": scenario.notification_proxy_per_100k.iloc[-1],
        }
        rows.append(row)
    return rows


def init_worker_from_fit(inputs, fit, sizes, steps):
    global context
    context = fitted_context(inputs, fit, sizes, steps)


def one_sample(task, *, delays=DELAYS):
    replicate, seed, previous = task
    policy, history, theta, sizes, mu, sd, residual = context
    if previous is None:
        rng = np.random.default_rng(seed)
        starts = rng.integers(len(mu), size=int(np.ceil(len(mu)/BLOCK)))
        indices = ((starts[:, None] + np.arange(BLOCK)) % len(mu)).ravel()[:len(mu)]
        sample = np.rint(mu + sd*residual[indices])
        if np.any(sample < 0):
            raise ArithmeticError(f"Negative bootstrap counts in replicate {replicate}")
        estimate, dispersion, nll = refit(sample, history, theta, sizes)
    else:
        estimate, dispersion, nll = previous[:len(NAMES)], previous[-3:-1], previous[-1]
    metadata = {"replicate": replicate, **dict(zip(NAMES, estimate)), "size_tb": dispersion[0],
                "size_hiv": dispersion[1], "nll": nll}
    return [{**row, **metadata} for row in projections(policy, history, estimate, delays)]
