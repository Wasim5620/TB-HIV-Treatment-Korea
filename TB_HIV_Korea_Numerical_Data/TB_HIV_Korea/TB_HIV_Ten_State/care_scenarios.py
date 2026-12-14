"""Advance a fitted end-of-year stock under a specified treatment and enrollment policy."""
import numpy as np
import pandas as pd

from model import REPORT_NAMES, integrate


def _project(policy, start_state, theta, inputs, enrollment, steps=None):
    """Advance from January after calibration, preserving the HIV coefficient's time origin."""
    future = policy.future
    n_steps = policy.steps if steps is None else steps
    years = policy.years[future]
    elapsed = policy.n + np.arange(2 * n_steps * len(years) + 1) / (2 * n_steps)
    hiv = theta[2] * np.exp(-theta[3] * elapsed)
    totals, stocks, valid = integrate(
        start_state.copy(), theta[0], hiv, policy.births[future], policy.background[future],
        policy.art[future], inputs.rates(), np.full(len(years), enrollment), n_steps,
    )
    if not valid:
        raise ArithmeticError("Invalid care-pathway projection.")
    people = stocks.sum(axis=(1, 2))
    report = pd.DataFrame(totals, columns=REPORT_NAMES)
    np.testing.assert_allclose(np.diff(people), policy.births[future] - report["deaths"], atol=1e-5, rtol=0.)
    report.insert(0, "year", years)
    report["notification_proxy_per_100k"] = 1e5 * report.tb_onsets / ((people[:-1] + people[1:]) / 2)
    return report
