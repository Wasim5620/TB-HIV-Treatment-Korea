"""Fixed clinical timing and initial treated-TB history for the ten-state model."""

from dataclasses import replace
from math import log

from model import Inputs


START_MEDIAN_DAYS = 22.
START_RATE = 365.25 * log(2.) / START_MEDIAN_DAYS
RECOVERED_TB = 1_600_000
STUDY_INPUTS = Inputs(tb_start=START_RATE, joint_tb_start=START_RATE,
                        recovered_tb_0=RECOVERED_TB)


def study_inputs_for_scenario(multiplier=1., *, recovered_tb=RECOVERED_TB, delayed=False):
    """Configure a hazard reference and choose the immediate or 22-day policy."""
    return replace(STUDY_INPUTS, recovered_tb_0=recovered_tb,
                   art_tb_reference_multiplier=multiplier, art_tb_delayed=delayed,
                   art_tb_start_delay_days=22. if delayed else None)
