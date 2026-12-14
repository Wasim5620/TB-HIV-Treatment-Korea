"""Weight selection using the initial training period."""
import numpy as np
import pandas as pd

from compare_calibrations import METHODS, SCHEMES


FIRST_END = 2019
SELECTED = "initial_training_selection"
UNIT = "unit_weight_sensitivity"


def choose_weights(first):
    expected = pd.MultiIndex.from_product([METHODS, SCHEMES], names=["method", "weight"])
    if not first.index.is_unique or len(first) != len(expected) or len(expected.difference(first.index)):
        raise ValueError("Each method needs all five training-only weight comparisons.")
    if not first.converged.all() or not np.isfinite(first.historical_joint_NRMSE).all():
        raise ValueError("The initial training fits must be converged and finite.")
    return {method: first.loc[method, "historical_joint_NRMSE"].idxmin() for method in METHODS}
