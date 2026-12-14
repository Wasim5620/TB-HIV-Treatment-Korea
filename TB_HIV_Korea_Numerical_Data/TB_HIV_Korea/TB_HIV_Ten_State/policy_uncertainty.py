"""Profile disease-specific dispersion and fit each paired residual-bootstrap sample."""
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import gammaln, xlogy

from fit_model import SIZE_HI, SIZE_LO
from model import HIGH, LOW


def profile_size(counts, means):
    def nll(log_size):
        size = np.exp(log_size)
        return np.sum(gammaln(size) - gammaln(counts + size)
                      + size * np.log1p(means / size) + counts * np.log1p(size / means))

    result = minimize_scalar(nll, bounds=(SIZE_LO, SIZE_HI), method="bounded",
                             options={"xatol": 1e-6})
    if not result.success:
        raise ArithmeticError("Could not profile NB size.")
    candidates = [SIZE_LO, result.x, SIZE_HI]
    best = min(candidates, key=nll)
    return np.exp(best), nll(best)


def refit(observed, history, theta, sizes):
    """Alternate bounded mean and dispersion updates for the NB likelihood."""
    counts = np.asarray(observed, dtype=float)
    nll_previous = np.inf
    base = np.asarray(theta, dtype=float)
    for _ in range(20):
        def residual(candidate):
            totals, _, valid = history(candidate)
            if not valid or np.any(totals[:, :2] <= 0):
                return np.full(counts.size, 1e10)
            means = totals[:, :2]
            dev = 2 * (xlogy(counts, counts / means)
                       - (counts + sizes) * np.log1p((counts - means) / (means + sizes)))
            return (np.sign(counts - means) * np.sqrt(np.maximum(0, dev))).ravel()

        fit = least_squares(residual, base, bounds=(LOW, HIGH), x_scale="jac",
                            ftol=1e-10, xtol=1e-10, gtol=1e-7, max_nfev=150,
                            diff_step=2e-6)
        if not fit.success:
            raise ArithmeticError(fit.message)
        base = fit.x
        totals, _, valid = history(base)
        if not valid:
            raise ArithmeticError("Invalid fitted state")
        profiled = [profile_size(y, mu) for y, mu in zip(counts.T, totals[:, :2].T)]
        sizes = np.array([size for size, _ in profiled])
        nll = np.sum([value for _, value in profiled]) + np.sum(gammaln(counts + 1))
        if abs(nll_previous - nll) < 1e-6:
            return base, sizes, nll
        nll_previous = nll
    raise ArithmeticError("NB profile likelihood failed to stabilize")
