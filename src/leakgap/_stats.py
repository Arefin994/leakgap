import numpy as np
from scipy import stats


def corrected_interval(gaps, n_train, n_test):
    """Mean and 95% corrected resampled t-interval (Nadeau and Bengio, 2003)."""
    gaps = np.asarray(gaps, dtype=float)
    repeats = len(gaps)
    mean = float(gaps.mean())
    error = np.sqrt((1 / repeats + n_test / n_train) * gaps.var(ddof=1))
    half = float(stats.t.ppf(0.975, repeats - 1) * error)
    return mean, mean - half, mean + half
