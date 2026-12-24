import numpy as np
import pytest

from leakgap._stats import corrected_interval


def test_interval_matches_hand_calculation():
    # mean 0.2, S^2 0.01, J 3, n_test/n_train 0.25, t(0.975, 2) 4.302653
    mean, low, high = corrected_interval(np.array([0.1, 0.2, 0.3]), 80, 20)
    half = 4.302653 * np.sqrt((1 / 3 + 0.25) * 0.01)
    assert (mean, low, high) == pytest.approx((0.2, 0.2 - half, 0.2 + half))


def test_constant_gaps_give_zero_width():
    assert corrected_interval(np.zeros(5), 80, 20) == (0.0, 0.0, 0.0)
