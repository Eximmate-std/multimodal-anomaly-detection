"""Checks for rank calibration and the bounded article-score bonus."""

import numpy as np
from fusion_benchmark import BONUS, combine, percentiles


def test_percentiles_keep_ties_and_monotonic_order():
    scores = np.array([4.0, 1.0, 4.0, 8.0])
    np.testing.assert_array_equal(percentiles(scores), [0.5, 0.125, 0.5, 0.875])
    np.testing.assert_array_equal(percentiles(1 + 1000 * scores), percentiles(scores))


def test_bonus_is_bounded_by_remaining_space_and_keeps_severe_example():
    primary = np.arange(10)
    supplement = primary[::-1]
    result = combine(primary, supplement, supplement)
    p = percentiles(primary)
    assert np.all(result["peak_bonus"] >= p)
    assert np.all(result["peak_bonus"] <= p + BONUS * (1 - p))
    assert np.argmax(result["peak_bonus"]) == np.argmax(primary)
    assert np.argmax(result["rank_mean"]) != np.argmax(primary)
