import numpy as np
import pandas as pd
from fusion_cert import (
    determine_scores,
    exact_alarms,
    lagged_history,
    overload_peak,
    percentile,
)


def test_peak_is_always_ahead_of_below_gate_case():
    current = np.array([4.99, 5.0, 7.0])
    boost_despite_smaller_peak = np.array([1.0, 0.0, 0.0])
    combined = overload_peak(current, boost_despite_smaller_peak, gate=5.0)
    assert combined[2] > combined[1] > combined[0]


def test_percentile_handles_ties_without_looking_at_other_queries():
    calibration = np.array([0.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        percentile(calibration, np.array([0, 3])), [0.25, 1.0]
    )
    np.testing.assert_array_equal(
        percentile(calibration, np.array([0, -4])), [0.25, 0.0]
    )


def test_lag_preserves_personal_state_and_excludes_current_window():
    frame = pd.DataFrame(
        {"user_id": ["a", "b", "a", "b"], "window_start": [1, 1, 2, 2]}
    )
    _, left = lagged_history(frame, np.array([3.0, 0.0, 0.0, 9.0]))
    _, right = lagged_history(frame, np.array([3.0, 0.0, 20.0, 1.0]))
    np.testing.assert_array_equal(left, [0.0, 0.0, 0.75, 0.0])
    np.testing.assert_array_equal(left, right)


def test_later_scores_do_not_change_preceding_fusion():
    peak = np.array([0.0, 1.0, 2.0, 3.0, 100.0])
    lag = np.linspace(0, 1, len(peak))
    fit = np.array([True, True, True, False, False])
    original = determine_scores(peak, lag, lag, lag, lag, fit)
    revised = determine_scores(peak, lag, lag, lag * [1, 1, 1, 1, 500], lag, fit)
    for name in original:
        np.testing.assert_array_equal(original[name][:-1], revised[name][:-1])


def test_exact_budget_constrained_to_period_and_ties_are_stable():
    scores = np.ones(402)
    selected = np.ones(402, dtype=bool)
    selected[0] = False
    ids = np.flatnonzero(exact_alarms(scores, selected))
    np.testing.assert_array_equal(ids, [1, 2, 3])
