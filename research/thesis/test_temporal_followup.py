import numpy as np
import pandas as pd
from temporal_followup import compare_delays, prior_scores, replay_months


def test_personal_profile_excludes_current_other_users_and_expired_rows():
    values = pd.Series([50.0, 1000.0, 0.0, 2.0, 4.0, 1.0, 3.0])
    users = pd.Series(["a", "b", "a", "a", "a", "b", "b"])
    score = prior_scores(values, users, limit=2, min_history=2)
    assert score.iloc[4] == 3 / np.sqrt(2)
    prefix = prior_scores(values.iloc[:5], users.iloc[:5], limit=2, min_history=2)
    np.testing.assert_array_equal(prefix, score.iloc[:5])


def test_replay_calibration_precedes_test_month_without_reused_windows():
    frame = pd.DataFrame({"window_start": pd.date_range("2020-01-01", "2020-08-03")})
    memberships = np.zeros(len(frame), dtype=int)
    for start, end, calibration, evaluation in replay_months(frame):
        assert frame.window_start[calibration].max() < start
        assert frame.window_start[evaluation].min() == start
        assert frame.window_start[evaluation].max() < end
        memberships += evaluation.to_numpy(dtype=int)
    assert memberships.max() == 1


def test_paired_delay_uses_intersection_only():
    left = pd.Series({"a": 48, "b": 12, "c": 24})
    right = pd.Series({"a": 24, "c": 24, "d": 12})
    result = compare_delays(left, right, "test", "raw", "ema")
    assert result["both_alerted"] == 2
    assert result["earlier"] == result["tied"] == 1
    assert result["baseline_only"] == result["candidate_only"] == 1
    assert result["median_candidate_minus_baseline_hours"] == -12
