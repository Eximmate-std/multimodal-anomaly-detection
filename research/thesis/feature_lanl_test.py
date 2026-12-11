"""Regression checks for the LANL feature and chronological alert contracts."""

import numpy as np
import pandas as pd
import pytest
from feature_lanl import RAW_FLOW, make_features, screen_then_rank, section_ids


def test_future_features_preserve_past_scores_and_seen_history_restarts():
    rows = 9
    frame = pd.DataFrame(
        {
            "host": ["a"] * rows,
            "h": [0, 1, 2, 3, 4, 5, 6, 124, 125],
            "dns_count": np.zeros(rows),
            **{name: [1, 2, 3, 4, 5, 6, 300, 200, 201] for name in RAW_FLOW},
        }
    )
    original, _, _ = make_features(frame)
    changed = frame.copy()
    changed.loc[8, "flow_count"] = 1e5
    later, _, _ = make_features(changed)
    for name in original:
        x, peak, lag = original[name]
        y, peak2, lag2 = later[name]
        np.testing.assert_array_equal(x.to_numpy()[:-1], y.to_numpy()[:-1])
        np.testing.assert_array_equal(peak[:-1], peak2[:-1])
        np.testing.assert_array_equal(lag, lag2)
        assert peak[6] > 0
        assert peak[7] == lag[7] == 0


def test_screen_cut_depends_on_calibration_only_and_prioritizes_eligible():
    calibration = np.array([True, True, True, False, False])
    screen = np.array([0.0, 1.0, 2.0, 1.5, 2.5])
    rank = np.array([0.0, 0.1, 0.2, 1.0, 0.0])
    score, selected = screen_then_rank(screen, rank, calibration)
    np.testing.assert_array_equal(selected, [False, False, True, False, True])
    assert score[3] < score[4]


def test_source_section_rejects_nonexistent_observation_period():
    with pytest.raises(ValueError, match="coverage gap"):
        section_ids(pd.Series([89, 90, 124]))
