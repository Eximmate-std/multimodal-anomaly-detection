"""Tests for matched chronological scoring controls."""

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from mkmad_cert_followup import (
    fifth_neighbor,
    observable_incidents,
    unique_query_scores,
)


def test_window_cache_preserves_original_mkmad_order():
    reference = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.4, 0.6]])
    queries = np.array([[0.7, 0.8], [0.1, 0.2], [0.7, 0.8], [0.2, 0.4]])
    cached = unique_query_scores(reference, queries, query_scores)
    direct = query_scores(reference, queries)
    np.testing.assert_array_equal(cached, direct)


def test_fifth_neighbor_uses_train_range_and_handles_constant_feature():
    reference = np.array([[0, 5], [1, 5], [2, 5], [3, 5], [4, 5], [5, 5]])
    query = np.array([[0, 5], [0, 6], [6, 5]])
    np.testing.assert_allclose(
        fifth_neighbor(reference, query), [0.8, np.hypot(0.8, 1), 1.0]
    )


def test_incident_recall_counts_windows_once_per_incident():
    frame = pd.DataFrame({"window_id": [2, 3, 4], "user_id": ["a", "a", "b"]})
    positive = pd.DataFrame(
        {
            "window_id": [2, 3, 4],
            "incident": ["x", "x", "y"],
            "window_start": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02"]),
        }
    )
    first = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]), index=["x", "y"])
    score = np.array([0.6, 0.9, 0.2])
    stats = observable_incidents(frame, score, 0.5, positive, first)
    assert stats["observable_incidents"] == 2
    assert stats["observable_incidents_detected"] == 1
    assert stats["observable_users_detected"] == 1
    assert stats["median_delay_from_first_observable_window_start_hours"] == 48
