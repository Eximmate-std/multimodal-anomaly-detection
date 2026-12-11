"""Regression checks for the supplementary MFIOD CERT protocol."""

import numpy as np
import pandas as pd
from mfiod_followup_cert import (
    chronological_scores,
    evaluate,
    fit_model,
    reference_hash,
    subset,
)


def test_deduplicated_queries_exactly_match_author_api():
    ref = np.array([[0, 0], [1, 0], [2, 1], [4, 2]], dtype=float)
    queries = np.array([[3, 0], [1, 0], [3, 0], [4, 9], [1, 0]], dtype=float)
    model = fit_model(ref)
    np.testing.assert_array_equal(
        chronological_scores(model, queries), model.predict_score(queries)
    )
    np.testing.assert_array_equal(
        chronological_scores(model, queries[::-1]), model.predict_score(queries)[::-1]
    )


def test_label_blind_reference_selection_matches_previous_protocol():
    expected = np.sort(np.random.default_rng(42).choice(100, 8, replace=False))
    selected = subset(100, 8, 42)
    np.testing.assert_array_equal(selected, expected)
    windows = pd.DataFrame({"window_id": [f"w{i}" for i in range(100)]})
    assert reference_hash(windows, selected) == reference_hash(windows, expected)


def test_metrics_align_labels_and_incidents_by_window_id():
    records = pd.DataFrame({"window_id": ["c", "a", "b"]})
    catalog = pd.DataFrame(
        {
            "observable_label": [1, 0, 1],
            "observable_incident_ids": ["incident_one", "", "incident_two"],
        },
        index=["a", "b", "c"],
    )
    result = evaluate(records, np.array([3, 2, 1]), catalog, threshold=2.5)
    assert result["average_precision"] == 1
    assert result["threshold_recall"] == 0.5
    assert result["observable_incidents_detected"] == 1
    assert result["observable_incidents"] == 2
