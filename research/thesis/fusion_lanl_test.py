"""Regression checks for the LANL probe and causal host state."""

import numpy as np
import pandas as pd
from fusion_lanl import bonus, midrank, personal_scores, spike_gate


def test_identical_calibration_values_are_midranked():
    result = midrank(
        np.array([1.0, 1.0, 1.0, 3.0]), np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    )
    np.testing.assert_array_equal(result, [0.0, 0.375, 0.75, 0.875, 1.0])


def test_priority_preserves_spike_magnitude_and_outranks_other_evidence():
    peak = np.array([10.0, 4.0, 3.0])
    composite = bonus(np.array([0.2, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    ranks = spike_gate(peak, composite, 4.0)
    assert ranks[0] > ranks[1] > ranks[2]
    assert ranks[2] == 1


def test_causal_host_state_resets_after_missing_interval():
    first = pd.DataFrame({"h": [0, 1, 2, 3, 4, 5], "host": ["a"] * 6})
    later = pd.DataFrame({"h": [124], "host": ["a"]})
    whole = pd.concat([first, later], ignore_index=True)
    counts = pd.Series(np.array([1.0] * 5 + [10.0, 500.0]))
    before = personal_scores(first, counts.iloc[:6])
    after = personal_scores(whole, counts)
    for left, right in zip(before, after, strict=True):
        np.testing.assert_array_equal(left, right[:6])
        assert right[6] == 0
    assert after[0][5] > after[1][5] == 0
