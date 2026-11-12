from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.analyze_modality_diagnostics import (
    _distribution_row,
    _empirical_cdf_scores,
    _feature_block,
    _present_modalities,
    analyze_label_composition,
)


def test_present_modalities_uses_positive_event_counts() -> None:
    frame = pd.DataFrame(
        {
            "logon_events": [0, 1],
            "device_events": [2, 0],
            "http_events": [0, 0],
            "email_events": [0, 3],
            "file_events": [0, 0],
        }
    )
    result = _present_modalities(frame)
    assert result.loc[0, "device"]
    assert not result.loc[0, "logon"]
    assert result.loc[1, "logon"]
    assert result.loc[1, "email"]


def test_label_composition_counts_overlaps_and_scenarios() -> None:
    frame = pd.DataFrame(
        {
            "observable_label": [1, 1, 0],
            "observable_scenarios": ["1", "3", None],
            "logon_events": [1, 0, 1],
            "device_events": [1, 2, 0],
            "http_events": [0, 1, 4],
            "email_events": [0, 0, 0],
            "file_events": [0, 0, 0],
        }
    )
    result = analyze_label_composition(frame, "observable_label")
    patterns = result["positive_overlap_patterns"].set_index("modality_pattern")
    assert patterns.loc["logon+device", "positive_user_days"] == 1
    assert patterns.loc["device+http", "positive_user_days"] == 1
    scenario = result["scenario_modality_presence"]
    scenario_1_device = scenario[
        (scenario["scenario"] == "1") & (scenario["modality"] == "device")
    ].iloc[0]
    assert scenario_1_device["days_with_modality"] == 1


def test_empirical_cdf_uses_midrank_for_ties_and_neutralizes_nan() -> None:
    result = _empirical_cdf_scores(
        np.array([0.0, 0.0, 1.0, 2.0]),
        np.array([0.0, 1.0, 2.0, np.nan]),
    )
    np.testing.assert_allclose(result["high_tail"], [0.25, 0.625, 0.875, 0.5])
    np.testing.assert_allclose(result["low_tail"], [0.75, 0.375, 0.125, 0.5])
    assert result["two_sided_tail"][-1] == 0.0


def test_feature_block_detects_modality_prefixes() -> None:
    assert _feature_block("numeric__device_events") == "device"
    assert _feature_block("numeric__total_events") == "shared"


def test_distribution_summary_reports_zero_rates_and_rank_effect() -> None:
    result = _distribution_row(
        "observable_label",
        "device_events",
        np.array([1.0, 3.0]),
        np.array([0.0, 0.0, 2.0, 4.0]),
    )
    assert result["positive_zero_rate"] == 0.0
    assert result["unlabelled_zero_rate"] == 0.5
    assert -1.0 <= result["rank_biserial_correlation"] <= 1.0
