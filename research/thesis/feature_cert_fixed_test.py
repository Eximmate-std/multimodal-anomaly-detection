import numpy as np
import pandas as pd
from feature_cert_fixed import COLUMNS, SPACES, matrix, rank_columns


def test_percentile_never_uses_other_query_rows():
    train = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 2.0]])
    first = np.array([[1.0, 0.0], [100.0, 9.0]])
    alternative = np.array([[1.0, 0.0], [-9.0, -9.0]])
    np.testing.assert_array_equal(rank_columns(train, first)[0], [0.5, 1 / 3])
    np.testing.assert_array_equal(
        rank_columns(train, first)[0], rank_columns(train, alternative)[0]
    )


def test_representation_ignores_labels_and_identifiers():
    features = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in COLUMNS})
    other = features.assign(observable_label=[0, 0, 1], user_id=["a", "b", "c"])
    for space in SPACES:
        np.testing.assert_array_equal(matrix(features, space), matrix(other, space))


def test_web_representation_creates_neutral_score_when_history_is_unavailable():
    row = pd.DataFrame({name: [0.0] for name in COLUMNS})
    row["http_events"] = 25.0
    row["history_http_events_mean_30"] = np.nan
    row["history_http_events_zscore"] = -8.0
    np.testing.assert_array_equal(matrix(row, "http_profile"), [[8.0, 0.0]])
