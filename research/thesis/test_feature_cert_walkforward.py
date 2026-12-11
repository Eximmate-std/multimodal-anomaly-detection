import numpy as np
import pandas as pd
from feature_cert_walkforward import data_periods, new_cohort, quota, validation_key


def test_each_test_day_belongs_to_one_chronological_fold():
    start = pd.Series(pd.date_range("2010-01-02", "2011-05-17"))
    frame = pd.DataFrame(
        {"window_start": start, "window_end": start + pd.Timedelta(days=1)}
    )
    test_membership = np.zeros(len(frame), dtype=int)
    for boundary, _, train, validation, test in data_periods(frame):
        assert frame.window_end[train].max() <= frame.window_start[validation].min()
        assert frame.window_end[validation].max() <= frame.window_start[test].min()
        assert frame.window_start[test].min() == boundary
        test_membership += test
    assert test_membership.max() == 1
    assert test_membership.sum() == start.ge("2010-07-01").sum()


def test_old_incident_is_excluded_but_still_competes_for_queue():
    frame = pd.DataFrame(
        {"window_id": ["old", "new", "plain"], "observable_label": [1, 1, 0]}
    )
    pos = pd.DataFrame(
        {
            "window_id": ["old", "new"],
            "onset": pd.to_datetime(["2010-05-09", "2010-07-02"]),
        }
    )
    selection = np.ones(3, dtype=bool)
    matched, keep = new_cohort(
        frame, pos, selection, pd.Timestamp("2010-07-01"), pd.Timestamp("2010-09-01")
    )
    assert matched.window_id.tolist() == ["new"]
    np.testing.assert_array_equal(keep, [False, True, True])
    np.testing.assert_array_equal(
        quota(np.array([3, 2, 1]), selection, 0.005), [True, False, False]
    )


def test_validation_selection_prioritizes_incidents_then_ap():
    assert validation_key(
        {"incidents_alerted": 2, "average_precision": 0.1}
    ) > validation_key({"incidents_alerted": 1, "average_precision": 0.9})


def test_feature_choice_does_not_consult_test_metrics():
    from feature_cert_summary import select_config

    shared = {
        "start": "2010-07-01",
        "end": "2010-09-01",
        "method": "mfiod",
        "selected_by_validation": False,
    }
    data = pd.DataFrame(
        [
            dict(
                shared,
                representation="a",
                validation_incidents_alerted=3,
                validation_ap=0.1,
                incidents_alerted=0,
            ),
            dict(
                shared,
                representation="b",
                validation_incidents_alerted=2,
                validation_ap=0.9,
                incidents_alerted=10,
            ),
        ]
    )
    selected, choices = select_config(data)
    assert choices.representation.tolist() == ["a"]
    assert selected.selected_by_validation.tolist() == [True, False]
